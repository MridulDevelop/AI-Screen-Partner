"""Runnable CLI text rehearsal loop wiring ingest, indexer, line checker, and LLMClient."""

from __future__ import annotations

import argparse
import logging
import sys
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from google.genai.errors import ServerError

from .indexer import DEFAULT_PERSIST_DIR, SceneIndexer
from .ingest import DEFAULT_SCENE_PATH, load_beats
from .line_checker import DEFAULT_THRESHOLD, LineCheckResult, check_line
from .llm_client import LLMClient
from .schemas import Beat, RehearsalSession

DEFAULT_SCENE_ID = "hamlet_1_1"
DEFAULT_TEMPERATURE = 0.7
QUIT_COMMANDS = {"quit", "exit", ":q"}

logger = logging.getLogger(__name__)


def _infer_characters(
    beats: list[Beat],
    user_character: str | None = None,
) -> tuple[str, str]:
    """Return `(user_character, partner_character)` derived from scene speakers."""
    speakers: list[str] = []
    for beat in beats:
        if beat.speaker not in speakers:
            speakers.append(beat.speaker)

    if len(speakers) < 2:
        raise ValueError("Scene must contain at least two distinct speakers.")

    if user_character is None:
        chosen_user = speakers[0]
    else:
        normalized = user_character.strip().upper()
        matched = next((s for s in speakers if s.upper() == normalized), None)
        if matched is None:
            raise ValueError(
                f"Character {user_character!r} not found in scene speakers: {speakers}"
            )
        chosen_user = matched

    partner = next(s for s in speakers if s != chosen_user)
    return chosen_user, partner


def build_partner_prompt(
    *,
    scene_title: str,
    user_character: str,
    partner_character: str,
    current_beat: Beat,
    past_hits: list[dict[str, Any]],
    last_user_line: str | None = None,
) -> str:
    """Build a spoiler-safe prompt containing only beats strictly before `current_beat`."""
    if past_hits:
        sorted_hits = sorted(past_hits, key=lambda item: int(item["beat_number"]))
        past_block = "\n".join(
            f"- Beat #{item['beat_number']}: {item['document']}" for item in sorted_hits
        )
    else:
        past_block = "(No earlier beats yet.)"

    user_line_section = (
        f"\nLatest spoken line from {user_character}: {last_user_line}\n"
        if last_user_line is not None
        else ""
    )
    stage_note = (
        f"\nStage direction: {current_beat.stage_direction}"
        if current_beat.stage_direction
        else ""
    )

    return (
        f"Scene: {scene_title}\n"
        f"You are playing {partner_character} opposite {user_character}.\n"
        "Respond strictly as valid JSON matching SceneTurnResponse.\n\n"
        f"Spoiler-safe prior context (only beat_number < {current_beat.beat_number}):\n"
        f"{past_block}\n"
        f"{user_line_section}\n"
        f"Current turn to perform (beat_number={current_beat.beat_number}):\n"
        f"{current_beat.speaker}: {current_beat.text}"
        f"{stage_note}\n"
        "Deliver your reply in character for this exact beat_number."
    )


def _format_line_feedback(beat: Beat, result: LineCheckResult) -> str:
    verdict = "PASS" if result.passed else "FAIL"
    lines = [
        f"[{verdict}] Beat #{beat.beat_number} accuracy: "
        f"{result.similarity:.3f} (threshold={result.threshold:.2f})",
        f"  missed={result.missed_words} | extra={result.extra_words}",
        f"  diff: {' '.join(result.diff)}",
    ]
    if not result.passed:
        lines.append(f"  expected: {beat.text}")
    return "\n".join(lines)


def _format_partner_turn(
    partner_character: str,
    reply_line: str,
    emotion: str,
    action_cue: str | None,
    coaching_note: str | None,
    beat_number: int,
    latency_ms: float,
    total_tokens: int | None,
) -> str:
    lines = [
        f"[Beat #{beat_number}] {partner_character}: {reply_line}",
        f"  emotion={emotion}"
        + (f" | action_cue={action_cue}" if action_cue else ""),
    ]
    if coaching_note:
        lines.append(f"  coaching_note: {coaching_note}")
    lines.append(f"  (latency_ms={latency_ms:.1f}, total_tokens={total_tokens})")
    return "\n".join(lines)


def run_rehearsal(
    *,
    beats: list[Beat],
    indexer: SceneIndexer,
    llm_client: LLMClient | Any,
    scene_id: str = DEFAULT_SCENE_ID,
    scene_title: str = DEFAULT_SCENE_ID,
    user_character: str | None = None,
    threshold: float = DEFAULT_THRESHOLD,
    temperature: float = DEFAULT_TEMPERATURE,
    n_context: int = 5,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
) -> RehearsalSession:
    """Run an interactive CLI rehearsal loop enforcing spoiler-safe retrieval."""
    if not beats:
        raise ValueError("Scene contains no beats to rehearse.")

    resolved_user, resolved_partner = _infer_characters(beats, user_character)
    indexer.ingest_beats(beats, scene_id=scene_id)

    session = RehearsalSession(
        session_id=f"sess-{uuid.uuid4().hex[:8]}",
        scene_title=scene_title,
        user_character=resolved_user,
        partner_character=resolved_partner,
        beats=beats,
        current_beat_index=0,
    )

    output_fn(
        f"=== Rehearsal: {scene_title} | You: {resolved_user} | "
        f"Partner: {resolved_partner} | Beats: {len(beats)} ==="
    )
    output_fn("Type your line when prompted (or 'quit' to stop).\n")

    last_user_line: str | None = None
    user_checks: list[LineCheckResult] = []

    while session.current_beat_index < len(session.beats):
        beat = session.beats[session.current_beat_index]
        # `session.current_beat_index` is 0-based; `beat.beat_number` is 1-based.
        # Filtering with `beat_number < retrieval_cutoff` strictly excludes the
        # current beat and all future beats.
        retrieval_cutoff = beat.beat_number

        if beat.speaker == session.user_character:
            if beat.stage_direction:
                output_fn(f"[{beat.stage_direction}]")
            prompt_label = f"[Beat #{beat.beat_number}] {beat.speaker} (you)> "
            try:
                spoken = input_fn(prompt_label)
            except EOFError:
                output_fn("\nSession ended (EOF).")
                break

            if spoken.strip().lower() in QUIT_COMMANDS:
                output_fn("Session ended by user.")
                break

            check = check_line(beat.text, spoken, threshold=threshold)
            user_checks.append(check)
            output_fn(_format_line_feedback(beat, check))
            last_user_line = spoken
        else:
            query = last_user_line or beat.text
            past_hits = indexer.retrieve_past_beats(
                query=query,
                current_beat_index=retrieval_cutoff,
                scene_id=scene_id,
                n_results=n_context,
            )
            prompt = build_partner_prompt(
                scene_title=session.scene_title,
                user_character=session.user_character,
                partner_character=session.partner_character,
                current_beat=beat,
                past_hits=past_hits,
                last_user_line=last_user_line,
            )
            try:
                llm_result = llm_client.generate_turn(prompt, temperature=temperature)
            except ServerError as exc:
                logger.error(
                    "Partner turn failed at beat_index=%d (beat_number=%d): %s",
                    session.current_beat_index,
                    beat.beat_number,
                    exc,
                )
                output_fn(
                    f"[ERROR] Partner turn failed at Beat #{beat.beat_number}: {exc}\n"
                    f"  Keeping current_beat_index={session.current_beat_index} intact."
                )
                break
            turn = llm_result.parsed
            session.turns.append(turn)
            output_fn(
                _format_partner_turn(
                    partner_character=turn.partner_character,
                    reply_line=turn.reply_line,
                    emotion=turn.emotion,
                    action_cue=turn.action_cue,
                    coaching_note=turn.coaching_note,
                    beat_number=turn.beat_number,
                    latency_ms=llm_result.latency_ms,
                    total_tokens=llm_result.total_tokens,
                )
            )

        session.current_beat_index += 1
        output_fn("")

    passed_count = sum(1 for item in user_checks if item.passed)
    output_fn(
        f"=== Summary: beat_index={session.current_beat_index}/{len(session.beats)} | "
        f"user_lines_passed={passed_count}/{len(user_checks)} | "
        f"partner_turns={len(session.turns)} ==="
    )
    return session


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Interactive AI Scene Partner rehearsal CLI.")
    parser.add_argument(
        "--scene",
        type=Path,
        default=DEFAULT_SCENE_PATH,
        help="Path to raw scene script text file.",
    )
    parser.add_argument(
        "--scene-id",
        default=DEFAULT_SCENE_ID,
        help="Logical scene identifier used as ChromaDB key prefix.",
    )
    parser.add_argument(
        "--user-character",
        default=None,
        help="Character played by the user (defaults to first speaker in scene).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help="Word-level similarity threshold for line accuracy PASS verdict.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=DEFAULT_TEMPERATURE,
        help="Sampling temperature passed to LLMClient.",
    )
    parser.add_argument(
        "--persist-dir",
        type=Path,
        default=DEFAULT_PERSIST_DIR,
        help="Directory for persistent ChromaDB storage.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
    )
    args = _parse_args(argv)
    beats = load_beats(args.scene)

    try:
        llm_client = LLMClient()
    except RuntimeError as exc:
        logger.error("%s", exc)
        return 1

    with SceneIndexer(persist_dir=args.persist_dir) as indexer:
        run_rehearsal(
            beats=beats,
            indexer=indexer,
            llm_client=llm_client,
            scene_id=args.scene_id,
            scene_title=args.scene.stem,
            user_character=args.user_character,
            threshold=args.threshold,
            temperature=args.temperature,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
