"""Parse raw scene scripts into validated Pydantic v2 Beat objects."""

from __future__ import annotations

import re
from pathlib import Path

from .schemas import Beat

DEFAULT_SCENE_PATH = Path(__file__).resolve().parent.parent / "data" / "raw_scene.txt"
DEFAULT_OBJECTIVE = "Respond in scene"
DEFAULT_EMOTION = "neutral"

_METADATA_KEYS = {"TITLE", "AUTHOR", "SETTING"}
_STAGE_DIRECTION_RE = re.compile(r"^\[(?P<direction>.*)\]$")
_DIALOGUE_RE = re.compile(r"^(?P<speaker>[A-Z][A-Z0-9 _'-]*):\s*(?P<text>.+)$")


def parse_scene_text(
    text: str,
    *,
    default_objective: str = DEFAULT_OBJECTIVE,
    default_emotion: str = DEFAULT_EMOTION,
) -> list[Beat]:
    """Parse raw scene text into ordered, validated Beat models.

    Metadata header lines (`Title:`, `Author:`, `Setting:`) are skipped.
    Bracketed stage directions (e.g. `[Enter BERNARDO.]`) attach to the next
    dialogue beat. Multi-line dialogue continuations append to the current beat.
    """
    raw_beats: list[dict[str, object]] = []
    pending_directions: list[str] = []

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        # Skip simple header metadata like "Title: ...", "Author: ...", "Setting: ..."
        if ":" in line:
            prefix = line.split(":", 1)[0].strip().upper()
            if prefix in _METADATA_KEYS:
                continue

        direction_match = _STAGE_DIRECTION_RE.match(line)
        if direction_match:
            direction = direction_match.group("direction").strip()
            if direction:
                pending_directions.append(direction)
            continue

        dialogue_match = _DIALOGUE_RE.match(line)
        if dialogue_match:
            speaker = dialogue_match.group("speaker").strip()
            spoken = dialogue_match.group("text").strip()
            stage_direction = " ".join(pending_directions) if pending_directions else None
            pending_directions.clear()

            raw_beats.append(
                {
                    "beat_number": len(raw_beats) + 1,
                    "speaker": speaker,
                    "text": spoken,
                    "objective": default_objective,
                    "emotion": default_emotion,
                    "stage_direction": stage_direction,
                }
            )
            continue

        # Append wrapped continuation lines to the most recent dialogue beat.
        if raw_beats:
            raw_beats[-1]["text"] = f"{raw_beats[-1]['text']} {line}"

    return [Beat.model_validate(item) for item in raw_beats]


def load_beats(
    path: str | Path = DEFAULT_SCENE_PATH,
    *,
    default_objective: str = DEFAULT_OBJECTIVE,
    default_emotion: str = DEFAULT_EMOTION,
) -> list[Beat]:
    """Read a scene file and parse it into validated Beat objects."""
    scene_text = Path(path).read_text(encoding="utf-8")
    return parse_scene_text(
        scene_text,
        default_objective=default_objective,
        default_emotion=default_emotion,
    )


if __name__ == "__main__":
    beats = load_beats()
    print(f"Parsed {len(beats)} beats from {DEFAULT_SCENE_PATH}:")
    for beat in beats:
        print(f"  #{beat.beat_number:02d} {beat.speaker}: {beat.text}")
