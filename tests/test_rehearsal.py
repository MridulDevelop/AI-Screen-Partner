"""Unit tests for the CLI rehearsal loop and spoiler-safe context wiring."""

from __future__ import annotations

import hashlib
import math
import tempfile
import unittest
from pathlib import Path

from google.genai.errors import ServerError

from app.indexer import SceneIndexer
from app.ingest import DEFAULT_SCENE_PATH, load_beats
from app.llm_client import LLMCallResult
from app.rehearsal import run_rehearsal
from app.schemas import Beat, SceneTurnResponse


def _deterministic_encoder(texts: list[str], dim: int = 8) -> list[list[float]]:
    vectors: list[list[float]] = []
    for text in texts:
        vec = [0.0] * dim
        for token in text.lower().split():
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            idx = digest[0] % dim
            sign = 1.0 if digest[1] % 2 == 0 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        vectors.append([v / norm for v in vec])
    return vectors


class _FakeLLMClient:
    def __init__(self, beats_by_number: dict[int, Beat]) -> None:
        self.beats_by_number = beats_by_number
        self.prompts: list[str] = []
        self.temperatures: list[float] = []

    def generate_turn(self, prompt: str, temperature: float = 0.0) -> LLMCallResult:
        self.prompts.append(prompt)
        self.temperatures.append(temperature)
        # Extract the beat number being requested from the prompt.
        marker = "Current turn to perform (beat_number="
        start = prompt.index(marker) + len(marker)
        end = prompt.index(")", start)
        beat_num = int(prompt[start:end])
        beat = self.beats_by_number[beat_num]

        parsed = SceneTurnResponse(
            beat_number=beat.beat_number,
            partner_character=beat.speaker,
            reply_line=beat.text,
            emotion="alert",
            action_cue="Holds lantern steady",
            coaching_note="Stay grounded.",
        )
        return LLMCallResult(
            parsed=parsed,
            model="fake-model",
            temperature=temperature,
            attempts=1,
            latency_ms=12.5,
            prompt_tokens=80,
            completion_tokens=20,
            total_tokens=100,
            raw_text=parsed.model_dump_json(),
        )


class TestRehearsal(unittest.TestCase):
    def test_full_rehearsal_tracks_beat_index_and_prevents_spoilers(self) -> None:
        beats = load_beats(DEFAULT_SCENE_PATH)[:5]
        beats_by_number = {b.beat_number: b for b in beats}
        fake_llm = _FakeLLMClient(beats_by_number)
        user_inputs = iter(
            [
                "Who's there?",  # beat 1 (PASS)
                "Long live the king",  # beat 3 (PASS)
                "She",  # beat 5 (FAIL)
            ]
        )
        outputs: list[str] = []

        with tempfile.TemporaryDirectory() as tmp_dir:
            with SceneIndexer(
                persist_dir=Path(tmp_dir) / "chroma",
                collection_name="rehearsal_test",
                encoder=_deterministic_encoder,
            ) as indexer:
                session = run_rehearsal(
                    beats=beats,
                    indexer=indexer,
                    llm_client=fake_llm,
                    scene_id="hamlet_test",
                    scene_title="Hamlet 1.1",
                    user_character="BERNARDO",
                    threshold=0.85,
                    temperature=0.7,
                    input_fn=lambda _: next(user_inputs),
                    output_fn=outputs.append,
                )

        # All 5 beats processed; 3 user beats (1, 3, 5) and 2 partner beats (2, 4).
        self.assertEqual(session.current_beat_index, 5)
        self.assertEqual(session.user_character, "BERNARDO")
        self.assertEqual(session.partner_character, "FRANCISCO")
        self.assertEqual([t.beat_number for t in session.turns], [2, 4])
        self.assertEqual(fake_llm.temperatures, [0.7, 0.7])

        # Beat 2 prompt must include beat 1 context and MUST NOT leak beats 3, 4, or 5.
        prompt_beat_2 = fake_llm.prompts[0]
        self.assertIn("Beat #1:", prompt_beat_2)
        self.assertNotIn("Long live the king", prompt_beat_2)
        self.assertNotIn("Beat #3:", prompt_beat_2)
        self.assertNotIn("Beat #4:", prompt_beat_2)
        self.assertNotIn("Beat #5:", prompt_beat_2)

        # Beat 4 prompt may include beats 1..3, MUST NOT leak beat 5.
        prompt_beat_4 = fake_llm.prompts[1]
        self.assertIn("Beat #1:", prompt_beat_4)
        self.assertIn("Beat #2:", prompt_beat_4)
        self.assertIn("Beat #3:", prompt_beat_4)
        self.assertNotIn("Beat #5:", prompt_beat_4)

        joined = "\n".join(outputs)
        self.assertIn("[PASS] Beat #1", joined)
        self.assertIn("[PASS] Beat #3", joined)
        self.assertIn("[FAIL] Beat #5", joined)
        self.assertIn("user_lines_passed=2/3", joined)
        self.assertIn("[Beat #2] FRANCISCO:", joined)
        self.assertIn("coaching_note: Stay grounded.", joined)

    def test_quit_command_exits_early_and_preserves_beat_index(self) -> None:
        beats = load_beats(DEFAULT_SCENE_PATH)[:4]
        fake_llm = _FakeLLMClient({b.beat_number: b for b in beats})
        user_inputs = iter(["quit"])
        outputs: list[str] = []

        with tempfile.TemporaryDirectory() as tmp_dir:
            with SceneIndexer(
                persist_dir=Path(tmp_dir) / "chroma",
                collection_name="rehearsal_quit",
                encoder=_deterministic_encoder,
            ) as indexer:
                session = run_rehearsal(
                    beats=beats,
                    indexer=indexer,
                    llm_client=fake_llm,
                    scene_id="hamlet_quit",
                    user_character="BERNARDO",
                    input_fn=lambda _: next(user_inputs),
                    output_fn=outputs.append,
                )

        self.assertEqual(session.current_beat_index, 0)
        self.assertEqual(session.turns, [])
        self.assertEqual(fake_llm.prompts, [])

    def test_partner_first_beat_gets_no_prior_spoilers(self) -> None:
        beats = load_beats(DEFAULT_SCENE_PATH)[:2]
        fake_llm = _FakeLLMClient({b.beat_number: b for b in beats})
        outputs: list[str] = []

        with tempfile.TemporaryDirectory() as tmp_dir:
            with SceneIndexer(
                persist_dir=Path(tmp_dir) / "chroma",
                collection_name="rehearsal_first",
                encoder=_deterministic_encoder,
            ) as indexer:
                session = run_rehearsal(
                    beats=beats,
                    indexer=indexer,
                    llm_client=fake_llm,
                    scene_id="hamlet_first",
                    user_character="FRANCISCO",
                    input_fn=lambda _: "Nay, answer me: stand, and unfold yourself.",
                    output_fn=outputs.append,
                )

        self.assertEqual(session.current_beat_index, 2)
        self.assertEqual([t.beat_number for t in session.turns], [1])
        self.assertIn("(No earlier beats yet.)", fake_llm.prompts[0])
        self.assertNotIn("Nay, answer me", fake_llm.prompts[0])

    def test_server_error_keeps_current_beat_index_intact(self) -> None:
        beats = load_beats(DEFAULT_SCENE_PATH)[:4]

        class _FailingLLM:
            def generate_turn(self, prompt: str, temperature: float = 0.0) -> LLMCallResult:
                raise ServerError(
                    503,
                    {"error": {"code": 503, "message": "overloaded", "status": "UNAVAILABLE"}},
                )

        user_inputs = iter(["Who's there?"])
        outputs: list[str] = []

        with tempfile.TemporaryDirectory() as tmp_dir:
            with SceneIndexer(
                persist_dir=Path(tmp_dir) / "chroma",
                collection_name="rehearsal_server_error",
                encoder=_deterministic_encoder,
            ) as indexer:
                with self.assertLogs("app.rehearsal", level="ERROR"):
                    session = run_rehearsal(
                        beats=beats,
                        indexer=indexer,
                        llm_client=_FailingLLM(),
                        scene_id="hamlet_err",
                        user_character="BERNARDO",
                        input_fn=lambda _: next(user_inputs),
                        output_fn=outputs.append,
                    )

        # Beat 1 (index 0) succeeded; Beat 2 (index 1) failed with 503 and stays intact.
        self.assertEqual(session.current_beat_index, 1)
        self.assertEqual(session.turns, [])
        self.assertIn("Keeping current_beat_index=1 intact.", "\n".join(outputs))


if __name__ == "__main__":
    unittest.main()
