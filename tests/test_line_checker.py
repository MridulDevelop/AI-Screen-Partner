"""Unit tests for the deterministic word-level line accuracy checker."""

from __future__ import annotations

import hashlib
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

from app.indexer import SceneIndexer
from app.ingest import DEFAULT_SCENE_PATH, load_beats
from app.line_checker import DEFAULT_THRESHOLD, check_line, normalize_text
from app.llm_client import LLMCallResult
from app.rehearsal import run_rehearsal
from app.schemas import SceneTurnResponse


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


class TestLineChecker(unittest.TestCase):
    def test_normalize_text_strips_casing_and_punctuation(self) -> None:
        raw = "  'Tis bitter-cold,  FRANCISCO—stand_up!  "
        self.assertEqual(normalize_text(raw), "tis bitter cold francisco stand up")

    def test_exact_match_ignoring_casing_and_punctuation(self) -> None:
        result = check_line(
            "Nay, answer me: stand, and unfold yourself.",
            "nay answer me stand and unfold yourself!",
        )
        self.assertTrue(result.passed)
        self.assertEqual(result.similarity, 1.0)
        self.assertEqual(result.missed_words, [])
        self.assertEqual(result.extra_words, [])
        self.assertEqual(result.threshold, DEFAULT_THRESHOLD)
        self.assertEqual(
            result.diff,
            ["nay", "answer", "me", "stand", "and", "unfold", "yourself"],
        )

    def test_replace_delete_and_insert_reported_in_diff(self) -> None:
        result = check_line(
            "For this relief much thanks 'tis bitter cold",
            "For this relief thanks tis very cold now",
        )
        self.assertEqual(result.missed_words, ["much", "bitter"])
        self.assertEqual(result.extra_words, ["very", "now"])
        self.assertEqual(
            result.diff,
            [
                "for",
                "this",
                "relief",
                "-much",
                "thanks",
                "tis",
                "-bitter",
                "+very",
                "cold",
                "+now",
            ],
        )
        self.assertLess(result.similarity, DEFAULT_THRESHOLD)
        self.assertFalse(result.passed)

    def test_threshold_controls_pass_fail_verdict(self) -> None:
        # 6 matching words out of 7 expected & 7 spoken -> ratio = 12/14 ≈ 0.8571
        expected = "one two three four five six seven"
        spoken = "one two three four five six eight"

        passes_default = check_line(expected, spoken, threshold=0.85)
        self.assertTrue(passes_default.passed)
        self.assertAlmostEqual(passes_default.similarity, 12 / 14, places=6)

        fails_strict = check_line(expected, spoken, threshold=0.90)
        self.assertFalse(fails_strict.passed)

    def test_empty_inputs_and_invalid_threshold(self) -> None:
        both_empty = check_line("...", "")
        self.assertTrue(both_empty.passed)
        self.assertEqual(both_empty.similarity, 1.0)

        one_empty = check_line("Who's there?", "")
        self.assertFalse(one_empty.passed)
        self.assertEqual(one_empty.similarity, 0.0)
        self.assertEqual(one_empty.missed_words, ["whos", "there"])
        self.assertEqual(one_empty.extra_words, [])

        with self.assertRaises(ValueError):
            check_line("hello", "hello", threshold=1.1)
        with self.assertRaises(ValueError):
            check_line("hello", "hello", threshold=-0.1)

    def test_minor_typo_on_long_line_passes_and_flags_word(self) -> None:
        # 1 typo in 8 words -> 7 matching words -> ratio = 14/16 = 0.875 >= 0.85
        result = check_line(
            "You come most carefully upon your hour today.",
            "You come most carefully upon yor hour today.",
        )
        self.assertTrue(result.passed)
        self.assertAlmostEqual(result.similarity, 14 / 16, places=6)
        self.assertEqual(result.missed_words, ["your"])
        self.assertEqual(result.extra_words, ["yor"])
        self.assertIn("-your", result.diff)
        self.assertIn("+yor", result.diff)

    def test_missing_words_detected_and_fails_threshold(self) -> None:
        result = check_line(
            "Tis now struck twelve get thee to bed Francisco",
            "Tis now struck twelve to bed",
        )
        self.assertFalse(result.passed)
        self.assertEqual(result.missed_words, ["get", "thee", "francisco"])
        self.assertEqual(result.extra_words, [])
        self.assertIn("-get", result.diff)
        self.assertIn("-thee", result.diff)
        self.assertIn("-francisco", result.diff)

    def test_completely_wrong_line_fails_with_zero_similarity(self) -> None:
        result = check_line(
            "Have you had quiet guard?",
            "Please pass the salt",
        )
        self.assertFalse(result.passed)
        self.assertEqual(result.similarity, 0.0)
        self.assertEqual(result.missed_words, ["have", "you", "had", "quiet", "guard"])
        self.assertEqual(result.extra_words, ["please", "pass", "the", "salt"])


class TestRehearsalBeatProgression(unittest.TestCase):
    def test_rehearsal_advances_beat_index_with_mocked_llm_client(self) -> None:
        beats = load_beats(DEFAULT_SCENE_PATH)[:4]
        turn_2 = SceneTurnResponse(
            beat_number=2,
            partner_character="FRANCISCO",
            reply_line=beats[1].text,
            emotion="guarded",
            action_cue="Raises lantern",
        )
        turn_4 = SceneTurnResponse(
            beat_number=4,
            partner_character="FRANCISCO",
            reply_line=beats[3].text,
            emotion="relieved",
        )
        mock_llm = MagicMock()
        mock_llm.generate_turn.side_effect = [
            LLMCallResult(
                parsed=turn_2,
                model="mock-gemini",
                temperature=0.7,
                attempts=1,
                latency_ms=10.0,
                prompt_tokens=50,
                completion_tokens=15,
                total_tokens=65,
                raw_text=turn_2.model_dump_json(),
            ),
            LLMCallResult(
                parsed=turn_4,
                model="mock-gemini",
                temperature=0.7,
                attempts=1,
                latency_ms=11.0,
                prompt_tokens=60,
                completion_tokens=12,
                total_tokens=72,
                raw_text=turn_4.model_dump_json(),
            ),
        ]

        user_lines = iter(["Who's there?", "Long live the king!"])
        outputs: list[str] = []
        with tempfile.TemporaryDirectory() as tmp_dir:
            with SceneIndexer(
                persist_dir=Path(tmp_dir) / "chroma",
                collection_name="line_checker_progression",
                encoder=_deterministic_encoder,
            ) as indexer:
                session = run_rehearsal(
                    beats=beats,
                    indexer=indexer,
                    llm_client=mock_llm,
                    scene_id="hamlet_prog",
                    user_character="BERNARDO",
                    input_fn=lambda _: next(user_lines),
                    output_fn=outputs.append,
                )

        self.assertEqual(session.current_beat_index, 4)
        self.assertEqual(len(session.turns), 2)
        self.assertEqual([t.beat_number for t in session.turns], [2, 4])
        self.assertEqual(mock_llm.generate_turn.call_count, 2)
        self.assertIn("Beat #1:", mock_llm.generate_turn.call_args_list[0].args[0])
        self.assertNotIn("Beat #3:", mock_llm.generate_turn.call_args_list[0].args[0])
        self.assertIn("Beat #3:", mock_llm.generate_turn.call_args_list[1].args[0])
        self.assertIn("user_lines_passed=2/2", "\n".join(outputs))


if __name__ == "__main__":
    unittest.main()
