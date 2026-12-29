"""Tests for Pydantic v2 schemas and raw_scene.txt."""

from __future__ import annotations

import unittest
from pathlib import Path

from pydantic import ValidationError

from app.schemas import Beat, RehearsalSession, SceneTurnResponse


class TestSchemas(unittest.TestCase):
    def test_beat_valid_and_strips_whitespace(self) -> None:
        beat = Beat(
            beat_number=1,
            speaker="  BERNARDO ",
            text="Who's there?",
            objective="Confirm the watch",
            emotion="guarded",
        )
        self.assertEqual(beat.speaker, "BERNARDO")
        self.assertIsNone(beat.stage_direction)

    def test_beat_rejects_extra_fields_and_invalid_number(self) -> None:
        with self.assertRaises(ValidationError):
            Beat(
                beat_number=0,
                speaker="BERNARDO",
                text="Who's there?",
                objective="Confirm the watch",
                emotion="guarded",
            )
        with self.assertRaises(ValidationError):
            Beat(
                beat_number=1,
                speaker="BERNARDO",
                text="Who's there?",
                objective="Confirm the watch",
                emotion="guarded",
                unexpected="nope",  # type: ignore[call-arg]
            )

    def test_scene_turn_response_json_round_trip(self) -> None:
        turn = SceneTurnResponse(
            beat_number=1,
            partner_character="FRANCISCO",
            reply_line="Nay, answer me: stand, and unfold yourself.",
            emotion="alert",
            action_cue="Raises lantern slightly",
            coaching_note="Keep the tension sharp.",
        )
        restored = SceneTurnResponse.model_validate_json(turn.model_dump_json())
        self.assertEqual(restored, turn)

    def test_rehearsal_session_validates_beat_index(self) -> None:
        beat = Beat(
            beat_number=1,
            speaker="BERNARDO",
            text="Who's there?",
            objective="Confirm identity",
            emotion="tense",
        )
        session = RehearsalSession(
            session_id="sess-1",
            scene_title="Hamlet 1.1",
            user_character="BERNARDO",
            partner_character="FRANCISCO",
            beats=[beat],
            current_beat_index=1,
        )
        self.assertEqual(session.created_at.tzinfo is not None, True)

        with self.assertRaises(ValidationError):
            RehearsalSession(
                session_id="sess-2",
                scene_title="Hamlet 1.1",
                user_character="BERNARDO",
                partner_character="FRANCISCO",
                beats=[beat],
                current_beat_index=2,
            )

    def test_raw_scene_exists_and_is_non_empty(self) -> None:
        scene_path = Path(__file__).resolve().parent.parent / "data" / "raw_scene.txt"
        content = scene_path.read_text(encoding="utf-8").strip()
        self.assertIn("BERNARDO:", content)
        self.assertIn("FRANCISCO:", content)


if __name__ == "__main__":
    unittest.main()
