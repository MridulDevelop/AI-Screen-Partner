"""Unit tests for the FastAPI /upload, /session, and /turn endpoints."""

from __future__ import annotations

import hashlib
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
from google.genai.errors import ServerError

from app.indexer import SceneIndexer
from app.ingest import DEFAULT_SCENE_PATH, load_beats
from app.llm_client import LLMCallResult
from app.main import create_app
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


def _make_llm_result(beat: Beat, emotion: str = "alert") -> LLMCallResult:
    turn = SceneTurnResponse(
        beat_number=beat.beat_number,
        partner_character=beat.speaker,
        reply_line=beat.text,
        emotion=emotion,
        action_cue="Raises lantern",
        coaching_note="Hold the silence.",
    )
    return LLMCallResult(
        parsed=turn,
        model="mock-gemini",
        temperature=0.7,
        attempts=1,
        latency_ms=10.0,
        prompt_tokens=50,
        completion_tokens=20,
        total_tokens=70,
        raw_text=turn.model_dump_json(),
    )


class TestRehearsalAPI(unittest.TestCase):
    def test_upload_session_and_turn_pass_and_fail_paths(self) -> None:
        beats = load_beats(DEFAULT_SCENE_PATH)
        raw_bytes = DEFAULT_SCENE_PATH.read_bytes()
        mock_llm = MagicMock()
        mock_llm.generate_turn.return_value = _make_llm_result(beats[1])

        with tempfile.TemporaryDirectory() as tmp_dir:
            with SceneIndexer(
                persist_dir=Path(tmp_dir) / "chroma",
                collection_name="test_api_flow",
                encoder=_deterministic_encoder,
            ) as indexer:
                app = create_app(
                    indexer=indexer,
                    llm_client=mock_llm,
                    session_db_path=Path(tmp_dir) / "sessions.db",
                )
                with TestClient(app) as client:
                    # 1. Reject non-.txt upload
                    bad_up = client.post(
                        "/upload",
                        files={"file": ("script.docx", b"binary", "application/octet-stream")},
                    )
                    self.assertEqual(bad_up.status_code, 400)

                    # 2. Upload Hamlet scene and a second unrelated scene to test script_id scoping
                    up_main = client.post(
                        "/upload",
                        files={"file": ("hamlet.txt", raw_bytes, "text/plain")},
                    )
                    self.assertEqual(up_main.status_code, 201)
                    main_data = up_main.json()
                    script_id = main_data["script_id"]
                    self.assertEqual(main_data["characters"], ["BERNARDO", "FRANCISCO"])
                    self.assertEqual(main_data["total_beats"], 11)

                    up_other = client.post(
                        "/upload",
                        files={
                            "file": (
                                "other.txt",
                                b"ROMEO: Secret distractor line from another script.\nJULIET: Hi.\n",
                                "text/plain",
                            )
                        },
                    )
                    self.assertEqual(up_other.status_code, 201)
                    self.assertNotEqual(up_other.json()["script_id"], script_id)

                    # 3. Missing script_id / session_id return HTTP 404
                    missing_script = client.post(
                        "/session",
                        json={"script_id": "script-missing", "user_character": "BERNARDO"},
                    )
                    self.assertEqual(missing_script.status_code, 404)

                    missing_session = client.post(
                        "/turn",
                        json={"session_id": "sess-missing", "user_line": "Who's there?"},
                    )
                    self.assertEqual(missing_session.status_code, 404)

                    # 4. Create session (user is BERNARDO, beat 0 belongs to user)
                    sess_res = client.post(
                        "/session",
                        json={
                            "script_id": script_id,
                            "user_character": "BERNARDO",
                            "threshold": 0.85,
                            "temperature": 0.7,
                        },
                    )
                    self.assertEqual(sess_res.status_code, 201)
                    session_id = sess_res.json()["session_id"]
                    self.assertEqual(sess_res.json()["current_beat_index"], 0)
                    self.assertIsNone(sess_res.json()["opening_partner_turn"])

                    # 5. FAIL path: wrong line returns FAIL details and keeps beat index unchanged
                    fail_res = client.post(
                        "/turn",
                        json={"session_id": session_id, "user_line": "Good morning everyone"},
                    )
                    self.assertEqual(fail_res.status_code, 200)
                    fail_body = fail_res.json()
                    self.assertEqual(fail_body["verdict"], "FAIL")
                    self.assertFalse(fail_body["passed"])
                    self.assertEqual(fail_body["accuracy"], 0.0)
                    self.assertEqual(fail_body["missed"], ["whos", "there"])
                    self.assertEqual(
                        fail_body["extra"], ["good", "morning", "everyone"]
                    )
                    self.assertTrue(len(fail_body["diff"]) > 0)
                    self.assertEqual(fail_body["current_beat_index"], 0)
                    self.assertIsNone(fail_body["reply_line"])
                    mock_llm.generate_turn.assert_not_called()

                    # 6. PASS path: accurate line advances index, filters spoilers & script_id
                    pass_res = client.post(
                        "/turn",
                        json={"session_id": session_id, "user_line": "Who's there?"},
                    )
                    self.assertEqual(pass_res.status_code, 200)
                    pass_body = pass_res.json()
                    self.assertEqual(pass_body["verdict"], "PASS")
                    self.assertTrue(pass_body["passed"])
                    self.assertEqual(pass_body["accuracy"], 1.0)
                    self.assertEqual(pass_body["missed"], [])
                    self.assertEqual(pass_body["extra"], [])
                    self.assertEqual(pass_body["current_beat_index"], 2)
                    self.assertEqual(pass_body["reply_line"], beats[1].text)
                    self.assertEqual(pass_body["emotion"], "alert")
                    self.assertEqual(pass_body["action_cue"], "Raises lantern")
                    self.assertEqual(pass_body["coaching_note"], "Hold the silence.")

                    # Verify prompt passed to LLM contains beat #1 only (no future beats, no other script)
                    sent_prompt = mock_llm.generate_turn.call_args.args[0]
                    self.assertIn("Beat #1:", sent_prompt)
                    self.assertNotIn("Beat #3:", sent_prompt)
                    self.assertNotIn("Secret distractor", sent_prompt)

    def test_session_opening_partner_turn_when_beat_zero_is_ai(self) -> None:
        beats = load_beats(DEFAULT_SCENE_PATH)
        raw_bytes = DEFAULT_SCENE_PATH.read_bytes()
        mock_llm = MagicMock()
        mock_llm.generate_turn.return_value = _make_llm_result(beats[0], emotion="tense")

        with tempfile.TemporaryDirectory() as tmp_dir:
            with SceneIndexer(
                persist_dir=Path(tmp_dir) / "chroma",
                collection_name="test_api_opening",
                encoder=_deterministic_encoder,
            ) as indexer:
                app = create_app(
                    indexer=indexer,
                    llm_client=mock_llm,
                    session_db_path=Path(tmp_dir) / "sessions.db",
                )
                with TestClient(app) as client:
                    script_id = client.post(
                        "/upload",
                        files={"file": ("hamlet.txt", raw_bytes, "text/plain")},
                    ).json()["script_id"]

                    res = client.post(
                        "/session",
                        json={"script_id": script_id, "user_character": "FRANCISCO"},
                    )
                    self.assertEqual(res.status_code, 201)
                    body = res.json()
                    self.assertEqual(body["current_beat_index"], 1)
                    self.assertEqual(body["opening_partner_turn"]["partner_character"], "BERNARDO")
                    self.assertEqual(body["opening_partner_turn"]["emotion"], "tense")

    def test_turn_llm_server_error_returns_503_without_advancing_beat_index(self) -> None:
        raw_bytes = DEFAULT_SCENE_PATH.read_bytes()
        mock_llm = MagicMock()
        mock_llm.generate_turn.side_effect = ServerError(
            503,
            {"error": {"code": 503, "message": "overloaded", "status": "UNAVAILABLE"}},
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            with SceneIndexer(
                persist_dir=Path(tmp_dir) / "chroma",
                collection_name="test_api_503",
                encoder=_deterministic_encoder,
            ) as indexer:
                app = create_app(
                    indexer=indexer,
                    llm_client=mock_llm,
                    session_db_path=Path(tmp_dir) / "sessions.db",
                )
                with TestClient(app) as client:
                    script_id = client.post(
                        "/upload",
                        files={"file": ("hamlet.txt", raw_bytes, "text/plain")},
                    ).json()["script_id"]
                    session_id = client.post(
                        "/session",
                        json={"script_id": script_id, "user_character": "BERNARDO"},
                    ).json()["session_id"]

                    with self.assertLogs("app.main", level="ERROR"):
                        res = client.post(
                            "/turn",
                            json={"session_id": session_id, "user_line": "Who's there?"},
                        )
                    self.assertEqual(res.status_code, 503)

                    stored = app.state.session_store.get_session(session_id)
                    self.assertIsNotNone(stored)
                    assert stored is not None
                    self.assertEqual(stored.current_beat_index, 0)
                    self.assertEqual(len(stored.turns), 1)
                    self.assertIsNotNone(stored.turns[0].error)
                    self.assertIsNone(stored.turns[0].partner_reply)

    def test_turn_on_final_user_line_completes_scene_without_llm_call(self) -> None:
        short_script = b"ALICE: Ready?\nBOB: Always.\nALICE: Let us go.\n"
        beats = [
            Beat(
                beat_number=1,
                speaker="ALICE",
                text="Ready?",
                objective="Check",
                emotion="calm",
            ),
            Beat(
                beat_number=2,
                speaker="BOB",
                text="Always.",
                objective="Confirm",
                emotion="steady",
            ),
        ]
        mock_llm = MagicMock()
        mock_llm.generate_turn.return_value = _make_llm_result(beats[1])

        with tempfile.TemporaryDirectory() as tmp_dir:
            with SceneIndexer(
                persist_dir=Path(tmp_dir) / "chroma",
                collection_name="test_api_complete",
                encoder=_deterministic_encoder,
            ) as indexer:
                app = create_app(
                    indexer=indexer,
                    llm_client=mock_llm,
                    session_db_path=Path(tmp_dir) / "sessions.db",
                )
                with TestClient(app) as client:
                    script_id = client.post(
                        "/upload",
                        files={"file": ("short.txt", short_script, "text/plain")},
                    ).json()["script_id"]
                    session_id = client.post(
                        "/session",
                        json={"script_id": script_id, "user_character": "ALICE"},
                    ).json()["session_id"]

                    t1 = client.post(
                        "/turn",
                        json={"session_id": session_id, "user_line": "Ready?"},
                    )
                    self.assertEqual(t1.status_code, 200)
                    self.assertEqual(t1.json()["current_beat_index"], 2)
                    self.assertFalse(t1.json()["scene_complete"])

                    t2 = client.post(
                        "/turn",
                        json={"session_id": session_id, "user_line": "Let us go."},
                    )
                    self.assertEqual(t2.status_code, 200)
                    self.assertEqual(t2.json()["verdict"], "PASS")
                    self.assertTrue(t2.json()["scene_complete"])
                    self.assertEqual(t2.json()["current_beat_index"], 3)
                    self.assertEqual(mock_llm.generate_turn.call_count, 1)


if __name__ == "__main__":
    unittest.main()
