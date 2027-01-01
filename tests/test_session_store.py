"""Unit tests for SQLite-backed SessionStore and restart persistence."""

from __future__ import annotations

import hashlib
import math
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
from google.genai.errors import ServerError

from app.indexer import SceneIndexer
from app.ingest import DEFAULT_SCENE_PATH, load_beats
from app.llm_client import LLMCallResult
from app.main import create_app
from app.schemas import Beat, SceneTurnResponse
from app.session_store import SessionStore, TurnHistoryEntry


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


def _make_llm_result(beat: Beat) -> LLMCallResult:
    turn = SceneTurnResponse(
        beat_number=beat.beat_number,
        partner_character=beat.speaker,
        reply_line=beat.text,
        emotion="alert",
        action_cue="Raises lantern",
        coaching_note="Stay sharp.",
    )
    return LLMCallResult(
        parsed=turn,
        model="mock-gemini",
        temperature=0.7,
        attempts=1,
        latency_ms=9.0,
        prompt_tokens=45,
        completion_tokens=18,
        total_tokens=63,
        raw_text=turn.model_dump_json(),
    )


class TestSessionStore(unittest.TestCase):
    def test_create_update_and_reload_across_fresh_store_instance(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "nested" / "sessions.db"
            with patch.dict(os.environ, {"SESSION_DB_PATH": str(db_path)}):
                with SessionStore() as store:
                    self.assertTrue(db_path.is_file())
                    self.assertIsNone(store.get_session("missing"))

                    created = store.create_session(
                        session_id="sess-1",
                        script_id="script-1",
                        scene_title="Hamlet 1.1",
                        user_character="BERNARDO",
                        partner_character="FRANCISCO",
                        threshold=0.85,
                        temperature=0.7,
                    )
                    self.assertEqual(created.current_beat_index, 0)
                    self.assertEqual(created.status, "active")

                    # Failed turn appended without advancing current_beat_index.
                    failed_entry = TurnHistoryEntry(
                        beat_number=1,
                        user_line="Hello?",
                        passed=False,
                        accuracy=0.0,
                        missed=["whos", "there"],
                        extra=["hello"],
                        diff=["-whos", "-there", "+hello"],
                    )
                    after_fail = store.append_turn("sess-1", failed_entry)
                    self.assertEqual(after_fail.current_beat_index, 0)
                    self.assertEqual(after_fail.status, "active")
                    self.assertEqual(len(after_fail.turns), 1)

                    # Passing turn advances beat index and records partner_reply.
                    partner_reply = {
                        "beat_number": 2,
                        "partner_character": "FRANCISCO",
                        "reply_line": "Nay, answer me: stand, and unfold yourself.",
                        "emotion": "alert",
                        "action_cue": None,
                        "coaching_note": None,
                    }
                    passed_entry = TurnHistoryEntry(
                        beat_number=1,
                        user_line="Who's there?",
                        passed=True,
                        accuracy=1.0,
                        missed=[],
                        extra=[],
                        diff=["whos", "there"],
                        partner_reply=partner_reply,
                    )
                    after_pass = store.update_session(
                        "sess-1",
                        current_beat_index=2,
                        status="completed",
                        last_user_line="Who's there?",
                        append_turn=passed_entry,
                    )
                    self.assertEqual(after_pass.current_beat_index, 2)
                    self.assertEqual(after_pass.status, "completed")
                    self.assertGreaterEqual(after_pass.updated_at, created.created_at)

                # Fresh SessionStore instance reads all persisted state back from SQLite.
                with SessionStore(db_path=db_path) as reloaded:
                    fetched = reloaded.get_session("sess-1")
                    self.assertIsNotNone(fetched)
                    assert fetched is not None
                    self.assertEqual(fetched.script_id, "script-1")
                    self.assertEqual(fetched.user_character, "BERNARDO")
                    self.assertEqual(fetched.threshold, 0.85)
                    self.assertEqual(fetched.temperature, 0.7)
                    self.assertEqual(fetched.current_beat_index, 2)
                    self.assertEqual(fetched.status, "completed")
                    self.assertEqual(fetched.last_user_line, "Who's there?")
                    self.assertEqual(len(fetched.turns), 2)
                    self.assertFalse(fetched.turns[0].passed)
                    self.assertEqual(fetched.turns[0].missed, ["whos", "there"])
                    self.assertTrue(fetched.turns[1].passed)
                    self.assertEqual(fetched.turns[1].partner_reply, partner_reply)
                    self.assertEqual(len(reloaded.list_sessions()), 1)

    def test_update_missing_session_raises_key_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            with SessionStore(db_path=Path(tmp_dir) / "sessions.db") as store:
                with self.assertRaises(KeyError):
                    store.update_session("nonexistent", current_beat_index=1)

    def test_api_session_and_turn_history_survive_server_restart(self) -> None:
        beats = load_beats(DEFAULT_SCENE_PATH)
        raw_bytes = DEFAULT_SCENE_PATH.read_bytes()

        with tempfile.TemporaryDirectory() as tmp_dir:
            chroma_dir = Path(tmp_dir) / "chroma"
            db_path = Path(tmp_dir) / "sessions.db"

            # Server instance #1: upload script, create session, fail turn, hit 503.
            failing_llm = MagicMock()
            failing_llm.generate_turn.side_effect = ServerError(
                503,
                {"error": {"code": 503, "message": "overloaded", "status": "UNAVAILABLE"}},
            )
            with SceneIndexer(
                persist_dir=chroma_dir,
                collection_name="restart_test",
                encoder=_deterministic_encoder,
            ) as indexer1:
                app1 = create_app(
                    indexer=indexer1,
                    llm_client=failing_llm,
                    session_db_path=db_path,
                )
                with TestClient(app1) as client1:
                    script_id = client1.post(
                        "/upload",
                        files={"file": ("hamlet.txt", raw_bytes, "text/plain")},
                    ).json()["script_id"]
                    session_id = client1.post(
                        "/session",
                        json={"script_id": script_id, "user_character": "BERNARDO"},
                    ).json()["session_id"]

                    fail_res = client1.post(
                        "/turn",
                        json={"session_id": session_id, "user_line": "wrong line"},
                    )
                    self.assertEqual(fail_res.status_code, 200)
                    self.assertEqual(fail_res.json()["verdict"], "FAIL")
                    self.assertEqual(fail_res.json()["current_beat_index"], 0)

                    with self.assertLogs("app.main", level="ERROR"):
                        err_res = client1.post(
                            "/turn",
                            json={"session_id": session_id, "user_line": "Who's there?"},
                        )
                    self.assertEqual(err_res.status_code, 503)

            # Server instance #2 (simulated restart): fresh indexer, store, and app.
            healthy_llm = MagicMock()
            healthy_llm.generate_turn.return_value = _make_llm_result(beats[1])
            with SceneIndexer(
                persist_dir=chroma_dir,
                collection_name="restart_test",
                encoder=_deterministic_encoder,
            ) as indexer2:
                app2 = create_app(
                    indexer=indexer2,
                    llm_client=healthy_llm,
                    session_db_path=db_path,
                )
                with TestClient(app2) as client2:
                    # Existing session survives restart with beat index still at 0.
                    fetched = client2.get(f"/sessions/{session_id}")
                    self.assertEqual(fetched.status_code, 200)
                    self.assertEqual(fetched.json()["current_beat_index"], 0)
                    self.assertEqual(len(fetched.json()["beats"]), 11)

                    # Previous FAIL and 503 attempts are preserved in SQLite history.
                    persisted_before = app2.state.session_store.get_session(session_id)
                    assert persisted_before is not None
                    self.assertEqual(len(persisted_before.turns), 2)
                    self.assertFalse(persisted_before.turns[0].passed)
                    self.assertTrue(persisted_before.turns[1].passed)
                    self.assertIn("ServerError", persisted_before.turns[1].error or "")

                    # Retry succeeds after restart and advances beat index to 2.
                    ok_res = client2.post(
                        "/turn",
                        json={"session_id": session_id, "user_line": "Who's there?"},
                    )
                    self.assertEqual(ok_res.status_code, 200)
                    self.assertEqual(ok_res.json()["verdict"], "PASS")
                    self.assertEqual(ok_res.json()["current_beat_index"], 2)
                    self.assertEqual(ok_res.json()["reply_line"], beats[1].text)

                    persisted_after = app2.state.session_store.get_session(session_id)
                    assert persisted_after is not None
                    self.assertEqual(persisted_after.current_beat_index, 2)
                    self.assertEqual(len(persisted_after.turns), 3)
                    self.assertEqual(persisted_after.status, "active")


if __name__ == "__main__":
    unittest.main()
