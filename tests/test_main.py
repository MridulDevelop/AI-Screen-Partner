"""Unit tests for the Phase 1 FastAPI endpoints."""

from __future__ import annotations

import hashlib
import math
import tempfile
import unittest
from pathlib import Path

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


class _FakeLLMClient:
    def __init__(self, beats_by_number: dict[int, Beat], fail_on: set[int] | None = None) -> None:
        self.beats_by_number = beats_by_number
        self.fail_on = fail_on or set()
        self.prompts: list[str] = []

    def generate_turn(self, prompt: str, temperature: float = 0.0) -> LLMCallResult:
        self.prompts.append(prompt)
        marker = "Current turn to perform (beat_number="
        start = prompt.index(marker) + len(marker)
        end = prompt.index(")", start)
        beat_num = int(prompt[start:end])
        if beat_num in self.fail_on:
            raise ServerError(
                503,
                {"error": {"code": 503, "message": "overloaded", "status": "UNAVAILABLE"}},
            )
        beat = self.beats_by_number[beat_num]
        parsed = SceneTurnResponse(
            beat_number=beat.beat_number,
            partner_character=beat.speaker,
            reply_line=beat.text,
            emotion="alert",
        )
        return LLMCallResult(
            parsed=parsed,
            model="fake-gemini",
            temperature=temperature,
            attempts=1,
            latency_ms=8.0,
            prompt_tokens=40,
            completion_tokens=15,
            total_tokens=55,
            raw_text=parsed.model_dump_json(),
        )


class TestFastAPIApp(unittest.TestCase):
    def test_health_ingest_check_line_and_session_turns(self) -> None:
        beats = load_beats(DEFAULT_SCENE_PATH)
        fake_llm = _FakeLLMClient({b.beat_number: b for b in beats})

        with tempfile.TemporaryDirectory() as tmp_dir:
            with SceneIndexer(
                persist_dir=Path(tmp_dir) / "chroma",
                collection_name="api_test",
                encoder=_deterministic_encoder,
            ) as indexer:
                app = create_app(
                    indexer=indexer,
                    llm_client=fake_llm,
                    session_db_path=Path(tmp_dir) / "sessions.db",
                )
                with TestClient(app) as client:
                    # Health check
                    res = client.get("/health")
                    self.assertEqual(res.status_code, 200)
                    self.assertEqual(res.json(), {"status": "ok"})

                    # Ingest default scene (idempotent)
                    ing1 = client.post("/scenes/ingest", json={"scene_id": "hamlet_api"})
                    ing2 = client.post("/scenes/ingest", json={"scene_id": "hamlet_api"})
                    self.assertEqual(ing1.status_code, 200)
                    self.assertEqual(ing2.status_code, 200)
                    self.assertEqual(ing1.json()["beat_count"], 11)
                    self.assertEqual(indexer.count(), 11)

                    # Stateless line check
                    chk = client.post(
                        "/check-line",
                        json={
                            "expected": "Who's there?",
                            "spoken": "whos there",
                            "threshold": 0.85,
                        },
                    )
                    self.assertEqual(chk.status_code, 200)
                    self.assertTrue(chk.json()["passed"])

                    # Create rehearsal session
                    sess_res = client.post(
                        "/sessions",
                        json={"scene_id": "hamlet_api", "user_character": "BERNARDO"},
                    )
                    self.assertEqual(sess_res.status_code, 201)
                    session_id = sess_res.json()["session_id"]
                    self.assertEqual(sess_res.json()["current_beat_index"], 0)

                    # User turn without spoken_line -> 400
                    bad_turn = client.post(f"/sessions/{session_id}/turn", json={})
                    self.assertEqual(bad_turn.status_code, 400)

                    # Beat 1 (user: BERNARDO)
                    t1 = client.post(
                        f"/sessions/{session_id}/turn",
                        json={"spoken_line": "Who's there?"},
                    )
                    self.assertEqual(t1.status_code, 200)
                    self.assertEqual(t1.json()["role"], "user")
                    self.assertTrue(t1.json()["line_check"]["passed"])
                    self.assertEqual(t1.json()["session"]["current_beat_index"], 1)

                    # Beat 2 (partner: FRANCISCO) — spoiler-safe context
                    t2 = client.post(f"/sessions/{session_id}/turn", json={})
                    self.assertEqual(t2.status_code, 200)
                    self.assertEqual(t2.json()["role"], "partner")
                    self.assertEqual(t2.json()["partner_turn"]["beat_number"], 2)
                    self.assertEqual(t2.json()["session"]["current_beat_index"], 2)
                    self.assertIn("Beat #1:", fake_llm.prompts[0])
                    self.assertNotIn("Beat #3:", fake_llm.prompts[0])

                    # Fetch session reflects updated state
                    fetched = client.get(f"/sessions/{session_id}")
                    self.assertEqual(fetched.status_code, 200)
                    self.assertEqual(fetched.json()["current_beat_index"], 2)
                    self.assertEqual(len(fetched.json()["turns"]), 1)

    def test_partner_server_error_keeps_beat_index_intact(self) -> None:
        beats = load_beats(DEFAULT_SCENE_PATH)[:3]
        fake_llm = _FakeLLMClient({b.beat_number: b for b in beats}, fail_on={2})

        with tempfile.TemporaryDirectory() as tmp_dir:
            with SceneIndexer(
                persist_dir=Path(tmp_dir) / "chroma",
                collection_name="api_err_test",
                encoder=_deterministic_encoder,
            ) as indexer:
                app = create_app(
                    indexer=indexer,
                    llm_client=fake_llm,
                    session_db_path=Path(tmp_dir) / "sessions.db",
                )
                with TestClient(app) as client:
                    sess_res = client.post(
                        "/sessions",
                        json={
                            "scene_id": "hamlet_err",
                            "user_character": "BERNARDO",
                        },
                    )
                    session_id = sess_res.json()["session_id"]

                    # Beat 1 (user) succeeds -> index becomes 1
                    client.post(
                        f"/sessions/{session_id}/turn",
                        json={"spoken_line": "Who's there?"},
                    )
                    # Beat 2 (partner) raises ServerError -> 503, index stays 1
                    with self.assertLogs("app.main", level="ERROR"):
                        t2 = client.post(f"/sessions/{session_id}/turn", json={})
                    self.assertEqual(t2.status_code, 503)

                    fetched = client.get(f"/sessions/{session_id}")
                    self.assertEqual(fetched.json()["current_beat_index"], 1)
                    self.assertEqual(fetched.json()["turns"], [])

    def test_upload_and_session_with_metadata_and_opening_partner_turn(self) -> None:
        raw_bytes = DEFAULT_SCENE_PATH.read_bytes()
        beats = load_beats(DEFAULT_SCENE_PATH)
        fake_llm = _FakeLLMClient({b.beat_number: b for b in beats})

        with tempfile.TemporaryDirectory() as tmp_dir:
            with SceneIndexer(
                persist_dir=Path(tmp_dir) / "chroma",
                collection_name="api_upload_test",
                encoder=_deterministic_encoder,
            ) as indexer:
                app = create_app(
                    indexer=indexer,
                    llm_client=fake_llm,
                    session_db_path=Path(tmp_dir) / "sessions.db",
                )
                with TestClient(app) as client:
                    # Reject non-.txt uploads
                    bad = client.post(
                        "/upload",
                        files={"file": ("scene.pdf", b"not text", "application/pdf")},
                    )
                    self.assertEqual(bad.status_code, 400)

                    # Upload valid .txt script
                    up = client.post(
                        "/upload",
                        files={"file": ("hamlet.txt", raw_bytes, "text/plain")},
                    )
                    self.assertEqual(up.status_code, 201)
                    up_body = up.json()
                    script_id = up_body["script_id"]
                    self.assertEqual(up_body["characters"], ["BERNARDO", "FRANCISCO"])
                    self.assertEqual(up_body["total_beats"], 11)

                    # Verify ChromaDB metadata contains script_id, beat_number, character
                    stored = indexer.retrieve_past_beats(
                        "Who's there?",
                        current_beat_index=2,
                        scene_id=script_id,
                        n_results=5,
                    )
                    self.assertEqual(len(stored), 1)
                    meta = stored[0]["metadata"]
                    self.assertEqual(meta["script_id"], script_id)
                    self.assertEqual(meta["beat_number"], 1)
                    self.assertEqual(meta["character"], "BERNARDO")

                    # Start session where user is BERNARDO (beat 0 is user -> no opening AI turn)
                    s_user = client.post(
                        "/session",
                        json={"script_id": script_id, "user_character": "BERNARDO"},
                    )
                    self.assertEqual(s_user.status_code, 201)
                    self.assertEqual(s_user.json()["current_beat_index"], 0)
                    self.assertIsNone(s_user.json()["opening_partner_turn"])
                    self.assertIsNotNone(
                        app.state.session_store.get_session(s_user.json()["session_id"])
                    )

                    # Start session where user is FRANCISCO (beat 0 belongs to AI -> opening turn)
                    s_ai = client.post(
                        "/session",
                        json={
                            "script_id": script_id,
                            "user_character": "FRANCISCO",
                            "threshold": 0.9,
                            "temperature": 0.5,
                        },
                    )
                    self.assertEqual(s_ai.status_code, 201)
                    ai_body = s_ai.json()
                    self.assertEqual(ai_body["current_beat_index"], 1)
                    self.assertEqual(ai_body["opening_partner_turn"]["beat_number"], 1)
                    self.assertEqual(
                        ai_body["opening_partner_turn"]["partner_character"], "BERNARDO"
                    )
                    self.assertIsNotNone(
                        app.state.session_store.get_session(ai_body["session_id"])
                    )


if __name__ == "__main__":
    unittest.main()
