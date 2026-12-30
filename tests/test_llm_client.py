"""Tests for LLMClient temperature sweep, logging, and single JSON retry guard."""

from __future__ import annotations

import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from google.genai.errors import ServerError
from pydantic import ValidationError

from app.llm_client import DEFAULT_TEMPERATURES, LLMClient


def _server_error(code: int = 503, message: str = "overloaded") -> ServerError:
    status = "UNAVAILABLE" if code == 503 else "DEADLINE_EXCEEDED"
    return ServerError(code, {"error": {"code": code, "message": message, "status": status}})


def _fake_response(
    text: str,
    prompt_tokens: int = 42,
    completion_tokens: int = 18,
    total_tokens: int = 60,
) -> SimpleNamespace:
    return SimpleNamespace(
        text=text,
        usage_metadata=SimpleNamespace(
            prompt_token_count=prompt_tokens,
            candidates_token_count=completion_tokens,
            total_token_count=total_tokens,
        ),
    )


class _FakeModels:
    def __init__(self, responses: list[SimpleNamespace | BaseException]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, object]] = []

    def generate_content(
        self, model: str, contents: str, config: object
    ) -> SimpleNamespace:
        self.calls.append({"model": model, "contents": contents, "config": config})
        item = self._responses.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


class _FakeGenAIClient:
    def __init__(self, responses: list[SimpleNamespace | BaseException]) -> None:
        self.models = _FakeModels(responses)


VALID_TURN_JSON = json.dumps(
    {
        "beat_number": 1,
        "partner_character": "FRANCISCO",
        "reply_line": "Nay, answer me: stand, and unfold yourself.",
        "emotion": "alert",
        "action_cue": "Steps forward",
        "coaching_note": "Challenge immediately.",
    }
)


class TestLLMClient(unittest.TestCase):
    def test_generate_turn_logs_latency_and_tokens(self) -> None:
        fake = _FakeGenAIClient([_fake_response(VALID_TURN_JSON, 100, 25, 125)])
        client = LLMClient(client=fake, model="gemini-test")

        with self.assertLogs("app.llm_client", level="INFO") as cm:
            result = client.generate_turn("Prompt text", temperature=0.0)

        self.assertEqual(result.attempts, 1)
        self.assertEqual(result.temperature, 0.0)
        self.assertEqual(result.prompt_tokens, 100)
        self.assertEqual(result.completion_tokens, 25)
        self.assertEqual(result.total_tokens, 125)
        self.assertGreaterEqual(result.latency_ms, 0.0)
        self.assertEqual(result.parsed.partner_character, "FRANCISCO")

        joined = "\n".join(cm.output)
        self.assertIn("latency_ms=", joined)
        self.assertIn("prompt_tokens=100", joined)
        self.assertIn("completion_tokens=25", joined)
        self.assertIn("total_tokens=125", joined)

    def test_single_json_retry_succeeds_on_second_attempt(self) -> None:
        fake = _FakeGenAIClient(
            [
                _fake_response("not valid json"),
                _fake_response(VALID_TURN_JSON),
            ]
        )
        client = LLMClient(client=fake, model="gemini-test")

        with self.assertLogs("app.llm_client", level="INFO") as cm:
            result = client.generate_turn("Say your line.", temperature=0.7)

        self.assertEqual(result.attempts, 2)
        self.assertEqual(len(fake.models.calls), 2)
        retry_prompt = str(fake.models.calls[1]["contents"])
        self.assertIn("failed JSON schema validation", retry_prompt)
        self.assertIn("not valid json", retry_prompt)
        self.assertTrue(any("WARNING" in line for line in cm.output))

    def test_single_json_retry_stops_after_two_attempts(self) -> None:
        fake = _FakeGenAIClient(
            [
                _fake_response('{"bad": true}'),
                _fake_response('{"still_bad": true}'),
                _fake_response(VALID_TURN_JSON),
            ]
        )
        client = LLMClient(client=fake, model="gemini-test")

        with self.assertLogs("app.llm_client", level="WARNING"):
            with self.assertRaises(ValidationError):
                client.generate_turn("Say your line.", temperature=0.0)

        self.assertEqual(len(fake.models.calls), 2)

    def test_temperature_sweep_runs_at_0_and_0_7(self) -> None:
        fake = _FakeGenAIClient(
            [
                _fake_response(VALID_TURN_JSON),
                _fake_response(VALID_TURN_JSON),
            ]
        )
        client = LLMClient(client=fake, model="gemini-test")

        self.assertEqual(DEFAULT_TEMPERATURES, (0.0, 0.7))
        with self.assertLogs("app.llm_client", level="INFO"):
            results = client.temperature_sweep("Sweep prompt")

        self.assertEqual([r.temperature for r in results], [0.0, 0.7])
        temps = [getattr(call["config"], "temperature") for call in fake.models.calls]
        self.assertEqual(temps, [0.0, 0.7])

    def test_server_error_retries_three_times_with_exponential_backoff(self) -> None:
        sleeps: list[float] = []
        fake = _FakeGenAIClient(
            [
                _server_error(503),
                _server_error(504, "gateway timeout"),
                _server_error(503),
                _fake_response(VALID_TURN_JSON),
            ]
        )
        client = LLMClient(
            client=fake,
            model="gemini-primary",
            fallback_model=None,
            sleep_fn=sleeps.append,
        )

        with self.assertLogs("app.llm_client", level="WARNING"):
            result = client.generate_turn("Prompt", temperature=0.0)

        self.assertEqual(result.model, "gemini-primary")
        self.assertEqual(sleeps, [1.0, 2.0, 4.0])
        self.assertEqual(len(fake.models.calls), 4)

    def test_server_error_exhausted_falls_back_to_env_model(self) -> None:
        sleeps: list[float] = []
        fake = _FakeGenAIClient(
            [
                _server_error(503),
                _server_error(503),
                _server_error(504, "timeout"),
                _server_error(503),
                _fake_response(VALID_TURN_JSON),
            ]
        )
        with patch.dict(os.environ, {"GEMINI_FALLBACK_MODEL": "gemini-fallback"}):
            client = LLMClient(
                client=fake,
                model="gemini-primary",
                sleep_fn=sleeps.append,
            )

        with self.assertLogs("app.llm_client", level="WARNING"):
            result = client.generate_turn("Prompt", temperature=0.7)

        self.assertEqual(result.model, "gemini-fallback")
        self.assertEqual(sleeps, [1.0, 2.0, 4.0])
        self.assertEqual(
            [call["model"] for call in fake.models.calls],
            [
                "gemini-primary",
                "gemini-primary",
                "gemini-primary",
                "gemini-primary",
                "gemini-fallback",
            ],
        )

    def test_server_error_raises_after_retries_when_no_fallback(self) -> None:
        sleeps: list[float] = []
        fake = _FakeGenAIClient(
            [
                _server_error(503),
                _server_error(503),
                _server_error(504, "timeout"),
                _server_error(503),
            ]
        )
        client = LLMClient(
            client=fake,
            model="gemini-primary",
            fallback_model=None,
            sleep_fn=sleeps.append,
        )

        with self.assertLogs("app.llm_client", level="WARNING"):
            with self.assertRaises(ServerError):
                client.generate_turn("Prompt", temperature=0.0)

        self.assertEqual(sleeps, [1.0, 2.0, 4.0])
        self.assertEqual(len(fake.models.calls), 4)


if __name__ == "__main__":
    unittest.main()
