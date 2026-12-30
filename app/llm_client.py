"""Minimal google-genai client with temperature sweep, logging, and single JSON retry."""

from __future__ import annotations

import logging
import os
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.genai.errors import ServerError
from pydantic import ValidationError

from .schemas import SceneTurnResponse

load_dotenv()

logger = logging.getLogger(__name__)

DEFAULT_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
DEFAULT_TEMPERATURES: tuple[float, ...] = (0.0, 0.7)
SYSTEM_INSTRUCTION = (
    "You are an AI screen-rehearsal scene partner. "
    "Respond strictly as valid JSON matching the SceneTurnResponse schema."
)
MAX_JSON_RETRIES = 1
DEFAULT_MAX_SERVER_RETRIES = 3
DEFAULT_BACKOFF_BASE_SECONDS = 1.0
_UNSET: Any = object()


@dataclass(frozen=True)
class LLMCallResult:
    """Validated partner turn paired with call telemetry."""

    parsed: SceneTurnResponse
    model: str
    temperature: float
    attempts: int
    latency_ms: float
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None
    raw_text: str


def _extract_tokens(response: Any) -> tuple[int | None, int | None, int | None]:
    usage = getattr(response, "usage_metadata", None)
    if usage is None:
        return None, None, None
    return (
        getattr(usage, "prompt_token_count", None),
        getattr(usage, "candidates_token_count", None),
        getattr(usage, "total_token_count", None),
    )


class LLMClient:
    """Wrapper around google-genai for structured SceneTurnResponse generation."""

    def __init__(
        self,
        client: genai.Client | Any | None = None,
        model: str = DEFAULT_MODEL,
        system_instruction: str = SYSTEM_INSTRUCTION,
        fallback_model: str | None = _UNSET,
        max_server_retries: int = DEFAULT_MAX_SERVER_RETRIES,
        backoff_base_seconds: float = DEFAULT_BACKOFF_BASE_SECONDS,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if client is None:
            api_key = os.getenv("GEMINI_API_KEY")
            if not api_key:
                raise RuntimeError(
                    "GEMINI_API_KEY is not set. Add it to .env or your environment."
                )
            client = genai.Client(api_key=api_key)
        if max_server_retries < 0:
            raise ValueError("max_server_retries must be >= 0")
        if backoff_base_seconds < 0:
            raise ValueError("backoff_base_seconds must be >= 0")

        raw_fallback = (
            os.getenv("GEMINI_FALLBACK_MODEL")
            if fallback_model is _UNSET
            else fallback_model
        )
        cleaned_fallback = (raw_fallback or "").strip() or None
        if cleaned_fallback == model:
            cleaned_fallback = None

        self.client = client
        self.model = model
        self.fallback_model = cleaned_fallback
        self.system_instruction = system_instruction
        self.max_server_retries = max_server_retries
        self.backoff_base_seconds = backoff_base_seconds
        self.sleep_fn = sleep_fn

    def _call_with_server_retries(
        self,
        *,
        model: str,
        contents: str,
        config: types.GenerateContentConfig,
        temperature: float,
    ) -> tuple[Any, float]:
        """Call generate_content with exponential backoff on google.genai ServerError."""
        max_attempts = 1 + self.max_server_retries
        total_elapsed_ms = 0.0

        for attempt in range(1, max_attempts + 1):
            started = time.perf_counter()
            try:
                response = self.client.models.generate_content(
                    model=model,
                    contents=contents,
                    config=config,
                )
                total_elapsed_ms += (time.perf_counter() - started) * 1000.0
                return response, total_elapsed_ms
            except ServerError as exc:
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                total_elapsed_ms += elapsed_ms
                code = getattr(exc, "code", None)
                if attempt >= max_attempts:
                    logger.error(
                        "LLM server error exhausted retries | model=%s temp=%.2f "
                        "status=%s attempt=%d/%d latency_ms=%.1f error=%s",
                        model,
                        temperature,
                        code,
                        attempt,
                        max_attempts,
                        elapsed_ms,
                        exc,
                    )
                    raise
                delay = self.backoff_base_seconds * (2 ** (attempt - 1))
                logger.warning(
                    "LLM server error; retrying | model=%s temp=%.2f status=%s "
                    "attempt=%d/%d backoff_s=%.1f latency_ms=%.1f error=%s",
                    model,
                    temperature,
                    code,
                    attempt,
                    max_attempts,
                    delay,
                    elapsed_ms,
                    exc,
                )
                self.sleep_fn(delay)

        raise RuntimeError("Unreachable server retry loop exit.")

    def _generate_turn_with_model(
        self,
        *,
        model: str,
        prompt: str,
        temperature: float,
    ) -> LLMCallResult:
        """Generate a validated SceneTurnResponse for one model with one JSON retry."""
        active_prompt = prompt
        total_latency_ms = 0.0
        max_attempts = 1 + MAX_JSON_RETRIES

        for attempt in range(1, max_attempts + 1):
            config = types.GenerateContentConfig(
                system_instruction=self.system_instruction,
                temperature=temperature,
                response_mime_type="application/json",
                response_json_schema=SceneTurnResponse.model_json_schema(),
            )

            response, elapsed_ms = self._call_with_server_retries(
                model=model,
                contents=active_prompt,
                config=config,
                temperature=temperature,
            )
            total_latency_ms += elapsed_ms

            prompt_tokens, completion_tokens, total_tokens = _extract_tokens(response)
            raw_text = (getattr(response, "text", None) or "").strip()

            try:
                if not raw_text:
                    raise ValueError("Model returned empty response text.")
                parsed = SceneTurnResponse.model_validate_json(raw_text)
            except (ValidationError, ValueError) as exc:
                logger.warning(
                    "LLM JSON validation failed | model=%s temp=%.2f attempt=%d/%d "
                    "latency_ms=%.1f prompt_tokens=%s completion_tokens=%s "
                    "total_tokens=%s error=%s",
                    model,
                    temperature,
                    attempt,
                    max_attempts,
                    elapsed_ms,
                    prompt_tokens,
                    completion_tokens,
                    total_tokens,
                    exc,
                )
                if attempt >= max_attempts:
                    raise
                active_prompt = (
                    f"{prompt}\n\n"
                    "Your previous response failed JSON schema validation.\n"
                    f"Error: {exc}\n"
                    f"Invalid response: {raw_text}\n"
                    "Return ONLY corrected valid JSON matching SceneTurnResponse."
                )
                continue

            logger.info(
                "LLM call succeeded | model=%s temp=%.2f attempt=%d/%d "
                "latency_ms=%.1f prompt_tokens=%s completion_tokens=%s total_tokens=%s",
                model,
                temperature,
                attempt,
                max_attempts,
                elapsed_ms,
                prompt_tokens,
                completion_tokens,
                total_tokens,
            )
            return LLMCallResult(
                parsed=parsed,
                model=model,
                temperature=temperature,
                attempts=attempt,
                latency_ms=total_latency_ms,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                raw_text=raw_text,
            )

        raise RuntimeError("Unreachable retry loop exit.")

    def generate_turn(
        self,
        prompt: str,
        temperature: float = 0.0,
    ) -> LLMCallResult:
        """Generate a validated SceneTurnResponse with ServerError retries and fallback."""
        models_to_try = [self.model]
        if self.fallback_model:
            models_to_try.append(self.fallback_model)

        for idx, model in enumerate(models_to_try):
            try:
                return self._generate_turn_with_model(
                    model=model,
                    prompt=prompt,
                    temperature=temperature,
                )
            except ServerError as exc:
                has_fallback = idx + 1 < len(models_to_try)
                if not has_fallback:
                    raise
                logger.warning(
                    "Primary model failed with ServerError; falling back | "
                    "primary=%s fallback=%s status=%s error=%s",
                    model,
                    models_to_try[idx + 1],
                    getattr(exc, "code", None),
                    exc,
                )

        raise RuntimeError("Unreachable model fallback exit.")

    def temperature_sweep(
        self,
        prompt: str,
        temperatures: Sequence[float] = DEFAULT_TEMPERATURES,
    ) -> list[LLMCallResult]:
        """Run the same prompt across multiple temperatures (default: 0.0 and 0.7)."""
        return [
            self.generate_turn(prompt=prompt, temperature=temp)
            for temp in temperatures
        ]


def build_demo_prompt(scene_text: str) -> str:
    """Build a minimal prompt from the raw scene text for a temperature sweep."""
    return (
        "Given the scene below, play FRANCISCO responding to beat 1 "
        "('Who's there?' by BERNARDO).\n\n"
        f"{scene_text}"
    )


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
    )
    scene_path = Path(__file__).resolve().parent.parent / "data" / "raw_scene.txt"
    scene_text = scene_path.read_text(encoding="utf-8")

    try:
        client = LLMClient()
    except RuntimeError as exc:
        logger.error("%s", exc)
        return 1

    results = client.temperature_sweep(build_demo_prompt(scene_text))
    for result in results:
        print(
            f"\n=== temperature={result.temperature} | attempts={result.attempts} "
            f"| latency_ms={result.latency_ms:.1f} | total_tokens={result.total_tokens} ==="
        )
        print(result.parsed.model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
