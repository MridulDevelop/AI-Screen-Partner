"""Minimal google-genai client with temperature sweep, logging, and single JSON retry."""

from __future__ import annotations

import logging
import os
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import types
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
    ) -> None:
        if client is None:
            api_key = os.getenv("GEMINI_API_KEY")
            if not api_key:
                raise RuntimeError(
                    "GEMINI_API_KEY is not set. Add it to .env or your environment."
                )
            client = genai.Client(api_key=api_key)
        self.client = client
        self.model = model
        self.system_instruction = system_instruction

    def generate_turn(
        self,
        prompt: str,
        temperature: float = 0.0,
    ) -> LLMCallResult:
        """Generate a validated SceneTurnResponse with at most one JSON repair retry."""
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

            started = time.perf_counter()
            response = self.client.models.generate_content(
                model=self.model,
                contents=active_prompt,
                config=config,
            )
            elapsed_ms = (time.perf_counter() - started) * 1000.0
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
                    self.model,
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
                self.model,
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
                model=self.model,
                temperature=temperature,
                attempts=attempt,
                latency_ms=total_latency_ms,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                raw_text=raw_text,
            )

        raise RuntimeError("Unreachable retry loop exit.")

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
