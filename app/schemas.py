"""Pydantic v2 schemas for scene beats, partner turns, and rehearsal sessions."""

from __future__ import annotations

from datetime import datetime, timezone

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Beat(BaseModel):
    """A single dramatic beat or line cue within a scene."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    beat_number: int = Field(ge=1, description="1-based sequence number of the beat.")
    speaker: str = Field(min_length=1, description="Character delivering the line.")
    text: str = Field(min_length=1, description="Spoken dialogue for this beat.")
    objective: str = Field(min_length=1, description="Character's playable objective.")
    emotion: str = Field(min_length=1, description="Dominant emotional tone.")
    stage_direction: str | None = Field(
        default=None, description="Optional physical action or blocking note."
    )


class SceneTurnResponse(BaseModel):
    """Structured LLM output for a single AI scene-partner turn."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    beat_number: int = Field(ge=1, description="Beat number the partner is responding on.")
    partner_character: str = Field(min_length=1, description="AI partner character name.")
    reply_line: str = Field(min_length=1, description="Spoken reply delivered in character.")
    emotion: str = Field(min_length=1, description="Intended emotional delivery.")
    action_cue: str | None = Field(
        default=None, description="Optional physical or vocal cue for the turn."
    )
    coaching_note: str | None = Field(
        default=None, description="Optional brief rehearsal note for the actor."
    )


class RehearsalSession(BaseModel):
    """State of an ongoing or completed scene rehearsal session."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    session_id: str = Field(min_length=1, description="Unique identifier for the session.")
    scene_title: str = Field(min_length=1, description="Title of the scene being rehearsed.")
    user_character: str = Field(min_length=1, description="Character played by the user.")
    partner_character: str = Field(min_length=1, description="Character played by the AI.")
    beats: list[Beat] = Field(default_factory=list, description="Ordered scene beats.")
    turns: list[SceneTurnResponse] = Field(
        default_factory=list, description="Partner turns recorded during rehearsal."
    )
    current_beat_index: int = Field(
        default=0, ge=0, description="0-based index of the next beat to play."
    )
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="UTC timestamp when the session was created.",
    )

    @model_validator(mode="after")
    def _validate_beat_index(self) -> RehearsalSession:
        if self.beats and self.current_beat_index > len(self.beats):
            raise ValueError(
                f"current_beat_index ({self.current_beat_index}) cannot exceed "
                f"number of beats ({len(self.beats)})"
            )
        return self
