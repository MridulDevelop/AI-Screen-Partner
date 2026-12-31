"""FastAPI Phase 1 API wiring ingest, indexer, line checker, LLMClient, and schemas."""

from __future__ import annotations

import logging
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, File, HTTPException, UploadFile
from google.genai.errors import ServerError
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .indexer import DEFAULT_PERSIST_DIR, SceneIndexer
from .ingest import DEFAULT_SCENE_PATH, load_beats, parse_scene_text
from .line_checker import DEFAULT_THRESHOLD, LineCheckResult, check_line
from .llm_client import LLMClient
from .rehearsal import DEFAULT_SCENE_ID, DEFAULT_TEMPERATURE, _infer_characters, build_partner_prompt
from .schemas import Beat, RehearsalSession, SceneTurnResponse

logger = logging.getLogger(__name__)


class IngestRequest(BaseModel):
    """Request body for parsing and indexing a scene script."""

    model_config = ConfigDict(extra="forbid")

    scene_id: str = Field(default=DEFAULT_SCENE_ID, min_length=1)
    scene_text: str | None = None
    scene_path: str | None = None


class IngestResponse(BaseModel):
    """Result of scene ingestion and ChromaDB upsert."""

    model_config = ConfigDict(extra="forbid")

    scene_id: str
    beat_count: int = Field(ge=0)
    speakers: list[str]
    beats: list[Beat]


class CreateSessionRequest(BaseModel):
    """Request body for starting a new rehearsal session."""

    model_config = ConfigDict(extra="forbid")

    scene_id: str = Field(default=DEFAULT_SCENE_ID, min_length=1)
    scene_title: str | None = None
    scene_text: str | None = None
    scene_path: str | None = None
    user_character: str | None = None
    threshold: float = Field(default=DEFAULT_THRESHOLD, ge=0.0, le=1.0)
    temperature: float = Field(default=DEFAULT_TEMPERATURE, ge=0.0, le=2.0)


class LineCheckRequest(BaseModel):
    """Request body for stateless word-level line accuracy checks."""

    model_config = ConfigDict(extra="forbid")

    expected: str
    spoken: str
    threshold: float = Field(default=DEFAULT_THRESHOLD, ge=0.0, le=1.0)


class UploadScriptResponse(BaseModel):
    """Result of uploading a `.txt` script via multipart form data."""

    model_config = ConfigDict(extra="forbid")

    script_id: str
    characters: list[str]
    total_beats: int = Field(ge=0)


class SessionStartRequest(BaseModel):
    """Request body for `POST /session`."""

    model_config = ConfigDict(extra="forbid")

    script_id: str = Field(min_length=1)
    user_character: str = Field(min_length=1)
    threshold: float = Field(default=DEFAULT_THRESHOLD, ge=0.0, le=1.0)
    temperature: float = Field(default=DEFAULT_TEMPERATURE, ge=0.0, le=2.0)


class SessionStartResponse(BaseModel):
    """Response body for `POST /session`."""

    model_config = ConfigDict(extra="forbid")

    session_id: str
    current_beat_index: int = Field(ge=0)
    opening_partner_turn: SceneTurnResponse | None = None


class SimpleTurnRequest(BaseModel):
    """Request body for `POST /turn`."""

    model_config = ConfigDict(extra="forbid")

    session_id: str = Field(min_length=1)
    user_line: str


class SimpleTurnResponse(BaseModel):
    """Response body for `POST /turn` covering both FAIL and PASS paths."""

    model_config = ConfigDict(extra="forbid")

    verdict: Literal["PASS", "FAIL"]
    passed: bool
    accuracy: float = Field(ge=0.0, le=1.0)
    missed: list[str]
    extra: list[str]
    diff: list[str]
    current_beat_index: int = Field(ge=0)
    reply_line: str | None = None
    emotion: str | None = None
    action_cue: str | None = None
    coaching_note: str | None = None
    partner_turn: SceneTurnResponse | None = None
    scene_complete: bool = False


class TurnRequest(BaseModel):
    """Request body for advancing a rehearsal session by one beat."""

    model_config = ConfigDict(extra="forbid")

    spoken_line: str | None = None
    threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    n_context: int = Field(default=5, ge=1, le=50)


class TurnResponse(BaseModel):
    """Result of completing either a user beat or an AI partner beat."""

    model_config = ConfigDict(extra="forbid")

    role: str
    beat_number: int = Field(ge=1)
    session: RehearsalSession
    line_check: LineCheckResult | None = None
    partner_turn: SceneTurnResponse | None = None
    model: str | None = None
    latency_ms: float | None = None
    total_tokens: int | None = None


def _load_scene_beats(scene_text: str | None, scene_path: str | None) -> tuple[list[Beat], str]:
    if scene_text is not None:
        return parse_scene_text(scene_text), "custom_scene"
    path = Path(scene_path) if scene_path else DEFAULT_SCENE_PATH
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"Scene file not found: {path}")
    return load_beats(path), path.stem


def _unique_speakers(beats: list[Beat]) -> list[str]:
    speakers: list[str] = []
    for beat in beats:
        if beat.speaker not in speakers:
            speakers.append(beat.speaker)
    return speakers


def create_app(
    *,
    indexer: SceneIndexer | None = None,
    llm_client: LLMClient | Any | None = None,
    persist_dir: Path = DEFAULT_PERSIST_DIR,
) -> FastAPI:
    """Create the FastAPI app with optional injected indexer and LLM client."""
    owns_indexer = indexer is None

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        active_indexer = getattr(app.state, "indexer", None)
        if owns_indexer and active_indexer is not None:
            active_indexer.close()
            app.state.indexer = None

    app = FastAPI(
        title="AI Scene Partner API",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.indexer = indexer
    app.state.llm_client = llm_client
    app.state.persist_dir = persist_dir
    app.state.scripts: dict[str, dict[str, Any]] = {}
    app.state.sessions: dict[str, RehearsalSession] = {}
    app.state.session_meta: dict[str, dict[str, Any]] = {}

    def get_indexer() -> SceneIndexer:
        if app.state.indexer is None:
            app.state.indexer = SceneIndexer(persist_dir=app.state.persist_dir)
        return app.state.indexer

    def get_llm_client() -> LLMClient | Any:
        if app.state.llm_client is None:
            try:
                app.state.llm_client = LLMClient()
            except RuntimeError as exc:
                raise HTTPException(status_code=503, detail=str(exc)) from exc
        return app.state.llm_client

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/upload", response_model=UploadScriptResponse, status_code=201)
    async def upload_script(file: UploadFile = File(...)) -> UploadScriptResponse:
        filename = (file.filename or "").strip()
        if not filename.lower().endswith(".txt"):
            raise HTTPException(
                status_code=400, detail="Only .txt script files are supported."
            )
        raw_bytes = await file.read()
        try:
            script_text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise HTTPException(
                status_code=400, detail="Uploaded script must be valid UTF-8 text."
            ) from exc

        beats = parse_scene_text(script_text)
        if not beats:
            raise HTTPException(
                status_code=400, detail="Uploaded script contains no dialogue beats."
            )

        script_id = f"script-{uuid.uuid4().hex[:8]}"
        characters = _unique_speakers(beats)
        get_indexer().ingest_beats(beats, scene_id=script_id)
        app.state.scripts[script_id] = {
            "title": Path(filename).stem,
            "beats": beats,
            "characters": characters,
        }
        return UploadScriptResponse(
            script_id=script_id,
            characters=characters,
            total_beats=len(beats),
        )

    @app.post("/session", response_model=SessionStartResponse, status_code=201)
    def start_session(payload: SessionStartRequest) -> SessionStartResponse:
        script_entry = app.state.scripts.get(payload.script_id)
        if script_entry is None:
            raise HTTPException(
                status_code=404, detail=f"Script not found: {payload.script_id}"
            )

        beats: list[Beat] = script_entry["beats"]
        try:
            user_char, partner_char = _infer_characters(beats, payload.user_character)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        session = RehearsalSession(
            session_id=f"sess-{uuid.uuid4().hex[:8]}",
            scene_title=script_entry["title"],
            user_character=user_char,
            partner_character=partner_char,
            beats=beats,
            current_beat_index=0,
        )

        opening_turn: SceneTurnResponse | None = None
        if beats[0].speaker != user_char:
            past_hits = get_indexer().retrieve_past_beats(
                query=beats[0].text,
                current_beat_index=beats[0].beat_number,
                scene_id=payload.script_id,
                n_results=5,
            )
            prompt = build_partner_prompt(
                scene_title=session.scene_title,
                user_character=user_char,
                partner_character=partner_char,
                current_beat=beats[0],
                past_hits=past_hits,
                last_user_line=None,
            )
            client = get_llm_client()
            try:
                llm_result = client.generate_turn(prompt, temperature=payload.temperature)
            except ServerError as exc:
                raise HTTPException(
                    status_code=503,
                    detail=f"Partner model unavailable for opening turn: {exc}",
                ) from exc
            except (ValidationError, ValueError) as exc:
                raise HTTPException(
                    status_code=502,
                    detail=f"Partner model returned invalid JSON for opening turn: {exc}",
                ) from exc

            opening_turn = llm_result.parsed
            session.turns.append(opening_turn)
            session.current_beat_index = 1

        app.state.sessions[session.session_id] = session
        app.state.session_meta[session.session_id] = {
            "scene_id": payload.script_id,
            "threshold": payload.threshold,
            "temperature": payload.temperature,
            "last_user_line": None,
        }
        return SessionStartResponse(
            session_id=session.session_id,
            current_beat_index=session.current_beat_index,
            opening_partner_turn=opening_turn,
        )

    @app.post("/turn", response_model=SimpleTurnResponse)
    def submit_turn(payload: SimpleTurnRequest) -> SimpleTurnResponse:
        session = app.state.sessions.get(payload.session_id)
        if session is None:
            raise HTTPException(
                status_code=404, detail=f"Session not found: {payload.session_id}"
            )
        if session.current_beat_index >= len(session.beats):
            raise HTTPException(
                status_code=409, detail="Rehearsal session is already complete."
            )

        meta = app.state.session_meta[payload.session_id]
        script_id: str = meta["scene_id"]
        original_index = session.current_beat_index
        user_beat = session.beats[original_index]

        if user_beat.speaker != session.user_character:
            raise HTTPException(
                status_code=409,
                detail=(
                    f"Expected partner turn ({user_beat.speaker}) at "
                    f"beat_index={original_index}, not user ({session.user_character})."
                ),
            )

        check = check_line(
            user_beat.text,
            payload.user_line,
            threshold=meta["threshold"],
        )
        if not check.passed:
            return SimpleTurnResponse(
                verdict="FAIL",
                passed=False,
                accuracy=check.similarity,
                missed=check.missed_words,
                extra=check.extra_words,
                diff=check.diff,
                current_beat_index=session.current_beat_index,
            )

        partner_index = original_index + 1
        if partner_index >= len(session.beats):
            meta["last_user_line"] = payload.user_line
            session.current_beat_index = partner_index
            return SimpleTurnResponse(
                verdict="PASS",
                passed=True,
                accuracy=check.similarity,
                missed=check.missed_words,
                extra=check.extra_words,
                diff=check.diff,
                current_beat_index=session.current_beat_index,
                scene_complete=True,
            )

        partner_beat = session.beats[partner_index]
        # Strictly filter ChromaDB by `script_id` and `beat_number < partner_beat.beat_number`.
        past_hits = get_indexer().retrieve_past_beats(
            query=payload.user_line,
            current_beat_index=partner_beat.beat_number,
            scene_id=script_id,
            n_results=5,
        )
        prompt = build_partner_prompt(
            scene_title=session.scene_title,
            user_character=session.user_character,
            partner_character=session.partner_character,
            current_beat=partner_beat,
            past_hits=past_hits,
            last_user_line=payload.user_line,
        )
        client = get_llm_client()
        try:
            llm_result = client.generate_turn(prompt, temperature=meta["temperature"])
        except ServerError as exc:
            logger.error(
                "POST /turn failed with ServerError | session=%s beat_index=%d error=%s",
                payload.session_id,
                original_index,
                exc,
            )
            raise HTTPException(
                status_code=503,
                detail=(
                    f"Partner model unavailable at beat_index={original_index}: {exc}"
                ),
            ) from exc
        except (ValidationError, ValueError) as exc:
            raise HTTPException(
                status_code=502,
                detail=(
                    f"Partner model returned invalid JSON at "
                    f"beat_index={original_index}: {exc}"
                ),
            ) from exc

        turn = llm_result.parsed
        meta["last_user_line"] = payload.user_line
        session.turns.append(turn)
        session.current_beat_index = partner_index + 1
        return SimpleTurnResponse(
            verdict="PASS",
            passed=True,
            accuracy=check.similarity,
            missed=check.missed_words,
            extra=check.extra_words,
            diff=check.diff,
            current_beat_index=session.current_beat_index,
            reply_line=turn.reply_line,
            emotion=turn.emotion,
            action_cue=turn.action_cue,
            coaching_note=turn.coaching_note,
            partner_turn=turn,
            scene_complete=session.current_beat_index >= len(session.beats),
        )

    @app.post("/scenes/ingest", response_model=IngestResponse)
    def ingest_scene(payload: IngestRequest) -> IngestResponse:
        beats, _ = _load_scene_beats(payload.scene_text, payload.scene_path)
        if not beats:
            raise HTTPException(status_code=400, detail="Scene contains no dialogue beats.")
        get_indexer().ingest_beats(beats, scene_id=payload.scene_id)
        return IngestResponse(
            scene_id=payload.scene_id,
            beat_count=len(beats),
            speakers=_unique_speakers(beats),
            beats=beats,
        )

    @app.post("/check-line", response_model=LineCheckResult)
    def check_line_endpoint(payload: LineCheckRequest) -> LineCheckResult:
        return check_line(
            expected=payload.expected,
            spoken=payload.spoken,
            threshold=payload.threshold,
        )

    @app.post("/sessions", response_model=RehearsalSession, status_code=201)
    def create_session(payload: CreateSessionRequest) -> RehearsalSession:
        beats, inferred_title = _load_scene_beats(payload.scene_text, payload.scene_path)
        if not beats:
            raise HTTPException(status_code=400, detail="Scene contains no dialogue beats.")

        try:
            user_char, partner_char = _infer_characters(beats, payload.user_character)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        get_indexer().ingest_beats(beats, scene_id=payload.scene_id)
        session = RehearsalSession(
            session_id=f"sess-{uuid.uuid4().hex[:8]}",
            scene_title=payload.scene_title or inferred_title,
            user_character=user_char,
            partner_character=partner_char,
            beats=beats,
            current_beat_index=0,
        )
        app.state.sessions[session.session_id] = session
        app.state.session_meta[session.session_id] = {
            "scene_id": payload.scene_id,
            "threshold": payload.threshold,
            "temperature": payload.temperature,
            "last_user_line": None,
        }
        return session

    @app.get("/sessions/{session_id}", response_model=RehearsalSession)
    def get_session(session_id: str) -> RehearsalSession:
        session = app.state.sessions.get(session_id)
        if session is None:
            raise HTTPException(status_code=404, detail=f"Session not found: {session_id}")
        return session

    @app.post("/sessions/{session_id}/turn", response_model=TurnResponse)
    def advance_turn(session_id: str, payload: TurnRequest) -> TurnResponse:
        session = app.state.sessions.get(session_id)
        if session is None:
            raise HTTPException(status_code=404, detail=f"Session not found: {session_id}")
        if session.current_beat_index >= len(session.beats):
            raise HTTPException(status_code=409, detail="Rehearsal session is already complete.")

        meta = app.state.session_meta[session_id]
        beat = session.beats[session.current_beat_index]

        if beat.speaker == session.user_character:
            if payload.spoken_line is None:
                raise HTTPException(
                    status_code=400,
                    detail=f"spoken_line is required for {beat.speaker} (Beat #{beat.beat_number}).",
                )
            threshold = meta["threshold"] if payload.threshold is None else payload.threshold
            check = check_line(beat.text, payload.spoken_line, threshold=threshold)
            meta["last_user_line"] = payload.spoken_line
            session.current_beat_index += 1
            return TurnResponse(
                role="user",
                beat_number=beat.beat_number,
                session=session,
                line_check=check,
            )

        # Partner turn: strictly enforce beat_number < current beat's beat_number.
        last_user_line = meta["last_user_line"]
        past_hits = get_indexer().retrieve_past_beats(
            query=last_user_line or beat.text,
            current_beat_index=beat.beat_number,
            scene_id=meta["scene_id"],
            n_results=payload.n_context,
        )
        prompt = build_partner_prompt(
            scene_title=session.scene_title,
            user_character=session.user_character,
            partner_character=session.partner_character,
            current_beat=beat,
            past_hits=past_hits,
            last_user_line=last_user_line,
        )
        temperature = (
            meta["temperature"] if payload.temperature is None else payload.temperature
        )
        client = get_llm_client()
        try:
            llm_result = client.generate_turn(prompt, temperature=temperature)
        except ServerError as exc:
            logger.error(
                "API partner turn failed at session=%s beat_index=%d: %s",
                session_id,
                session.current_beat_index,
                exc,
            )
            raise HTTPException(
                status_code=503,
                detail=(
                    f"Partner model unavailable at beat_index={session.current_beat_index}: {exc}"
                ),
            ) from exc
        except (ValidationError, ValueError) as exc:
            raise HTTPException(
                status_code=502,
                detail=(
                    f"Partner model returned invalid JSON at "
                    f"beat_index={session.current_beat_index}: {exc}"
                ),
            ) from exc

        turn = llm_result.parsed
        session.turns.append(turn)
        session.current_beat_index += 1
        return TurnResponse(
            role="partner",
            beat_number=beat.beat_number,
            session=session,
            partner_turn=turn,
            model=llm_result.model,
            latency_ms=llm_result.latency_ms,
            total_tokens=llm_result.total_tokens,
        )

    return app


app = create_app()
