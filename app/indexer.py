"""Persistent ChromaDB indexer with idempotent beat upsert and spoiler-safe retrieval."""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import chromadb

from .ingest import load_beats
from .schemas import Beat

DEFAULT_PERSIST_DIR = Path(__file__).resolve().parent.parent / "chroma_db"
DEFAULT_COLLECTION_NAME = "scene_beats"
DEFAULT_EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL", "intfloat/multilingual-e5-small"
)

EncoderFn = Callable[[list[str]], list[list[float]]]


def _beat_id(scene_id: str, beat_number: int) -> str:
    return f"{scene_id}:beat:{beat_number}"


def _format_beat_document(beat: Beat) -> str:
    prefix = f"[{beat.stage_direction}] " if beat.stage_direction else ""
    return f"{prefix}{beat.speaker}: {beat.text}"


def _beat_metadata(scene_id: str, beat: Beat) -> dict[str, str | int]:
    return {
        "scene_id": scene_id,
        "script_id": scene_id,
        "beat_number": int(beat.beat_number),
        "speaker": beat.speaker,
        "character": beat.speaker,
        "text": beat.text,
        "objective": beat.objective,
        "emotion": beat.emotion,
        "stage_direction": beat.stage_direction or "",
    }


class SceneIndexer:
    """Indexes validated Beat objects in persistent ChromaDB with strict spoiler filtering."""

    def __init__(
        self,
        persist_dir: str | Path = DEFAULT_PERSIST_DIR,
        collection_name: str = DEFAULT_COLLECTION_NAME,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        *,
        encoder: EncoderFn | None = None,
        client: chromadb.ClientAPI | None = None,
    ) -> None:
        self.persist_dir = Path(persist_dir)
        self.collection_name = collection_name
        self.model_name = model_name
        self._encoder = encoder
        self._model: Any | None = None

        self._owns_client = client is None
        if client is None:
            self.persist_dir.mkdir(parents=True, exist_ok=True)
            client = chromadb.PersistentClient(path=str(self.persist_dir))
        self.client = client
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def close(self) -> None:
        """Stop the underlying ChromaDB system and release persistent file handles."""
        if not self._owns_client:
            return
        system = getattr(self.client, "_system", None)
        if system is not None:
            try:
                system.stop()
            finally:
                from chromadb.api.shared_system_client import SharedSystemClient

                SharedSystemClient.clear_system_cache()
        self._owns_client = False

    def __enter__(self) -> SceneIndexer:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _encode(self, texts: list[str]) -> list[list[float]]:
        if self._encoder is not None:
            return self._encoder(texts)

        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)

        vectors = self._model.encode(texts, normalize_embeddings=True)
        return [vec.tolist() for vec in vectors]

    def ingest_beats(
        self,
        beats: Sequence[Beat],
        *,
        scene_id: str = "default",
    ) -> int:
        """Idempotently upsert beats into ChromaDB keyed by `(scene_id, beat_number)`."""
        if not beats:
            return 0

        seen_numbers: set[int] = set()
        ids: list[str] = []
        documents: list[str] = []
        metadatas: list[dict[str, str | int]] = []

        for beat in beats:
            if beat.beat_number in seen_numbers:
                raise ValueError(
                    f"Duplicate beat_number {beat.beat_number} for scene_id={scene_id!r}"
                )
            seen_numbers.add(beat.beat_number)
            ids.append(_beat_id(scene_id, beat.beat_number))
            documents.append(_format_beat_document(beat))
            metadatas.append(_beat_metadata(scene_id, beat))

        embeddings = self._encode(documents)
        self.collection.upsert(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
            embeddings=embeddings,
        )
        return len(beats)

    def count(self) -> int:
        """Return total number of indexed beats in the collection."""
        return int(self.collection.count())

    def get_script_beats(self, script_id: str) -> list[Beat]:
        """Reconstruct ordered Beat models for a previously indexed `script_id`."""
        result = self.collection.get(
            where={"$or": [{"script_id": script_id}, {"scene_id": script_id}]},
            include=["documents", "metadatas"],
        )
        documents = result.get("documents") or []
        metadatas = result.get("metadatas") or []

        beats: list[Beat] = []
        for doc, meta in zip(documents, metadatas):
            if meta is None:
                continue
            speaker = str(meta.get("character") or meta.get("speaker") or "").strip()
            stage_direction = str(meta.get("stage_direction") or "").strip() or None
            text = str(meta.get("text") or "").strip()
            if not text and doc:
                cleaned = doc
                if stage_direction:
                    prefix = f"[{stage_direction}] "
                    if cleaned.startswith(prefix):
                        cleaned = cleaned[len(prefix) :]
                speaker_prefix = f"{speaker}: "
                if speaker and cleaned.startswith(speaker_prefix):
                    cleaned = cleaned[len(speaker_prefix) :]
                text = cleaned.strip()

            beats.append(
                Beat(
                    beat_number=int(meta["beat_number"]),
                    speaker=speaker,
                    text=text,
                    objective=str(meta.get("objective") or "Respond in scene"),
                    emotion=str(meta.get("emotion") or "neutral"),
                    stage_direction=stage_direction,
                )
            )

        beats.sort(key=lambda beat: beat.beat_number)
        return beats

    def retrieve_past_beats(
        self,
        query: str,
        current_beat_index: int,
        *,
        scene_id: str | None = None,
        n_results: int = 5,
    ) -> list[dict[str, Any]]:
        """Retrieve relevant beats strictly obeying `beat_number < current_beat_index`."""
        if current_beat_index <= 1 or n_results <= 0:
            return []

        total = self.count()
        if total == 0:
            return []

        beat_filter: dict[str, Any] = {"beat_number": {"$lt": int(current_beat_index)}}
        if scene_id is not None:
            where_filter: dict[str, Any] = {
                "$and": [{"scene_id": scene_id}, beat_filter]
            }
        else:
            where_filter = beat_filter

        results = self.collection.query(
            query_embeddings=self._encode([query]),
            n_results=min(n_results, total),
            where=where_filter,
            include=["documents", "metadatas", "distances"],
        )

        ids = (results.get("ids") or [[]])[0]
        documents = (results.get("documents") or [[]])[0]
        metadatas = (results.get("metadatas") or [[]])[0]
        distances = (results.get("distances") or [[]])[0]

        matches: list[dict[str, Any]] = []
        for item_id, doc, meta, dist in zip(ids, documents, metadatas, distances):
            if meta is None:
                continue
            beat_number = int(meta["beat_number"])
            if beat_number >= current_beat_index:
                continue
            matches.append(
                {
                    "id": item_id,
                    "beat_number": beat_number,
                    "document": doc,
                    "metadata": meta,
                    "distance": dist,
                }
            )
        return matches


def main() -> None:
    beats = load_beats()
    indexer = SceneIndexer()
    indexer.ingest_beats(beats, scene_id="hamlet_1_1")
    first_count = indexer.count()
    indexer.ingest_beats(beats, scene_id="hamlet_1_1")
    second_count = indexer.count()
    print(f"Indexed count: first={first_count}, second={second_count} (idempotent)")

    current_beat = 5
    hits = indexer.retrieve_past_beats(
        "Who is at the watch?",
        current_beat_index=current_beat,
        scene_id="hamlet_1_1",
        n_results=5,
    )
    print(f"Retrieved {len(hits)} beats with beat_number < {current_beat}:")
    for hit in hits:
        print(
            f"  beat #{hit['beat_number']} (dist={hit['distance']:.4f}): {hit['document']}"
        )


if __name__ == "__main__":
    main()
