"""Unit tests for scene ingestion and persistent ChromaDB indexing."""

from __future__ import annotations

import hashlib
import math
import tempfile
import unittest
from pathlib import Path

from app.indexer import SceneIndexer
from app.ingest import DEFAULT_SCENE_PATH, load_beats, parse_scene_text
from app.schemas import Beat


def _deterministic_encoder(texts: list[str], dim: int = 8) -> list[list[float]]:
    """Lightweight unit-normalized hash embedding for fast, offline unit tests."""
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


class TestIngest(unittest.TestCase):
    def test_load_raw_scene_produces_validated_beats(self) -> None:
        beats = load_beats(DEFAULT_SCENE_PATH)
        self.assertEqual(len(beats), 11)
        self.assertTrue(all(isinstance(b, Beat) for b in beats))
        self.assertEqual([b.beat_number for b in beats], list(range(1, 12)))
        self.assertEqual(beats[0].speaker, "BERNARDO")
        self.assertEqual(beats[0].text, "Who's there?")
        self.assertEqual(
            beats[0].stage_direction,
            "FRANCISCO at his post. Enter to him BERNARDO.",
        )
        self.assertIsNone(beats[1].stage_direction)

    def test_parse_scene_text_skips_metadata_and_handles_continuations(self) -> None:
        sample = (
            "Title: Demo\n"
            "Author: Unknown\n"
            "Setting: Stage\n\n"
            "[Lights up.]\n"
            "[Rain falls.]\n"
            "ALICE: First line\n"
            "continued here.\n"
            "BOB: Reply line.\n"
        )
        beats = parse_scene_text(
            sample,
            default_objective="Test objective",
            default_emotion="calm",
        )
        self.assertEqual(len(beats), 2)
        self.assertEqual(beats[0].stage_direction, "Lights up. Rain falls.")
        self.assertEqual(beats[0].text, "First line continued here.")
        self.assertEqual(beats[0].objective, "Test objective")
        self.assertEqual(beats[0].emotion, "calm")
        self.assertEqual(beats[1].beat_number, 2)
        self.assertEqual(beats[1].speaker, "BOB")


class TestSceneIndexer(unittest.TestCase):
    def test_idempotent_ingestion_across_reopen(self) -> None:
        beats = load_beats(DEFAULT_SCENE_PATH)
        with tempfile.TemporaryDirectory() as tmp_dir:
            chroma_dir = Path(tmp_dir) / "chroma"
            with SceneIndexer(
                persist_dir=chroma_dir,
                collection_name="test_beats",
                encoder=_deterministic_encoder,
            ) as indexer:
                inserted_first = indexer.ingest_beats(beats, scene_id="hamlet_1_1")
                count_first = indexer.count()
                inserted_second = indexer.ingest_beats(beats, scene_id="hamlet_1_1")
                count_second = indexer.count()

                self.assertEqual(inserted_first, 11)
                self.assertEqual(inserted_second, 11)
                self.assertEqual(count_first, 11)
                self.assertEqual(count_second, 11)

            # Re-open PersistentClient on same directory and re-ingest with updated text.
            with SceneIndexer(
                persist_dir=chroma_dir,
                collection_name="test_beats",
                encoder=_deterministic_encoder,
            ) as reopened:
                self.assertEqual(reopened.count(), 11)
                updated_beat = beats[0].model_copy(update={"emotion": "alarmed"})
                reopened.ingest_beats([updated_beat], scene_id="hamlet_1_1")
                self.assertEqual(reopened.count(), 11)

                results = reopened.retrieve_past_beats(
                    "Who's there?",
                    current_beat_index=2,
                    scene_id="hamlet_1_1",
                    n_results=5,
                )
                self.assertEqual(len(results), 1)
                self.assertEqual(results[0]["metadata"]["emotion"], "alarmed")

    def test_duplicate_beat_numbers_in_batch_rejected(self) -> None:
        dup = Beat(
            beat_number=1,
            speaker="A",
            text="Hi",
            objective="Greet",
            emotion="neutral",
        )
        with tempfile.TemporaryDirectory() as tmp_dir:
            with SceneIndexer(
                persist_dir=Path(tmp_dir) / "chroma",
                collection_name="dup_beats",
                encoder=_deterministic_encoder,
            ) as indexer:
                with self.assertRaises(ValueError):
                    indexer.ingest_beats([dup, dup], scene_id="s1")

    def test_spoiler_filtering_strictly_enforces_beat_number_lt_current(self) -> None:
        beats = load_beats(DEFAULT_SCENE_PATH)
        with tempfile.TemporaryDirectory() as tmp_dir:
            with SceneIndexer(
                persist_dir=Path(tmp_dir) / "chroma",
                collection_name="spoiler_test",
                encoder=_deterministic_encoder,
            ) as indexer:
                indexer.ingest_beats(beats, scene_id="hamlet_1_1")

                # At beat 0 or 1 there are no strictly earlier beats (beat_number >= 1).
                self.assertEqual(
                    indexer.retrieve_past_beats(
                        "Horatio Marcellus",
                        current_beat_index=0,
                        scene_id="hamlet_1_1",
                    ),
                    [],
                )
                self.assertEqual(
                    indexer.retrieve_past_beats(
                        "Horatio Marcellus",
                        current_beat_index=1,
                        scene_id="hamlet_1_1",
                    ),
                    [],
                )

                # Query specifically using future beat #11 words while at beat 5.
                results = indexer.retrieve_past_beats(
                    "Horatio and Marcellus rivals of my watch make haste",
                    current_beat_index=5,
                    scene_id="hamlet_1_1",
                    n_results=20,
                )
                returned_numbers = {r["beat_number"] for r in results}
                self.assertEqual(returned_numbers, {1, 2, 3, 4})
                self.assertTrue(all(n < 5 for n in returned_numbers))

                # At beat 12, all 11 beats are strictly in the past.
                all_past = indexer.retrieve_past_beats(
                    "night watch",
                    current_beat_index=12,
                    scene_id="hamlet_1_1",
                    n_results=20,
                )
                self.assertEqual(len(all_past), 11)
                self.assertTrue(all(r["beat_number"] < 12 for r in all_past))

    def test_scene_id_scopes_retrieval(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            with SceneIndexer(
                persist_dir=Path(tmp_dir) / "chroma",
                collection_name="multi_scene",
                encoder=_deterministic_encoder,
            ) as indexer:
                indexer.ingest_beats(
                    [
                        Beat(
                            beat_number=1,
                            speaker="ALICE",
                            text="Secret clue alpha",
                            objective="Reveal",
                            emotion="tense",
                        )
                    ],
                    scene_id="scene_a",
                )
                indexer.ingest_beats(
                    [
                        Beat(
                            beat_number=1,
                            speaker="BOB",
                            text="Other scene beta",
                            objective="Deflect",
                            emotion="calm",
                        )
                    ],
                    scene_id="scene_b",
                )

                hits = indexer.retrieve_past_beats(
                    "Secret clue alpha",
                    current_beat_index=3,
                    scene_id="scene_b",
                    n_results=5,
                )
                self.assertEqual(len(hits), 1)
                self.assertEqual(hits[0]["metadata"]["scene_id"], "scene_b")


if __name__ == "__main__":
    unittest.main()
