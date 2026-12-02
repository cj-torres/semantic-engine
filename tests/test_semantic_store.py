from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import hashlib
from pathlib import Path
import sqlite3
import stat
import tempfile
import unittest
from unittest.mock import patch

from semantic_engine import semantic_store
from semantic_engine.semantic_store import SemanticStore, initialize_database


PROFILE = {"model_id": "test-model", "vector_space_id": "test-space", "dimension": 2}


def source(path, revision="initial", tags=None):
    return {
        "path": path,
        "sha256": hashlib.sha256(revision.encode()).hexdigest(),
        "tags": tags or [],
    }


def passage(ordinal, vector, tags=None, text="Example passage"):
    return {
        "ordinal": ordinal,
        "locator": {"line_start": ordinal + 1, "line_end": ordinal + 1},
        "text": text,
        "tags": tags or [],
        "vector": vector,
    }


class SemanticStoreTests(unittest.TestCase):
    def test_opening_does_not_create_a_database(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "missing" / "test.sqlite3"
            with self.assertRaises(FileNotFoundError):
                SemanticStore(path)
            self.assertFalse(path.parent.exists())

    def test_initialization_is_private_and_safe_to_repeat(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "private" / "database ?#%.sqlite3"
            with ThreadPoolExecutor(max_workers=3) as pool:
                tuple(pool.map(initialize_database, [path] * 3))
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
            self.assertEqual(list(path.parent.iterdir()), [path])
            with SemanticStore(path) as store:
                store.replace_document(source("example.md"), [passage(0, [1, 0])], PROFILE)
            initialize_database(path)
            with SemanticStore(path) as store:
                self.assertEqual(store.search([1, 0], PROFILE, 1, [])[0]["path"], "example.md")

    def test_foreign_files_and_databases_are_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "foreign.sqlite3"
            path.write_bytes(b"other application data")
            with self.assertRaises(ValueError):
                initialize_database(path)
            self.assertEqual(path.read_bytes(), b"other application data")
            path.unlink()
            with closing(sqlite3.connect(path)) as connection:
                connection.execute("CREATE TABLE other (value TEXT)")
            original = path.read_bytes()
            with self.assertRaisesRegex(ValueError, "not a LOA semantic database"):
                initialize_database(path)
            with self.assertRaisesRegex(ValueError, "not a LOA semantic database"):
                SemanticStore(path)
            self.assertEqual(path.read_bytes(), original)

    def test_folder_search_checks_only_ranked_finalists_until_limit(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            db = root / "vectors.db"
            folder = root / "prefix"
            initialize_database(db)
            checked = []
            def allowed(path, digest):
                checked.append(Path(path).name)
                return not path.endswith("stale")

            with SemanticStore(db) as store:
                for name, vector in (("Z-stale", [1, 0]), ("Y-valid", [1, 1]), ("A-weak", [0, 1])):
                    store.replace_document(source(str(folder / name)), [passage(0, vector)], PROFILE)
                store.replace_document(source(str(root / "prefix-sibling")), [passage(0, [1, 0])], PROFILE)
                with patch.object(semantic_store, "_score", wraps=semantic_store._score) as score:
                    hits = store.search([1, 0], PROFILE, 1, [], folder=folder, document_allowed=allowed)
                self.assertEqual(score.call_count, 3)
                self.assertEqual([Path(h["path"]).name for h in hits], ["Y-valid"])
                self.assertEqual(checked, ["Z-stale", "Y-valid"])

    def test_search_combines_document_and_passage_tags_and_returns_locators(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "loa.sqlite3"
            initialize_database(path)
            with SemanticStore(path) as store:
                first = source("first.md", tags=["Research", "Résumé"])
                store.replace_document(first, [
                    passage(0, [3, 4], ["Methods", "research"], "Ranked passage"),
                    passage(1, [1, 0], ["Other"]),
                ], PROFILE)
                store.replace_document(source("second.md", tags=["Research"]), [
                    passage(0, [1, 0], ["Methods"]),
                ], PROFILE)

                hit, = store.search([1, 0], PROFILE, 5, ["résumé", "METHODS"])
                self.assertEqual(hit, {
                    "path": "first.md",
                    "sha256": first["sha256"],
                    "ordinal": 0,
                    "locator": {"line_start": 1, "line_end": 1},
                    "text": "Ranked passage",
                    "document_tags": ["Research", "Résumé"],
                    "passage_tags": ["Methods", "research"],
                    "tags": ["Methods", "Research", "Résumé"],
                    "score": 0.6,
                    "profile": PROFILE,
                })
                ranked = store.search([1, 0], PROFILE, 2, ["research"])
                self.assertEqual([(row["path"], row["ordinal"]) for row in ranked], [
                    ("first.md", 1), ("second.md", 0),
                ])

    def test_failed_replace_preserves_existing_source_and_success_clears_old_passages(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "loa.sqlite3"
            initialize_database(path)
            previous = source("document.md", tags=["old"])
            updated = source("document.md", revision="updated", tags=["new"])
            with SemanticStore(path) as store:
                store.replace_document(previous, [passage(0, [1, 0]), passage(1, [0, 1])], PROFILE)
                with closing(sqlite3.connect(path)) as connection:
                    connection.execute("""
                        CREATE TRIGGER test_failure BEFORE INSERT ON passages
                        WHEN NEW.ordinal = 1 BEGIN SELECT RAISE(ABORT, 'test failure'); END
                    """)
                with self.assertRaisesRegex(sqlite3.IntegrityError, "test failure"):
                    store.replace_document(updated, [passage(0, [0, 1]), passage(1, [1, 0])], PROFILE)
                self.assertTrue(store.document_matches("document.md", previous["sha256"], ["old"], PROFILE))
                self.assertEqual(len(store.search([1, 0], PROFILE, 5, ["old"])), 2)

                for _ in range(2):
                    store.replace_document(updated, [passage(0, [1, 0])], PROFILE)
                self.assertTrue(store.document_matches("document.md", updated["sha256"], ["new"], PROFILE))
                self.assertEqual(store.search([1, 0], PROFILE, 5, ["old"]), [])
                self.assertEqual(len(store.search([1, 0], PROFILE, 5, ["new"])), 1)

    def test_embedding_profiles_are_isolated(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "loa.sqlite3"
            initialize_database(path)
            other_profile = {**PROFILE, "model_id": "another-model"}
            with SemanticStore(path) as store:
                store.replace_document(source("same.md"), [passage(0, [1, 0], text="first")], PROFILE)
                store.replace_document(source("same.md"), [passage(0, [1, 0], text="second")], other_profile)
                self.assertEqual(store.search([1, 0], PROFILE, 5, [])[0]["text"], "first")
                self.assertEqual(store.search([1, 0], other_profile, 5, [])[0]["text"], "second")
                self.assertEqual(store.search([1, 0], {**PROFILE, "chunker": "second"}, 5, []), [])

    def test_source_check_runs_under_write_lock_and_preserves_existing_source(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "loa.sqlite3"
            initialize_database(path)
            initial = source("document.md")
            updated = source("document.md", revision="updated")

            def check_source():
                with closing(sqlite3.connect(path, timeout=0)) as competitor:
                    with self.assertRaisesRegex(sqlite3.OperationalError, "database is locked"):
                        competitor.execute("BEGIN IMMEDIATE")
                raise ValueError("source changed")

            with SemanticStore(path) as store:
                store.replace_document(initial, [passage(0, [1, 0])], PROFILE)
                with self.assertRaisesRegex(ValueError, "source changed"):
                    store.replace_document(
                        updated, [passage(0, [0, 1])], PROFILE, check_source=check_source
                    )
                self.assertTrue(store.document_matches("document.md", initial["sha256"], [], PROFILE))
                store.replace_document(updated, [passage(0, [0, 1])], PROFILE)

    def test_invalid_embeddings_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "loa.sqlite3"
            initialize_database(path)
            with SemanticStore(path) as store:
                for vector in ([1], [0, 0], [float("nan"), 1], [False, 1]):
                    with self.subTest(vector=vector), self.assertRaises(ValueError):
                        store.replace_document(source("document.md"), [passage(0, vector)], PROFILE)
                self.assertEqual(store.search([1, 0], PROFILE, 5, []), [])


class CollectionStoreTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "collections.sqlite3"
        initialize_database(self.path)

    def make_v1_index(self):
        document = source("old.md", tags=["Legacy"])
        with SemanticStore(self.path) as store:
            store.replace_document(document, [passage(0, [1, 0], text="V1 data")], PROFILE)
        with closing(sqlite3.connect(self.path)) as connection:
            connection.executescript("""
                DROP TABLE collection_items;
                DROP TABLE collections;
                PRAGMA user_version = 1;
            """)
        return document

    def test_concurrent_v1_migration_preserves_document_content_and_profile(self):
        document = self.make_v1_index()

        def read_legacy_result(_):
            with SemanticStore(self.path) as store:
                return store.search([1, 0], PROFILE, 5, ["legacy"])

        with ThreadPoolExecutor(max_workers=3) as pool:
            for matches in pool.map(read_legacy_result, range(3)):
                hit, = matches
                self.assertEqual((hit["path"], hit["sha256"], hit["text"]), ("old.md", document["sha256"], "V1 data"))
        initialize_database(self.path)
        with closing(sqlite3.connect(self.path)) as connection:
            self.assertEqual(connection.execute("PRAGMA user_version").fetchone()[0], 2)
        with SemanticStore(self.path) as store:
            self.assertEqual(store.list_collections(), [])
            store.create_collection("notes", "model-alias", PROFILE)
            self.assertEqual(store.search_collection("notes", [1, 0], PROFILE, 5, []), [])
            store.replace_document(source("old.md", revision="updated"), [passage(0, [0, 1], text="New data")], PROFILE)
            self.assertEqual(store.search([0, 1], PROFILE, 5, [])[0]["text"], "New data")

    def test_failed_migration_does_not_publish_a_partial_schema(self):
        self.make_v1_index()
        with closing(sqlite3.connect(self.path)) as connection:
            connection.execute("CREATE TABLE collection_items (unrelated TEXT)")
        with self.assertRaisesRegex(sqlite3.OperationalError, "already exists"):
            initialize_database(self.path)
        with closing(sqlite3.connect(self.path)) as connection:
            self.assertEqual(connection.execute("PRAGMA user_version").fetchone()[0], 1)
            self.assertIsNone(connection.execute("SELECT name FROM sqlite_schema WHERE name = 'collections'").fetchone())
            self.assertEqual(connection.execute("SELECT body FROM passages").fetchone(), ("V1 data",))

    def test_items_are_isolated_by_collection_and_profile(self):
        other_profile = {**PROFILE, "vector_space_id": "changed-space"}
        tokenizer = self.path.parent / "tokenizer.json"
        with SemanticStore(self.path) as store:
            alpha = store.create_collection("alpha", "model-alias", PROFILE, tokenizer=tokenizer)
            store.create_collection("beta", "model-alias", PROFILE)
            self.assertEqual(alpha["tokenizer"], str(tokenizer))
            self.assertEqual([entry["name"] for entry in store.list_collections()], ["alpha", "beta"])
            with self.assertRaisesRegex(ValueError, "already exists"):
                store.create_collection("alpha", "model-alias", other_profile)
            store.upsert_item("alpha", "same", "initial", [1, 0], PROFILE, tags=["old"])
            updated = store.upsert_item("alpha", "same", "updated", [3, 4], PROFILE,
                                        tags=["Research", "research", "Methods"], metadata={"source": {"page": 1}})
            store.upsert_item("beta", "same", "independent", [1, 0], PROFILE, tags=["Research"])
            with self.assertRaisesRegex(ValueError, "profile does not match"):
                store.upsert_item("alpha", "bad", "wrong model", [1, 0], other_profile, tags=[])
            with self.assertRaisesRegex(ValueError, "profile does not match"):
                store.search_collection("alpha", [1, 0], other_profile, 5, [])
            hit, = store.search_collection("alpha", [1, 0], PROFILE, 5, ["research", "methods"])
            self.assertEqual(hit, {**updated, "score": 0.6, "profile": PROFILE})
            self.assertEqual(store.search_collection("alpha", [1, 0], PROFILE, 5, ["old"]), [])
            self.assertEqual(store.list_items("alpha", 1), [updated])
            self.assertEqual(store.search([1, 0], PROFILE, 5, []), [])
            self.assertEqual(store.remove_item("alpha", "same"), updated)
            self.assertEqual(store.list_items("alpha"), [])
            self.assertEqual(store.list_items("beta")[0]["text"], "independent")

    def test_rename_preserves_items_but_recreation_rejects_stale_operations(self):
        with SemanticStore(self.path) as store:
            original = store.create_collection("notes", "model-alias", PROFILE)
            store.upsert_item("notes", "id", "note", [1, 0], PROFILE, tags=[])
            renamed = store.rename_collection("notes", "renamed")
            self.assertEqual(renamed["collection_id"], original["collection_id"])
            self.assertEqual(store.list_items("renamed")[0]["id"], "id")
            with self.assertRaisesRegex(ValueError, "does not exist"):
                store.get_collection("notes")
            self.assertEqual(store.delete_collection("renamed")["item_count"], 1)
            current = store.create_collection("renamed", "model-alias", PROFILE)
            stale = original["collection_id"]
            self.assertNotEqual(current["collection_id"], stale)
            with self.assertRaisesRegex(ValueError, "was replaced"):
                store.upsert_item("renamed", "id", "stale", [1, 0], PROFILE, tags=[], expected_id=stale)
            with self.assertRaisesRegex(ValueError, "was replaced"):
                store.search_collection("renamed", [1, 0], PROFILE, 5, [], expected_id=stale)
            self.assertEqual(store.list_items("renamed"), [])
        with closing(sqlite3.connect(self.path)) as connection:
            self.assertEqual(connection.execute("SELECT COUNT(*) FROM collection_items").fetchone(), (0,))

    def test_rebind_requires_current_snapshot_and_all_vectors(self):
        next_profile = {**PROFILE, "model_id": "other-model", "dimension": 3}
        with SemanticStore(self.path) as store:
            store.create_collection("notes", "model-alias", PROFILE)
            store.upsert_item("notes", "id", "first", [1, 0], PROFILE, tags=["keep"], metadata={"x": 1})
            snapshot = store.snapshot_collection("notes")
            store.upsert_item("notes", "other", "second", [0, 1], PROFILE, tags=[])
            expected = {"expected_id": snapshot["collection_id"], "expected_revision": snapshot["revision"]}
            with self.assertRaisesRegex(ValueError, "changed during re-embedding"):
                store.rebind_collection("notes", "other-alias", next_profile, {"id": [0, 0, 1]}, **expected)
            fresh = store.snapshot_collection("notes")
            expected["expected_revision"] = fresh["revision"]
            with self.assertRaisesRegex(ValueError, "every item"):
                store.rebind_collection("notes", "other-alias", next_profile, {"id": [0, 0, 1]}, **expected)
            vectors = {"id": [0, 0, 1], "other": [1, 0, 0]}
            with closing(sqlite3.connect(self.path)) as connection:
                connection.execute("""
                    CREATE TRIGGER fail_rebind BEFORE UPDATE ON collection_items
                    WHEN NEW.item_id = 'other' BEGIN SELECT RAISE(ABORT, 'test rebind failure'); END
                """)
            with self.assertRaisesRegex(sqlite3.IntegrityError, "test rebind failure"):
                store.rebind_collection("notes", "other-alias", next_profile, vectors, **expected)
            self.assertEqual(store.snapshot_collection("notes"), fresh)
            self.assertEqual(store.search_collection("notes", [1, 0], PROFILE, 5, ["keep"])[0]["score"], 1.0)
            with closing(sqlite3.connect(self.path)) as connection:
                connection.execute("DROP TRIGGER fail_rebind")
            result = store.rebind_collection("notes", "other-alias", next_profile, vectors, **expected)
            self.assertEqual((result["model"], result["profile"], result["revision"]),
                             ("other-alias", next_profile, fresh["revision"] + 1))
            self.assertEqual(store.list_items("notes"), fresh["items"])
            self.assertEqual(store.search_collection("notes", [0, 0, 1], next_profile, 5, ["keep"])[0]["score"], 1.0)
            with self.assertRaisesRegex(ValueError, "profile does not match"):
                store.search_collection("notes", [1, 0], PROFILE, 5, [])


if __name__ == "__main__":
    unittest.main()
