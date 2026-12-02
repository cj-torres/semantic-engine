import configparser
import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from semantic_engine.semantic_extract import ExtractedSection
from semantic_engine.semantic_ingest import main, make_passages


class TestEmbedder:
    max_tokens = 100
    profile = {"model_id": "test-model", "vector_space_id": "test-space", "dimension": 2}

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def count_tokens(self, text):
        return len(text.split())

    def embed(self, texts, purpose):
        return [[1, 0] if "calibration" in text else [0, 1] for text in texts]


class SemanticIngestTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.config = self.root / "semantic.ini"
        self.database = self.root / "private" / "vectors.db"

    def call(self, *arguments):
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            exit_code = main(["--config", str(self.config), *map(str, arguments)])
        output = json.loads(stdout.getvalue()) if stdout.getvalue() else None
        return exit_code, output, stderr.getvalue()

    def register(self):
        status, result, error = self.call("register-db", self.database)
        self.assertEqual(status, 0, error)
        self.assertEqual(result["database"], str(self.database))

    def test_missing_registration_precedes_source_and_model_access(self):
        with patch("semantic_engine.semantic_ingest.get_embedder") as get_embedder:
            code, result, error = self.call("ingest", self.root / "missing.txt")
        self.assertEqual(code, 1)
        self.assertIsNone(result)
        self.assertIn("No semantic database is registered", error)
        self.assertFalse(self.config.exists())
        get_embedder.assert_not_called()

    def test_registered_database_removal_does_not_create_a_replacement(self):
        self.register()
        self.database.unlink()
        code, _, error = self.call("status")
        self.assertEqual(code, 1)
        self.assertIn("database is missing", error)
        self.assertFalse(self.database.exists())

    def test_default_database_is_available_on_explicit_registration(self):
        with patch.dict(os.environ, {"XDG_DATA_HOME": str(self.root / "xdg")}):
            code, result, error = self.call("register-db")
        self.assertEqual(code, 0, error)
        default_path = self.root / "xdg" / "loa-semantic" / "index.sqlite3"
        self.assertEqual(result["database"], str(default_path))
        self.assertTrue(default_path.is_file())

    def test_reregistration_reuses_database_and_preserves_omitted_settings(self):
        socket = self.root / "inference.sock"
        tokenizer = self.root / "tokenizer.json"
        code, _, error = self.call(
            "register-db", self.database, "--model", "test-model", "--socket", socket, "--tokenizer", tokenizer,
        )
        self.assertEqual(code, 0, error)

        code, result, error = self.call("register-db", "--ocr-language", "eng+spa")
        self.assertEqual(code, 0, error)
        self.assertEqual(result, {
            "database": str(self.database), "config": str(self.config), "model": "test-model",
            "document_backend": "sqlite", "collection_backend": "sqlite",
        })
        settings = configparser.ConfigParser(interpolation=None)
        settings.read(self.config, encoding="utf-8")
        self.assertEqual(settings["semantic"]["socket"], str(socket))
        self.assertEqual(settings["semantic"]["tokenizer"], str(tokenizer))
        self.assertEqual(settings["semantic"]["ocr_language"], "eng+spa")

    def test_qdrant_only_documents_and_explicit_switch_back(self):
        url = "http://127.0.0.1:6333"
        key = self.root / "qdrant-key.txt"
        key.write_text("credential", encoding="utf-8")
        with patch("semantic_engine.qdrant_store.initialize_qdrant") as provision:
            code, result, error = self.call("register-qdrant", "--url", url, "--namespace", "research", "--api-key-file", key)
        self.assertEqual(code, 0, error)
        provision.assert_called_once_with(url, "research", key)
        self.assertEqual(result["document_backend"], "qdrant")
        self.assertEqual(result["qdrant_namespace"], "research")
        self.assertIsNone(result["database"])
        self.assertEqual(result["collection_backend"], "qdrant")
        self.assertNotIn("credential", self.config.read_text())

        with patch("semantic_engine.qdrant_store.QdrantStore") as factory, \
                patch("semantic_engine.semantic_ingest.get_embedder", return_value=TestEmbedder()) as embed:
            alias = self.root / "an-alias.txt"
            os.link(key, alias)
            code, _, error = self.call("ingest", alias)
            self.assertEqual(code, 1)
            self.assertIn("credentials cannot be ingested", error)
            embed.assert_not_called()

            with patch("semantic_engine.qdrant_collections.QdrantCollectionStore") as named:
                named.return_value.__enter__.return_value.list_collections.return_value = []
                self.assertEqual(self.call("list-collections")[:2], (0, []))
                named.assert_called_once_with(url, "research", key)
            code, result, error = self.call("register-db", self.database)
            self.assertEqual(code, 0, error)
            self.assertEqual((result["document_backend"], result["collection_backend"]), ("qdrant", "qdrant"))
            settings = configparser.ConfigParser(interpolation=None)
            settings.read(self.config)
            self.assertNotIn("database", settings["semantic"])
            self.assertEqual(settings["semantic"]["sqlite_database"], str(self.database))
            self.assertEqual(self.call("register-db", "--use-for-collections")[1]["collection_backend"], "sqlite")
            self.assertEqual(self.call("list-collections")[:2], (0, []))
            qstore = factory.return_value.__enter__.return_value
            qstore.search.return_value = []
            self.assertEqual(self.call("search", "calibration")[:2], (0, []))
            factory.assert_called_with(url, "research", key)
            qstore.search.assert_called_once()
            self.assertEqual(self.call("create-collection", "saved")[0], 0)

            self.assertEqual(self.call("register-db", "--use-for-documents")[1]["document_backend"], "sqlite")
            self.assertEqual(self.call("search", "calibration")[:2], (0, []))
            self.assertEqual(self.call("show-collection", "saved")[0], 0)
            qstore.search.assert_called_once()

    def test_qdrant_registration_failure_preserves_existing_index_selection(self):
        self.register()
        previous = self.config.read_bytes()
        with patch("semantic_engine.qdrant_store.initialize_qdrant", side_effect=ValueError("unavailable")):
            code, _, error = self.call("register-qdrant", "--url", "http://127.0.0.1:6333", "--namespace", "demo")
        self.assertEqual(code, 1)
        self.assertIn("unavailable", error)
        self.assertEqual(self.config.read_bytes(), previous)
        self.assertEqual(self.call("status")[1]["document_backend"], "sqlite")

    def test_search_filters_current_credentials_from_older_indexed_revisions(self):
        self.register()
        key = self.root / "settings.txt"
        alias = self.root / "previous.txt"
        public = self.root / "public.txt"
        key.write_bytes(b"x" * 4096 + b"\r\n")
        os.link(key, alias)
        public.write_text("public sample", encoding="utf-8")
        with patch("semantic_engine.semantic_ingest.get_embedder", return_value=TestEmbedder()):
            for source in (key, alias, public):
                self.assertEqual(self.call("ingest", source)[0], 0)
            with patch("semantic_engine.qdrant_store.initialize_qdrant"):
                code, _, error = self.call("register-qdrant", "--url", "http://localhost:6333", "--namespace", "test",
                                           "--api-key-file", key)
            self.assertEqual(code, 0, error)
            self.assertEqual(self.call("register-db", "--use-for-documents")[0], 0)
            for scope in ([], ["--folder", self.root]):
                code, hits, error = self.call("search", *scope, "sample")
                self.assertEqual(code, 0, error)
                self.assertEqual([row["path"] for row in hits], [str(public)])
            # Unscoped searches can still return unrelated archived documents.
            alias.unlink()
            public.unlink()
            code, hits, error = self.call("search", "sample")
            self.assertEqual(code, 0, error)
            self.assertEqual([row["path"] for row in hits], [str(public)])

    def test_cli_ingests_and_retrieves_by_document_and_passage_tags(self):
        self.register()
        doc = self.root / "notes.txt"
        doc.write_text("Instrument calibration uses a reference sample.", encoding="utf-8")
        with patch("semantic_engine.semantic_ingest.get_embedder", return_value=TestEmbedder()):
            for _ in range(2):
                code, result, error = self.call("ingest", doc, "--tag", "lab", "--passage-tag", "1=methods")
                self.assertEqual(code, 0, error)
                self.assertEqual(len(result["passages"]), 1)
            code, results, error = self.call("search", "calibration", "--tag", "LAB", "--tag", "methods")
            self.assertEqual(code, 0, error)
            self.assertEqual(len(results), 1)
            self.assertEqual(results[0]["path"], str(doc))
            self.assertEqual(results[0]["text"], doc.read_text())

    def test_chunking_preserves_section_locators_and_enforces_budget(self):
        sections = [ExtractedSection(text="a " * 45, locator="page 1"), ExtractedSection(text="b", locator="page 2")]
        embedder = TestEmbedder()
        passages = make_passages(sections, embedder, 10)
        self.assertEqual([p["locator"] for p in passages], ["page 1"] * 5 + ["page 2"])
        self.assertTrue(all(embedder.count_tokens(p["text"]) <= 10 for p in passages))
        self.assertEqual(sum(embedder.count_tokens(p["text"]) for p in passages), 46)

    def test_folder_scope_filters_before_limit_and_hides_stale_or_redirected_sources(self):
        self.register()
        folder = self.root / "My %_ folder"
        nested = folder / "sub"
        nested.mkdir(parents=True)
        sibling = self.root / "My %_ folder-copy"
        sibling.mkdir()
        other = sibling / "outside.txt"
        other.write_text("calibration outside")
        first = folder / "best.txt"
        first.write_text("calibration winner")
        second = nested / "backup.txt"
        second.write_text("a different passage")
        with patch("semantic_engine.semantic_ingest.get_embedder", return_value=TestEmbedder()):
            for doc in (other, first, second):
                self.assertEqual(self.call("ingest", doc)[0], 0)
            code, hits, error = self.call("search", "--folder", folder, "--limit", "1", "--", "calibration")
            self.assertEqual(code, 0, error)
            self.assertEqual([h["path"] for h in hits], [str(first)])
            first.write_text("a changed text")
            self.assertEqual(self.call("search", "--folder", folder, "calibration")[1][0]["path"], str(second))
            second.unlink()
            second.symlink_to(other)
            self.assertEqual(self.call("search", "--folder", folder, "calibration")[1], [])
            self.assertEqual(self.call("ingest", "--folder", folder, "--if-changed", "--", second)[0], 1)

    def test_incremental_folder_ingestion_skips_matching_bytes_and_preserves_passage_tags(self):
        self.register()
        doc = self.root / "note.md"
        doc.write_text("initial text")
        args = ("ingest", "--folder", self.root, "--if-changed", "--", doc)
        with patch("semantic_engine.semantic_ingest.get_embedder", return_value=TestEmbedder()):
            self.assertEqual(self.call("ingest", doc, "--passage-tag", "1=hand-labeled")[0], 0)
            with patch("semantic_engine.semantic_index.extract_document", side_effect=AssertionError("unexpected extraction")):
                self.assertTrue(self.call(*args)[1]["unchanged"])
                doc.write_text("changed text")
                self.assertEqual(self.call(*args)[1]["reason"], "manual_tags")
            old, = self.call("search", "initial", "--tag", "hand-labeled")[1]
            self.assertEqual(old["text"], "initial text")
            self.assertEqual(self.call("search", "--folder", self.root, "initial")[1], [])
            other = self.root / "plain.md"
            other.write_text("first revision")
            self.assertEqual(self.call(*args[:-1], other)[0], 0)
            other.write_text("second revision")
            self.assertEqual(self.call(*args[:-1], other)[0], 0)
            self.assertEqual(self.call("search", "--folder", self.root, "second")[1][0]["text"], "second revision")

    def test_folder_ingest_binds_directory_identity_and_rejects_substituted_child_symlink(self):
        self.register()
        chosen = self.root / "chosen"
        chosen.mkdir()
        root_link = self.root / "chosen-through-link"
        root_link.symlink_to(chosen, target_is_directory=True)
        info = chosen.stat()
        identity = f"{info.st_dev}:{info.st_ino}"
        args = ("ingest", "--folder", root_link, "--folder-identity", identity, "--if-changed", "--")
        (chosen / "a.md").write_text("selected")
        with patch("semantic_engine.semantic_ingest.get_embedder", return_value=TestEmbedder()):
            self.assertEqual(self.call(*args, root_link / "a.md")[0], 0)
            (chosen / "alias.md").symlink_to(chosen / "a.md")
            self.assertEqual(self.call(*args, root_link / "alias.md")[0], 1)
            chosen.rename(self.root / "moved")
            chosen.mkdir()
            (chosen / "a.md").write_text("substituted")
            code, _, error = self.call(*args, root_link / "a.md")
            self.assertEqual(code, 1)
            self.assertIn("folder changed since discovery", error)

    def test_folder_refresh_cannot_overwrite_tags_added_during_embedding(self):
        self.register()
        doc = self.root / "shared.md"
        doc.write_text("version one")
        with patch("semantic_engine.semantic_ingest.get_embedder", return_value=TestEmbedder()):
            self.assertEqual(self.call("ingest", doc)[0], 0)
        doc.write_text("version two")
        def embed_while_tagging(texts, purpose):
            with patch("semantic_engine.semantic_ingest.get_embedder", return_value=TestEmbedder()):
                self.assertEqual(self.call("ingest", doc, "--passage-tag", "1=curated")[0], 0)
            return TestEmbedder().embed(texts, purpose)

        scanner = TestEmbedder()
        with patch.object(scanner, "embed", side_effect=embed_while_tagging), \
                patch("semantic_engine.semantic_ingest.get_embedder", return_value=scanner):
            code, _, error = self.call("ingest", "--folder", self.root, "--if-changed", "--", doc)
            self.assertEqual(code, 1)
            self.assertIn("changed during refresh", error)
        with patch("semantic_engine.semantic_ingest.get_embedder", return_value=TestEmbedder()):
            hit, = self.call("search", "--folder", self.root, "--tag", "curated", "--", "two")[1]
            self.assertEqual(hit["text"], "version two")

    def test_collection_commands_embed_direct_text_and_preserve_items_on_rebind(self):
        self.register()

        def open_embedder(_settings, _config, *, model, tokenizer_path=None):
            embedder = TestEmbedder()
            embedder.profile = {**embedder.profile, "model_id": model, "vector_space_id": f"{model}-space"}
            return embedder

        def checked(*arguments):
            code, result, error = self.call(*arguments)
            self.assertEqual(code, 0, error)
            return result

        with patch("semantic_engine.semantic_ingest.get_embedder", side_effect=open_embedder):
            collection = checked("create-collection", "lab", "--model", "model-a")
            checked("create-collection", "other", "--model", "model-a")
            checked(
                "add-item", "lab", "calibration", "Instrument calibration reference",
                "--tag", "Lab", "--metadata", '{"owner": "measurements"}',
            )
            with patch("sys.stdin", io.StringIO("A separate collection entry\n")):
                checked("add-item", "other", "calibration", "--stdin")
            self.assertEqual(checked("search", "calibration", "--collection", "other", "--tag", "lab"), [])
            matches = checked("search", "calibration", "--collection", "lab", "--tag", "lab")
            self.assertEqual([item["id"] for item in matches], ["calibration"])
            self.assertEqual(matches[0]["metadata"], {"owner": "measurements"})
            self.assertEqual(matches[0]["profile"]["model_id"], "model-a")

            rebound = checked("rebind-collection", "lab", "--model", "model-b")
            self.assertEqual(rebound["collection_id"], collection["collection_id"])
            matches = checked("search", "calibration", "--collection", "lab")
            self.assertEqual(matches[0]["profile"]["model_id"], "model-b")
            self.assertEqual(matches[0]["text"], "Instrument calibration reference")

        with patch("semantic_engine.semantic_ingest.get_embedder") as get_embedder:
            checked("rename-collection", "lab", "methods")
            self.assertEqual(checked("show-collection", "methods")["item_count"], 1)
            self.assertEqual(checked("list-items", "methods")[0]["id"], "calibration")
            checked("delete-item", "methods", "calibration")
            checked("delete-collection", "methods")
            self.assertEqual([row["name"] for row in checked("list-collections")], ["other"])
            get_embedder.assert_not_called()

    def test_collection_rejects_alias_drift_before_embedding(self):
        self.register()
        with patch("semantic_engine.semantic_ingest.get_embedder", return_value=TestEmbedder()):
            code, _, error = self.call("create-collection", "notes", "--model", "test-model")
            self.assertEqual(code, 0, error)

        changed = TestEmbedder()
        changed.profile = {**changed.profile, "model_id": "different-model"}
        with patch("semantic_engine.semantic_ingest.get_embedder", return_value=changed), patch.object(changed, "embed") as embed:
            code, _, error = self.call("add-item", "notes", "first", "Example")
            self.assertEqual(code, 1)
            self.assertIn("no longer matches its embedding profile", error)
            embed.assert_not_called()
