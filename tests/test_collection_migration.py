"""Preserve reviewed notes, their identities, and their embeddings during cutover."""

from contextlib import closing
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import sqlite3
from threading import Event

import pytest

from semantic_engine import semantic_config
from semantic_engine.collection_migration import migrate_collections, verify_collection
from semantic_engine.qdrant_store import initialize_qdrant
from semantic_engine.semantic_store import SemanticStore, collection_export, initialize_database
from test_semantic_qdrant import endpoint


PROFILE = {"model_id": "fixture", "vector_space_id": "migration", "dimension": 3}


@pytest.fixture
def database(tmp_path):
    path = tmp_path / "old ?# index.sqlite3"
    initialize_database(path)
    with SemanticStore(path) as store:
        store.create_collection("drafts", "example-alias", PROFILE)
        store.create_collection("original", "sapho-model", PROFILE, tokenizer=tmp_path / "vocabulary.json")
        store.upsert_item("original", "note/α", "A reviewed note.", [4, -7, 3], PROFILE,
                          tags=["thought"], metadata={"source": ["recording", 23, True]})
        store.rename_collection("original", "sapho")
        store.create_collection("retired", "unused", PROFILE)
        store.delete_collection("retired")
    return path


def test_locked_sqlite_export_keeps_identity_gaps_and_excludes_writers(database):
    before = database.read_bytes()
    with collection_export(database) as (headers, high, snapshot):
        assert high == 3
        assert [header["collection_id"] for header in headers] == [1, 2]
        assert [header["revision"] for header in headers] == [0, 2]
        expected = snapshot(headers[1])
        with closing(sqlite3.connect(database, timeout=0)) as writer:
            assert writer.execute("SELECT count(*) FROM collections").fetchone() == (2,)
            with pytest.raises(sqlite3.OperationalError, match="locked"):
                writer.execute("BEGIN IMMEDIATE")
    assert database.read_bytes() == before
    # Even Python's True and 1 compare equal. The JSON payload must retain its types.
    different = deepcopy(expected)
    different["items"][0]["metadata"]["source"][-1] = 1
    with pytest.raises(ValueError, match="contents differ"):
        verify_collection(expected, different)
    different = deepcopy(expected)
    different["items"][0]["vector"][1] *= -1
    with pytest.raises(ValueError, match="vector differs"):
        verify_collection(expected, different)


def test_document_only_old_schema_is_not_upgraded_by_export(database):
    with closing(sqlite3.connect(database)) as db:
        db.executescript("DROP TABLE collection_items; DROP TABLE collections; PRAGMA user_version=1;")
    old = database.read_bytes()
    with collection_export(database) as (headers, high, _):
        assert headers == [] and high == 0
    assert database.read_bytes() == old


def test_migration_rejects_damaged_vector_before_cutover(database):
    with closing(sqlite3.connect(database)) as connection:
        connection.execute("UPDATE collection_items SET vector = X'01'")
        connection.commit()
    class Target:
        def import_collections(self, snapshots, *, previous_max_id):
            list(snapshots)
    with pytest.raises(ValueError, match="vector has the wrong length"):
        with migrate_collections(database, Target()):
            pytest.fail("Migration activated a corrupt vector")


def test_migration_verifies_destination_readback_before_cutover(database):
    class Target:
        def import_collections(self, snapshots, *, previous_max_id):
            self.catalog = {entry["name"]: entry for entry in snapshots}
            self.catalog["sapho"]["items"][0]["text"] = "Different destination note"
        def export_collection(self, name):
            return self.catalog[name]
    with pytest.raises(ValueError, match="contents differ"):
        with migrate_collections(database, Target()):
            pytest.fail("Migration activated an unverified transfer")


def test_replaced_source_database_aborts_cutover(database, tmp_path):
    replacement = tmp_path / "restored.sqlite3"
    initialize_database(replacement)
    class Target:
        def import_collections(self, snapshots, *, previous_max_id):
            self.snapshots = {entry["name"]: entry for entry in snapshots}
            replacement.replace(database)
        def export_collection(self, name):
            return self.snapshots[name]
        def list_collections(self):
            return [{k: v for k, v in entry.items() if k != "items"} for entry in self.snapshots.values()]
    with pytest.raises(ValueError, match="replaced during migration"):
        with migrate_collections(database, Target()):
            pytest.fail("Registration switched after the source was replaced")
    with SemanticStore(database) as source:
        assert source.list_collections() == []


def test_empty_qdrant_migration_reserves_deleted_identities(database, endpoint):
    from semantic_engine.qdrant_collections import QdrantCollectionStore

    with SemanticStore(database) as source:
        for name in ("drafts", "sapho"):
            source.delete_collection(name)
    initialize_qdrant(endpoint, "emptyhistory")
    with QdrantCollectionStore(endpoint, "emptyhistory") as target:
        with migrate_collections(database, target) as receipt:
            assert receipt == {"collections": 0, "items": 0}
        assert target.create_collection("sapho", "new-model", PROFILE)["collection_id"] > 3


def test_qdrant_migration_refuses_reuse_of_a_retired_destination_identity(database, endpoint):
    from semantic_engine.qdrant_collections import QdrantCollectionStore

    initialize_qdrant(endpoint, "retiredtarget")
    with QdrantCollectionStore(endpoint, "retiredtarget") as target:
        retired = target.create_collection("unrelated", "other-model", PROFILE)
        assert retired["collection_id"] == 1
        target.delete_collection("unrelated")
        with pytest.raises(ValueError):
            with migrate_collections(database, target):
                pytest.fail("Disused identities in the destination must stay retired")
        assert target.list_collections() == []


def test_qdrant_migration_retries_config_failure_and_refuses_divergence(database, endpoint):
    from semantic_engine.qdrant_collections import QdrantCollectionStore

    original = database.read_bytes()
    initialize_qdrant(endpoint, "namedmigration")
    with QdrantCollectionStore(endpoint, "namedmigration") as target:
        with pytest.raises(OSError, match="config failure"):
            with migrate_collections(database, target) as receipt:
                assert receipt == {"collections": 2, "items": 1}
                raise OSError("simulated config failure")
        with migrate_collections(database, target) as receipt:
            assert receipt == {"collections": 2, "items": 1}
        hit, = target.search_collection("sapho", [4, -7, 3], PROFILE, 5, ["thought"])
        assert hit["id"] == "note/α" and hit["score"] == pytest.approx(1)
        assert hit["metadata"] == {"source": ["recording", 23, True]}
        assert target.get_collection("sapho")["collection_id"] == 2
        assert target.get_collection("sapho")["revision"] == 2
        target.upsert_item("sapho", "note/α", "Edited on Qdrant.", [0, 1, 0], PROFILE, tags=[])
        with pytest.raises(ValueError):
            with migrate_collections(database, target):
                pytest.fail("A conflicting destination should not be activated")
        assert target.list_items("sapho")[0]["text"] == "Edited on Qdrant."
        assert target.create_collection("next", "example-alias", PROFILE)["collection_id"] > 3
    assert database.read_bytes() == original


def test_waiting_collection_command_observes_completed_cutover(database, endpoint, tmp_path, monkeypatch):
    from semantic_engine.semantic_ingest import parser, run

    config = tmp_path / "semantic.ini"
    semantic_config.register_database(config, database)
    writing_registration, writer_waiting, finish_cutover = Event(), Event(), Event()
    write_config = semantic_config._write_config
    flock = semantic_config.fcntl.flock

    def hold_verified_registration(*args):
        writing_registration.set()
        assert finish_cutover.wait(10)
        write_config(*args)

    def observe_reader(fd, mode):
        if mode == semantic_config.fcntl.LOCK_SH:
            writer_waiting.set()
        return flock(fd, mode)

    monkeypatch.setattr(semantic_config, "_write_config", hold_verified_registration)
    monkeypatch.setattr(semantic_config.fcntl, "flock", observe_reader)
    args = parser("semantic-engine").parse_args(["--config", str(config), "delete-item", "sapho", "note/α"])
    with ThreadPoolExecutor(max_workers=2) as pool:
        migration = pool.submit(semantic_config.migrate_registered_collections, config, endpoint, "waiting")
        try:
            assert writing_registration.wait(10)
            writer = pool.submit(run, args)
            assert writer_waiting.wait(10)
            assert not writer.done()
        finally:
            finish_cutover.set()
        assert migration.result()["collection_backend"] == "qdrant"
        assert writer.result()["id"] == "note/α"
    with SemanticStore(database) as source:
        assert source.list_items("sapho")[0]["id"] == "note/α"
    args = parser("semantic-engine").parse_args(["--config", str(config), "list-items", "sapho"])
    assert run(args) == []
