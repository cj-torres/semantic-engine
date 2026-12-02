"""Qdrant named-note contracts against disposable storage and native vector search."""

import pytest

from semantic_engine.qdrant_collections import QdrantCollectionStore
from semantic_engine.qdrant_store import initialize_qdrant
from test_semantic_qdrant import endpoint


PROFILE = {"model_id": "fixture", "vector_space_id": "space", "dimension": 2}
NEXT = {**PROFILE, "vector_space_id": "next", "dimension": 3}


def test_named_crud_search_and_rebind(endpoint):
    namespace = "named"
    initialize_qdrant(endpoint, namespace)
    with QdrantCollectionStore(endpoint, namespace) as store:
        c = store.create_collection("notes.sapho/選", "model", PROFILE)
        identity, name = c["collection_id"], c["name"]
        store.create_collection("other", "model", PROFILE)
        assert [c["name"] for c in store.list_collections()] == [name, "other"]
        for item_id, vec in (("β.1/2", [1, 0]), ("b", [1, 0]), ("a", [-1, 0])):
            store.upsert_item(name, item_id, item_id, vec, PROFILE, tags=["Reviewed", "reviewed"],
                              metadata={"nested": [1, None, {"x.y": 2**70}]}, expected_id=identity)
        store.upsert_item("other", "else", "unrelated", [1, 0], PROFILE, tags=["reviewed"])
        assert [i["id"] for i in store.list_items(name, 2)] == ["a", "b"]
        hits = store.search_collection(name, [1, 0], PROFILE, 3, ["reviewed"])
        assert [i["id"] for i in hits] == ["b", "β.1/2", "a"]
        assert [i["score"] for i in hits] == [1, 1, -1]
        assert hits[0]["metadata"]["nested"][2]["x.y"] == 2**70
        assert hits[0]["tags"] == ["Reviewed"] and not store.search_collection(name, [1, 0], PROFILE, 1, ["old"])

        prior = store.snapshot_collection(name)
        replaced = store.upsert_item(name, "b", "updated", [0, 1], PROFILE, tags=["change"])
        assert store.remove_item(name, "b") == replaced
        assert store.get_collection(name)["revision"] == 5
        with pytest.raises(ValueError, match="changed during re-embedding"):
            store.rebind_collection(name, "new-model", NEXT, {}, expected_id=identity, expected_revision=prior["revision"])
        with pytest.raises(ValueError, match="new vector for every item"):
            store.rebind_collection(name, "new-model", NEXT, {}, expected_id=identity, expected_revision=5)
        active = store.rebind_collection(name, "new-model", NEXT, {"a": [0, 0, -1], "β.1/2": [0, 0, 1]},
                                         expected_id=identity, expected_revision=5)
        assert active["revision"] == 6 and active["profile"] == NEXT
        with pytest.raises(ValueError, match="does not match"):
            store.search_collection(name, [0, 1], PROFILE, 1, [])
        assert store.search_collection(name, [0, 0, 1], NEXT, 1, [])[0]["id"] == "β.1/2"
        assert store.rename_collection(name, "new")["collection_id"] == identity
        assert store.delete_collection("new")["item_count"] == 2
        recreated = store.create_collection("new", "model", PROFILE)
        assert recreated["collection_id"] > identity
        with pytest.raises(ValueError, match="replaced"):
            store.upsert_item("new", "a", "stale", [1, 0], PROFILE, tags=[], expected_id=identity)
        assert store.get_collection("other")["item_count"] == 1


def test_interleaved_writers_cannot_lose_committed_notes(endpoint, monkeypatch):
    initialize_qdrant(endpoint, "race")
    with QdrantCollectionStore(endpoint, "race") as store, QdrantCollectionStore(endpoint, "race") as other:
        store.create_collection("c", "model", PROFILE)
        stage = store._manifest

        def interleave(records, staged):
            handle = stage(records, staged)
            other.upsert_item("c", "winner", "second writer", [0, 1], PROFILE, tags=[])
            return handle

        monkeypatch.setattr(store, "_manifest", interleave)
        with pytest.raises(ValueError, match="concurrently"):
            store.upsert_item("c", "first", "first writer", [1, 0], PROFILE, tags=[])
        assert [row["id"] for row in other.list_items("c")] == ["winner"]
        assert other.get_collection("c")["revision"] == 1
        space = other._space(PROFILE)
        assert other._request("POST", f"/collections/{space}/points/count", {"exact": True})["result"]["count"] == 1


def test_failed_bulk_rebind_keeps_original_and_owned_namespace(endpoint, monkeypatch):
    initialize_qdrant(endpoint, "fail")
    with QdrantCollectionStore(endpoint, "fail") as store:
        store.create_collection("c", "model", PROFILE)
        store.upsert_item("c", "first", "original", [1, 0], PROFILE, tags=["original"])
        initial = store.export_collection("c")
        old = store._manifest

        def interrupted(records, staged):
            old(records, staged)
            raise ValueError("stop before catalog publication")

        monkeypatch.setattr(store, "_manifest", interrupted)
        with pytest.raises(ValueError, match="stop before"):
            store.rebind_collection("c", "other", NEXT, {"first": [0, 0, 1]},
                                    expected_id=initial["collection_id"], expected_revision=initial["revision"])
        assert store.export_collection("c") == initial
        other_space = store._space(NEXT)
        assert store._request("POST", f"/collections/{other_space}/points/count", {"exact": True})["result"]["count"] == 0
