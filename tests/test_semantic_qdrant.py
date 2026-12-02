"""Opt-in tests run a fresh local Qdrant process with disposable storage."""

from contextlib import closing
import http.client
import os
import socket
import subprocess
import time
from unittest.mock import Mock

import pytest

import semantic_engine.qdrant_store as qstore


PROFILE = {"model_id": "fixture", "vector_space_id": "unit", "dimension": 2}


@pytest.fixture(scope="module")
def endpoint(tmp_path_factory):
    binary = os.environ.get("SEMANTIC_ENGINE_TEST_QDRANT")
    if not binary:
        pytest.skip("set SEMANTIC_ENGINE_TEST_QDRANT to the Qdrant server executable for integration tests")
    root = tmp_path_factory.mktemp("qdrant")
    with closing(socket.socket()) as sock, closing(socket.socket()) as grpc:
        sock.bind(("127.0.0.1", 0))
        grpc.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        grpc_port = grpc.getsockname()[1]
    env = {**os.environ, "QDRANT__SERVICE__HOST": "127.0.0.1", "QDRANT__SERVICE__HTTP_PORT": str(port),
           "QDRANT__SERVICE__GRPC_PORT": str(grpc_port), "QDRANT__TELEMETRY_DISABLED": "true",
           "QDRANT__STORAGE__STORAGE_PATH": str(root / "storage"),
           "QDRANT__STORAGE__SNAPSHOTS_PATH": str(root / "snapshots"),
           "QDRANT__SERVICE__MAX_WORKERS": "2", "QDRANT__STORAGE__PERFORMANCE__MAX_SEARCH_THREADS": "2"}
    url = f"http://127.0.0.1:{port}"
    process = subprocess.Popen([binary, "--disable-telemetry"], cwd=root, env=env,
                               stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    try:
        deadline = time.monotonic() + 15
        while True:
            with closing(http.client.HTTPConnection("127.0.0.1", port, timeout=1)) as probe:
                try:
                    probe.request("GET", "/readyz")
                    if probe.getresponse().status == 200:
                        break
                except OSError:
                    pass
            if time.monotonic() >= deadline or process.poll() is not None:
                pytest.fail("Disposable Qdrant failed to start.")
            time.sleep(.1)
        yield url
    finally:
        process.terminate()
        process.wait(timeout=15)


def write(store, path, digest, passages, *, tags=None, check=None):
    entries = [{"text": text, "vector": vector, "tags": labels, "ordinal": i + 1, "locator": {"page": i + 1}}
               for i, (text, vector, labels) in enumerate(passages)]
    store.replace_document({"path": str(path), "tags": tags or [], "sha256": digest},
                           entries, PROFILE, check_source=check)


def test_loopback_only():
    for url in ("https://outside.example", "http://user:password@localhost", "http://localhost/path",
                "http://localhost:70000", "http://localhost:0", "http://localhost:invalid"):
        with pytest.raises(ValueError, match="Qdrant"):
            qstore.QdrantStore(url, "local")


def test_key_file_and_server_errors_are_sanitized(tmp_path, monkeypatch):
    key_file = tmp_path / "private-config"
    key_file.write_text("secret-value\n")
    with closing(qstore.QdrantStore("http://localhost:6333", "local", key_file)) as store:
        assert store.headers["api-key"] == "secret-value"
        monkeypatch.setattr(store.connection, "request", lambda *args: None)
        class Response:
            status = 403
            def read(self, size):
                return b"server returned secret-value"
        monkeypatch.setattr(store.connection, "getresponse", Response)
        with pytest.raises(ValueError, match="Qdrant returned HTTP 403") as failure:
            store._request("GET", "/")
        assert "secret" not in str(failure.value) and str(key_file) not in str(failure.value)
    key_file.write_text("secret\nsecond line")
    with pytest.raises(ValueError, match="Qdrant API-key file contains an invalid key"):
        qstore.QdrantStore("http://localhost:6333", "local", key_file)


def test_old_server_cannot_open_previously_registered_namespace(monkeypatch):
    monkeypatch.setattr(qstore.QdrantStore, "_request", lambda *args: {"version": "1.15.4"})
    with pytest.raises(ValueError, match="Qdrant 1.16"):
        with qstore.QdrantStore("http://localhost:6333", "local"):
            pass


def test_requests_after_model_startup_get_a_new_connection():
    with closing(qstore.QdrantStore("http://localhost:6333", "local")) as store:
        connection = Mock()
        active = False

        def request(*args):
            nonlocal active
            if active:
                raise http.client.RemoteDisconnected("idle socket closed by server")
            active = True

        def close():
            nonlocal active
            active = False

        connection.request.side_effect = request
        connection.close.side_effect = close
        connection.getresponse.return_value = Mock(status=200)
        connection.getresponse.return_value.read.return_value = b'{"result": {}}'
        store.connection = connection
        store._request("GET", "/collections/test")
        store._request("GET", "/collections/test")
        assert not active


def test_durable_folder_search_and_atomic_replacement(endpoint, tmp_path, monkeypatch):
    qstore.initialize_qdrant(endpoint, "documents")
    qstore.initialize_qdrant(endpoint, "documents")
    picked = tmp_path / "a%_"
    one, two, sibling = picked / "one", picked / "sub/two", tmp_path / "a%_different/three"
    with qstore.QdrantStore(endpoint, "documents") as store:
        assert store.search([1., 0.], PROFILE, 5, []) == []
        write(store, one, "one", [("north", [1., 0.], ["One"]), ("east", [0., 1.], [])], tags=["Library"])
        write(store, two, "two", [("northeast", [.6, .8], ["one"])], tags=["Library"])
        write(store, sibling, "three", [("outside", [1., 0.], ["one"])], tags=["Library"])
    # PAGE=1 forces multiple Qdrant pages, incl. filtering disallowed top hits.
    monkeypatch.setattr(qstore, "_PAGE", 1)
    with qstore.QdrantStore(endpoint, "documents") as store:
        assert store.indexed_revision(one, PROFILE) == ("one", True)
        assert store.document_matches(one, "one", ["Library"], PROFILE)
        hits = store.search([1., 0.], PROFILE, 3, ["ONE", "library"], folder=picked)
        assert [r["text"] for r in hits] == ["north", "northeast"]
        assert hits[1]["path"] == str(two) and hits[1]["locator"] == {"page": 1}
        assert hits[1]["score"] == pytest.approx(.6, abs=.00001)
        hits = store.search([1., 0.], PROFILE, 1, [], folder=picked, document_allowed=lambda path, digest: digest == "two")
        assert [r["text"] for r in hits] == ["northeast"]
        write(store, one, "new", [("replacement", [.1, 1.], [])])
        assert store.indexed_revision(one, PROFILE) == ("new", False)
        hits = store.search([1., 0.], PROFILE, 10, [], folder=picked)
        assert [r["text"] for r in hits] == ["northeast", "replacement"]
        assert store.search([1., 0.], {**PROFILE, "vector_space_id": "other"}, 10, []) == []


def test_competing_update_is_preserved(endpoint, tmp_path):
    qstore.initialize_qdrant(endpoint, "race")
    source = tmp_path / "source"
    with qstore.QdrantStore(endpoint, "race") as first, qstore.QdrantStore(endpoint, "race") as second:
        def concurrent_edit():
            write(second, source, "same", [("human revision", [0, 1], ["manual"])])
        for _ in range(2):
            with pytest.raises(ValueError, match="changed during indexing"):
                write(first, source, "machine", [("automatic refresh", [1, 0], [])], check=concurrent_edit)
            assert first.indexed_revision(source, PROFILE) == ("same", True)
            assert first.search([1, 0], PROFILE, 5, [])[0]["text"] == "human revision"


def test_conflicting_lookup_and_point_limit_preserve_visibility(endpoint, tmp_path, monkeypatch):
    qstore.initialize_qdrant(endpoint, "revision")
    source = tmp_path / "source"
    with qstore.QdrantStore(endpoint, "revision") as reader, qstore.QdrantStore(endpoint, "revision") as writer:
        write(writer, source, "one", [("first", [0, 1], [])])
        def change_after_check(path, digest):
            write(writer, source, "two", [("updated", [1, 0], [])])
            return True
        assert reader.search([0, 1], PROFILE, 1, [], document_allowed=change_after_check) == []
        monkeypatch.setattr(qstore, "_MAX_POINT", 1024)
        with pytest.raises(ValueError, match="encoded point limit"):
            write(writer, source, "large", [("long" * 1024, [1, 0], [])])
        assert reader.search([1, 0], PROFILE, 1, [])[0]["text"] == "updated"


@pytest.mark.parametrize("max_excluded", [1, 512])
def test_tagged_passage_ranking_across_tied_documents(endpoint, tmp_path, monkeypatch, max_excluded):
    qstore.initialize_qdrant(endpoint, "ranking")
    monkeypatch.setattr(qstore, "_PAGE", 1)
    monkeypatch.setattr(qstore, "_MAX_EXCLUDED", max_excluded)
    monkeypatch.setattr(qstore, "_SCAN_BATCH", 2)
    with qstore.QdrantStore(endpoint, "ranking") as store:
        write(store, tmp_path / "b", "b", [
            ("untagged best", [1, 0], []), ("opposite", [-1, 0], ["keep"]),
            ("second zero", [0, 1], ["keep"]), ("third zero", [0, -1], ["keep"]),
        ])
        write(store, tmp_path / "d", "d", [("tied d", [.8, .6], ["keep"])])
        write(store, tmp_path / "c", "c", [("tied c", [.8, .6], ["keep"])])
        write(store, tmp_path / "a", "a", [("first zero", [0, 1], ["keep"])])
        expected = ["tied c", "tied d", "first zero", "second zero", "third zero", "opposite"]
        for limit in (1, 3, 6):
            hits = store.search([1, 0], PROFILE, limit, ["keep"], folder=tmp_path)
            assert [hit["text"] for hit in hits] == expected[:limit]


def test_unowned_namespace_is_refused(endpoint):
    with closing(qstore.QdrantStore(endpoint, "other")) as client:
        client._request("PUT", "/collections/" + client.registry, {"vectors": {}})
    with pytest.raises(ValueError, match="different schema or owner"):
        qstore.initialize_qdrant(endpoint, "other")
