"""Exercise the directory broker using real peer groups, live files and disposable Qdrant."""

from contextlib import closing
import os
from pathlib import Path
import socket

import pytest

from semantic_engine import directory_service as service
from semantic_engine import directory_worker as worker
from semantic_engine.directory_client import receive, send
from semantic_engine.directory_identity import enter_peer, limit_worker_network, peer_identity
from semantic_engine.directory_worker import DirectoryScope
from test_semantic_qdrant import endpoint


class FixtureEmbedder:
    profile = {"model_id": "fixture", "vector_space_id": "test-directory-v1", "dimension": 2}
    max_tokens = 100

    def __init__(self, **_):
        pass

    def count_tokens(self, text):
        return len(text.split())

    def embed(self, texts, purpose):
        return [[1, 0] if "walnut" in text else [0, 1] for text in texts]

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass


def test_folder_access_and_identity(tmp_path):
    root = tmp_path / "selected"
    root.mkdir()
    private = root / "inner"
    private.mkdir()
    source = private / "doc.txt"
    source.write_text("hello")
    scope = DirectoryScope(root)
    scope.authorize(source)
    private.chmod(0o100)
    try:
        with pytest.raises(ValueError, match="inaccessible"):
            scope.authorize(source)
    finally:
        private.chmod(0o700)
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    (outside / "doc.txt").write_text("elsewhere")
    private.rename(root / "old")
    private.symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError):
        scope.authorize(source)
    root.rename(tmp_path / "original")
    root.mkdir()
    with pytest.raises(ValueError, match="changed"):
        scope.check_root()


def test_peer_worker_linux_boundary():
    broker, child = socket.socketpair()
    identity = peer_identity(broker)
    assert identity == (os.getuid(), os.getgid(), sorted(os.getgroups()))
    pid = os.fork()
    if not pid:
        try:
            broker.close()
            enter_peer(identity, child)
            limit_worker_network()
            status = Path("/proc/self/status").read_text()
            permitted = [line.split()[1] for line in status.splitlines()
                         if line.startswith(("CapPrm:", "CapEff:", "CapInh:", "CapAmb:"))]
            try:
                socket.socket(socket.AF_INET)
            except PermissionError:
                inet_denied = True
            else:
                inet_denied = False
            with closing(socket.socket(socket.AF_UNIX)):
                send(child, [len(permitted) == 4 and not any(int(value, 16) for value in permitted),
                             inet_denied, "NoNewPrivs:\t1" in status])
        finally:
            os._exit(0)
    child.close()
    try:
        assert receive(broker) == [True, True, True]
    finally:
        broker.close()
        os.waitpid(pid, 0)


def test_socket_rejects_service_account_and_untrusted_fields():
    client, broker = socket.socketpair()
    with client, broker:
        service.serve(broker, {})
        assert "desktop user" in receive(client)["error"]
        send(client, {"operation": "status", "folder": "/", "uid": 0})
        with pytest.raises(ValueError, match="Unexpected"):
            service._request(broker)


def test_live_scoped_broker(endpoint, tmp_path, monkeypatch):
    monkeypatch.setattr(worker, "EmbeddingClient", FixtureEmbedder)
    # This fixture's Qdrant has no authentication. The broker still has to
    # locate and read its own private key, after it has forked the peer worker.
    key = tmp_path / "service.key"
    key.write_text("test")
    folder = tmp_path / "shared"
    folder.mkdir()
    nested = folder / "nested"
    nested.mkdir()
    (nested / "public.txt").write_text("walnut tray")
    hidden = nested / "restricted.txt"
    hidden.write_text("walnut furniture")
    extra = nested / "another.txt"
    extra.write_text("maple timber")

    def call(operation, selected=folder, filter_candidate=None, **kwargs):
        client, broker = socket.socketpair()
        pid = os.fork()
        if not pid:
            try:
                client.close()
                # Production refuses the service's own UID. Here both accounts
                # are the test runner, inside a dedicated broker process.
                service._serve(broker, {"qdrant_url": endpoint, "qdrant_api_key_file": str(key)},
                               peer_identity(broker), service._request(broker))
            finally:
                os._exit(0)
        broker.close()
        try:
            request = {"operation": operation, "folder": str(selected), **kwargs}
            if filter_candidate:
                request["filter_candidates"] = True
            send(client, request)
            reply = receive(client)
            while "candidate" in reply:
                send(client, {"allow": filter_candidate(*reply["candidate"])})
                reply = receive(client)
            return reply["result"]
        finally:
            client.close()
            os.waitpid(pid, 0)

    def search(selected):
        return call("search", selected, query="walnut", limit=8)

    assert not call("status")["indexed"]
    assert search(folder) == []
    for source in [nested / "public.txt", hidden, extra]:
        assert call("ingest", path=str(source))["passages"]
    assert call("ingest", path=str(extra))["unchanged"]
    assert call("status", nested)["indexed"]
    filtered = call("search", nested, query="walnut", limit=1,
                    filter_candidate=lambda name, digest: Path(name) == extra)
    assert [row["text"] for row in filtered] == ["maple timber"]
    assert filtered[0]["directory_scope"]["ancestor_levels"] == 1
    hidden.chmod(0o000)
    try:
        assert [row["text"] for row in search(nested)] == ["walnut tray", "maple timber"]
    finally:
        hidden.chmod(0o600)
    assert "walnut furniture" in [row["text"] for row in search(nested)]
    extra.write_text("changed since indexing")
    assert "maple timber" not in [row["text"] for row in search(folder)]
    nested.chmod(0o100)
    try:
        assert not search(folder)
    finally:
        nested.chmod(0o700)
    assert call("ingest", nested, path=str(hidden))["passages"]
    assert [row["text"] for row in search(nested)].count("walnut furniture") == 1
    folder.rename(tmp_path / "old")
    folder.mkdir()
    assert not call("status")["indexed"]
    assert search(folder) == []
