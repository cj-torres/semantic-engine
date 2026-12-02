"""Private first-use setup, authenticated storage, restart and endpoint identity."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import http.client
import json
import os
from pathlib import Path
import socket
import ssl
import stat
import tempfile

import pytest

from semantic_engine.personal_qdrant import default_data_dir, ensure_personal_qdrant, stop_personal_qdrant
from semantic_engine.qdrant_store import QdrantStore, initialize_qdrant

BINARY = os.environ.get("SEMANTIC_ENGINE_TEST_QDRANT")


def test_default_and_existing_directories(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    assert default_data_dir() == tmp_path / "semantic-engine/qdrant"
    path = tmp_path / "existing"
    path.mkdir(mode=0o700)
    existing = path / "user-file"
    existing.write_text("unrelated")
    with pytest.raises(ValueError, match="empty dedicated directory"):
        ensure_personal_qdrant(path, initialize=True)
    assert list(path.iterdir()) == [existing]
    alias = tmp_path / "alias"
    alias.symlink_to(path, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        ensure_personal_qdrant(alias, initialize=True)
    with pytest.raises(ValueError, match="requires an HTTPS endpoint"):
        QdrantStore("http://127.0.0.1:6333", "unit", ca_cert=tmp_path / "unused")


def test_private_home_and_symlink_into_writable_storage(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)
    base = tmp_path / ".local/share"
    base.mkdir(parents=True)
    base.chmod(0o775)
    with pytest.raises(ValueError, match="required.*--qdrant-binary"):
        ensure_personal_qdrant(default_data_dir(), "/missing/qdrant", initialize=True)
    assert default_data_dir().is_dir()

    with tempfile.TemporaryDirectory(dir="/tmp") as shared:
        Path(shared).chmod(0o777)
        alias = tmp_path / "shared"
        alias.symlink_to(shared, target_is_directory=True)
        with pytest.raises(ValueError, match="other users cannot replace"):
            ensure_personal_qdrant(alias / "new-parent/personal", initialize=True)
        assert not (Path(shared) / "new-parent").exists()


@pytest.mark.skipif(not BINARY, reason="set SEMANTIC_ENGINE_TEST_QDRANT to run a disposable Qdrant")
def test_real_personal_store_survives_restart_and_port_conflict(tmp_path, monkeypatch):
    path = tmp_path / "custom-location"
    monkeypatch.setenv("QDRANT__SERVICE__HOST", "0.0.0.0")
    monkeypatch.setenv("QDRANT__SERVICE__API_KEY", "unwanted-inherited-key")
    try:
        with ThreadPoolExecutor(max_workers=3) as pool:
            endpoints = list(pool.map(lambda _: ensure_personal_qdrant(path, BINARY, initialize=True), range(3)))
        assert len(set(endpoints)) == 1
        url, key, ca = endpoints[0]
        port = int(url.rsplit(":", 1)[1])
        assert key.read_text().strip() != "unwanted-inherited-key"
        for file in (key, ca, path / "tls-key.pem", path / "server.yaml"):
            assert stat.S_IMODE(file.stat().st_mode) == 0o600
        assert stat.S_IMODE(path.stat().st_mode) == 0o700
        assert key.read_text().strip() not in (path / "server.yaml").read_text()
        with closing(http.client.HTTPSConnection("127.0.0.1", port, context=ssl.create_default_context(cafile=ca))) as conn:
            conn.request("GET", "/collections")
            assert conn.getresponse().status in (401, 403)
        initialize_qdrant(url, "sapho", key, ca)
        with QdrantStore(url, "sapho", key, ca) as store:
            identity = store.engine_id
        with pytest.raises(ValueError, match="did not confirm the request"):
            with QdrantStore(url, "sapho", key):
                pytest.fail("Private certificate was accepted without its CA")
        pid = json.loads((path / "run.json").read_text())["pid"]
        sockets = {os.readlink(fd) for fd in Path(f"/proc/{pid}/fd").iterdir() if fd.is_symlink()}
        listeners = []
        for table in ("tcp", "tcp6"):
            for record in Path(f"/proc/{pid}/net/{table}").read_text().splitlines()[1:]:
                fields = record.split()
                if fields[3] == "0A" and f"socket:[{fields[9]}]" in sockets:
                    listeners.append(fields[1])
        assert listeners == [f"0100007F:{port:04X}"]
    finally:
        if (path / "run.json").exists():
            stop_personal_qdrant(path)

    try:
        # Another listener may inherit the former port after reboot. The new
        # process uses a free port and keeps the same credential and registry.
        with socket.socket() as occupied:
            occupied.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            occupied.bind(("127.0.0.1", port))
            occupied.listen()
            new_url, new_key, new_ca = ensure_personal_qdrant(path)
            assert new_url != url and new_key == key and new_ca == ca
            with QdrantStore(new_url, "sapho", new_key, new_ca) as store:
                assert store.engine_id == identity
        key.chmod(0o644)
        with pytest.raises(ValueError, match="owner-only file"):
            ensure_personal_qdrant(path)
        key.chmod(0o600)
    finally:
        assert stop_personal_qdrant(path)
    assert not stop_personal_qdrant(path)
