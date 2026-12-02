"""Provision and restart a single-user Qdrant without system service credentials."""

from contextlib import closing, contextmanager
import fcntl
import http.client
import json
import os
from pathlib import Path
import secrets
import select
import shutil
import signal
import socket
import ssl
import stat
import subprocess
import tempfile
import time

from .qdrant_credentials import read_key_file

_FORMAT = "semantic-engine/private-qdrant-v1"
_MANIFEST = "personal-qdrant.json"
_HOST = "127.0.0.1"


def default_data_dir() -> Path:
    base = Path(os.environ.get("XDG_DATA_HOME", ""))
    if not base.is_absolute():
        base = Path.home() / ".local/share"
    return base / "semantic-engine/qdrant"


def _binary(explicit, recorded=None):
    bundled = Path(__file__).resolve().parents[1] / ".runtime/bin/qdrant"
    candidates = [explicit] if explicit else [bundled, recorded, shutil.which("qdrant"), "/opt/loa/qdrant"]
    for candidate in candidates:
        if candidate and Path(candidate).is_file() and os.access(candidate, os.X_OK):
            return str(Path(candidate).absolute())
    raise ValueError("Qdrant 1.16+ is required. Install the bundled runtime or supply --qdrant-binary.")


def _private(path, directory=False):
    info = path.lstat()
    expected = stat.S_ISDIR if directory else stat.S_ISREG
    if not expected(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o077:
        raise ValueError(f"Personal Qdrant requires an owner-only {'directory' if directory else 'file'} at {path}.")


@contextmanager
def _locked_directory(path, create):
    # A different user who can replace an ancestor can also replace the trust
    # certificate. Sticky temporary roots permit a private, user-owned child.
    _trusted_parents(reversed(path.parents))
    physical = path.parent.resolve()
    _trusted_parents((*reversed(physical.parents), physical), create=create)
    if create:
        path.mkdir(mode=0o700, exist_ok=True)
    if path.is_symlink() or not path.is_dir():
        raise ValueError(f"Personal Qdrant data directory is missing or is a symlink: {path}")
    with _directory_fd(path) as fd:
        fcntl.flock(fd, fcntl.LOCK_EX)
        info = os.fstat(fd)
        if info.st_uid != os.geteuid():
            raise ValueError(f"Select a personal Qdrant directory owned by your account: {path}")
        if create and not any(path.iterdir()):
            os.fchmod(fd, 0o700)
        _private(path, directory=True)
        yield


def _trusted_parents(parents, *, create=False):
    system_uid = Path("/").stat().st_uid
    private = False
    for path in parents:
        if not path.exists():
            if not create:
                continue
            path.mkdir(mode=0o700, exist_ok=True)
        info = path.stat()
        writable = info.st_mode & 0o022 and not info.st_mode & stat.S_ISVTX
        if info.st_uid not in (os.geteuid(), system_uid, 0) or (writable and not private):
            raise ValueError(f"Choose a private Qdrant location whose parent directories other users cannot replace: {path}")
        # A user-only home prevents peers reaching group-writable directories
        # beneath it. The physical ancestry is checked afresh across symlinks.
        if info.st_uid == os.geteuid() and not info.st_mode & 0o011:
            private = True


@contextmanager
def _directory_fd(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        yield fd
    finally:
        os.close(fd)


def _write(path, text):
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def _read_json(path):
    _private(path)
    try:
        data = json.loads(path.read_text())
        if not isinstance(data, dict):
            raise ValueError
        return data
    except (UnicodeError, ValueError):
        raise ValueError(f"Invalid personal Qdrant state at {path}.") from None


def _prepare(path, binary, initialize):
    manifest = path / _MANIFEST
    if not manifest.exists():
        if not initialize or any(path.iterdir()):
            raise ValueError("Select an empty dedicated directory or an existing personal Qdrant store.")
        state = {"format": _FORMAT, "binary": _binary(binary), "provisioned": False}
        _write(manifest, json.dumps(state))
    state = _read_json(manifest)
    if state.get("format") != _FORMAT or type(state.get("provisioned")) is not bool:
        raise ValueError("Unrecognized personal Qdrant data directory.")
    key, ca, tls_key = path / "api.key", path / "tls-cert.pem", path / "tls-key.pem"
    if not state["provisioned"]:
        # No server may write storage until provisioning is committed.
        # A later invocation can finish an interrupted first-time setup.
        if (path / "storage").exists():
            raise ValueError("Personal Qdrant setup is incomplete and storage exists. Preserve this directory for recovery.")
        openssl = shutil.which("openssl")
        if not openssl:
            raise ValueError("Install the openssl executable to create the personal Qdrant TLS certificate.")
        with tempfile.TemporaryDirectory(dir=path) as temp:
            draft = Path(temp)
            try:
                subprocess.run([openssl, "req", "-new", "-x509", "-newkey", "rsa:2048", "-nodes",
                                "-sha256", "-days", "3650", "-subj", "/CN=Personal Qdrant",
                                "-addext", "subjectAltName=IP:127.0.0.1", "-keyout", str(draft / "key"),
                                "-out", str(draft / "cert")], check=True,
                               stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            except subprocess.CalledProcessError:
                raise ValueError("OpenSSL could not create the personal Qdrant TLS certificate.") from None
            for source, dest in ((draft / "key", tls_key), (draft / "cert", ca)):
                source.chmod(0o600)
                source.replace(dest)
        _write(key, secrets.token_urlsafe(48) + "\n")
        state["provisioned"] = True
        _write(manifest, json.dumps(state))
    for file in (key, ca, tls_key):
        _private(file)
    return state, key, ca


def _ready(port, context):
    with closing(http.client.HTTPSConnection(_HOST, port, context=context, timeout=.4)) as connection:
        try:
            connection.request("GET", "/readyz")
            return connection.getresponse().status == 200
        except (OSError, http.client.HTTPException):
            return False


def _launch(path, binary, lease, key, port):
    with socket.socket() as available:
        try:
            available.bind((_HOST, port))
        except OSError:
            available.bind((_HOST, 0))
        port = available.getsockname()[1]
    config = {
        "service": {"host": _HOST, "http_port": port, "grpc_port": None,
                    "enable_tls": True, "enable_cors": False, "max_workers": 2},
        "tls": {"cert": str(path / "tls-cert.pem"), "key": str(path / "tls-key.pem")},
        "cluster": {"enabled": False},
        "telemetry_disabled": True,
        "storage": {"storage_path": str(path / "storage"), "snapshots_path": str(path / "snapshots"),
                    "performance": {"max_search_threads": 2}},
    }
    config_file = path / "server.yaml"
    _write(config_file, json.dumps(config))
    env = {"QDRANT__SERVICE__API_KEY": read_key_file(key).decode("ascii").strip(), "RUST_LOG": "warn"}
    log_fd = os.open(path / "server.log", os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW, 0o600)
    with os.fdopen(log_fd, "ab") as log:
        process = subprocess.Popen([binary, "--config-path", str(config_file), "--disable-telemetry"],
                                   cwd=path, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                   start_new_session=True, pass_fds=(lease,), umask=0o077)
    try:
        _write(path / "run.json", json.dumps({"pid": process.pid, "port": port, "lease_fd": lease}))
    except BaseException:
        process.terminate()
        process.wait(timeout=15)
        raise
    return port, process


def ensure_personal_qdrant(data_dir, binary=None, *, initialize=False):
    """Return (HTTPS URL, private API key path, trusted certificate path)."""
    path = Path(data_dir).expanduser().absolute()
    with _locked_directory(path, create=initialize):
        state, key, ca = _prepare(path, binary, initialize)
        context = ssl.create_default_context(cafile=ca)
        run = _read_json(path / "run.json") if (path / "run.json").exists() else {}
        port = run.get("port", 0)
        if type(port) is not int or not 0 <= port <= 65535:
            raise ValueError("Invalid port recorded for personal Qdrant.")
        lease_fd = os.open(path / "server.lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        with os.fdopen(lease_fd, "r+b") as lease:
            process = None
            try:
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                pass  # The child inherits this lock across exec for its entire lifetime.
            else:
                executable = _binary(binary, state["binary"])
                port, process = _launch(path, executable, lease.fileno(), key, port)
                if executable != state["binary"]:
                    state["binary"] = executable
                    _write(path / _MANIFEST, json.dumps(state))
            deadline = time.monotonic() + 15
            while port and not _ready(port, context):
                if (process and process.poll() is not None) or time.monotonic() >= deadline:
                    if process and process.poll() is None:
                        process.terminate()
                        process.wait(timeout=15)
                    raise ValueError(f"Personal Qdrant did not become ready. See {path / 'server.log'}.")
                time.sleep(.08)
            if not port:
                raise ValueError("Personal Qdrant is starting without a registered port. Retry setup.")
            return f"https://{_HOST}:{port}", key, ca


def stop_personal_qdrant(data_dir):
    """Stop the managed process if running, without signaling a recycled PID."""
    path = Path(data_dir).expanduser().absolute()
    with _locked_directory(path, create=False):
        if _read_json(path / _MANIFEST).get("format") != _FORMAT:
            raise ValueError("Unrecognized personal Qdrant data directory.")
        if not (path / "run.json").exists():
            return False
        run = _read_json(path / "run.json")
        try:
            pidfd = os.pidfd_open(run["pid"])
        except ProcessLookupError:
            return False
        try:
            try:
                actual = Path(f"/proc/{run['pid']}/fd/{run['lease_fd']}").stat()
            except (FileNotFoundError, PermissionError):
                return False
            if not os.path.samestat(actual, (path / "server.lock").stat()):
                return False
            try:
                signal.pidfd_send_signal(pidfd, signal.SIGTERM)
            except ProcessLookupError:
                return False
            stopped = select.poll()
            stopped.register(pidfd, select.POLLIN)
            if not stopped.poll(15000):
                raise ValueError("Personal Qdrant is still shutting down.")
            try:
                os.waitpid(run["pid"], os.WNOHANG)
            except ChildProcessError:
                pass  # This invocation usually did not start the process.
            return True
        finally:
            os.close(pidfd)
