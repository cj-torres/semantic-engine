"""Run source I/O, extraction and InferenceD calls under the desktop user's identity."""

import configparser
from contextlib import ExitStack
import hashlib
import os
from pathlib import Path
import stat

from .directory_client import receive, send
from .semantic_config import ProtectedSources, config_path, default_config
from .semantic_embedding import DEFAULT_MODEL, EmbeddingClient
from .semantic_index import TARGET_TOKENS, embedding_profile, ingest
from .semantic_scope import FolderScope


def _readable_directory(path):
    return os.access(path, os.R_OK | os.X_OK, effective_ids=True)


class DirectoryScope(FolderScope):
    def __init__(self, folder, identity=None):
        super().__init__(folder, identity)
        self.check_root()
        label = f"{self.root}\0{self.identity.st_dev}:{self.identity.st_ino}"
        self.namespace = "dir_" + hashlib.sha256(os.fsencode(label)).hexdigest()[:36]

    def check_root(self):
        if (self.selected.resolve(strict=True) != self.root
                or not os.path.samestat(self.identity, self.root.stat())
                or not _readable_directory(self.root)):
            raise ValueError("The selected directory changed or is inaccessible.")

    def authorize(self, path, fd=None):
        self.check_root()
        super().authorize(path, fd)
        for parent in path.parents:
            if not _readable_directory(parent):
                raise ValueError("The document is inside an inaccessible folder.")
            if parent == self.root:
                break
        if not os.access(path, os.R_OK, effective_ids=True):
            raise ValueError("The document is inaccessible.")


class PersonalExclusions:
    def __init__(self):
        config = default_config()
        settings = configparser.ConfigParser(interpolation=None)
        try:
            fd = os.open(config, os.O_RDONLY | os.O_NONBLOCK)
        except (FileNotFoundError, PermissionError):
            pass
        else:
            with os.fdopen(fd, encoding="utf-8") as source:
                info = os.fstat(fd)
                if not stat.S_ISREG(info.st_mode) or info.st_size > 65536:
                    raise ValueError("Invalid personal Semantic Engine configuration.")
                try:
                    settings.read_string(source.read(65537))
                except (configparser.Error, UnicodeError):
                    raise ValueError("Invalid personal Semantic Engine configuration.") from None
        section = settings["semantic"] if settings.has_section("semantic") else {}
        reserved = ProtectedSources(section, config).paths
        self.reserved = {path.resolve() for path in reserved} | reserved
        self.data = Path.home() / ".local/share/semantic-engine/qdrant"
        if section.get("qdrant_managed_data"):
            self.data = config_path(section["qdrant_managed_data"], config)
        for name in ("api.key", "tls-key.pem"):
            self.reserved.add(self.data / name)

    def authorize(self, path, fd=None):
        if (path.is_relative_to(self.data) or path in self.reserved
                or any((parent / "personal-qdrant.json").is_file() for parent in path.parents)):
            raise ValueError("Private Semantic Engine storage cannot be indexed.")
        source = os.fstat(fd) if fd is not None else path.stat()
        if source.st_nlink > 1:
            # An unrelated single-link file cannot alias a reserved path.
            # An old registration may name an inaccessible administrator key.
            for reserved in self.reserved:
                try:
                    alias = os.path.samestat(source, reserved.stat())
                except (FileNotFoundError, NotADirectoryError):
                    continue
                except PermissionError:
                    alias = True
                if alias:
                    raise ValueError("A private Semantic Engine hard link cannot be indexed.")


class StagedDocument:
    """Use the engine's existing ingest pipeline and return one prepared revision."""

    def __init__(self, previous):
        self.previous = previous
        self.write = None

    def indexed_revision(self, path, profile):
        return self.previous

    def replace_document(self, document, passages, profile, *, check_source):
        check_source()
        self.write = {"document": document, "passages": passages}


def work(channel, request, config):
    scope = DirectoryScope(Path(request["folder"]), request.get("folder_identity"))
    scopes = {scope.namespace: scope}
    if request["operation"] in {"search", "status"}:
        for path in scope.root.parents:
            try:
                ancestor = DirectoryScope(path)
            except (OSError, ValueError):
                break
            scopes[ancestor.namespace] = ancestor
    source = None
    excluded = PersonalExclusions()
    if request["operation"] == "ingest":
        source = scope.source(Path(request["path"]))
        excluded.authorize(source)

    def authorize(path, fd=None):
        if path != source:
            raise ValueError("The selected file changed since discovery.")
        scope.authorize(path, fd)
        excluded.authorize(path, fd)

    def current(namespace, path, digest):
        try:
            path = Path(path)
            table = scopes[namespace]
            table.authorize(path)
            excluded.authorize(path)
            return scope.current(str(path), digest)
        except (OSError, RuntimeError, ValueError, KeyError):
            return False

    tables = {name: f"{table.identity.st_dev}:{table.identity.st_ino}" for name, table in scopes.items()}
    send(channel, {"result": {"root": str(scope.root), "tables": tables,
                              "source": str(source) if source else None}})
    with ExitStack() as stack:
        embedder = None
        profile = None
        while True:
            message = receive(channel)
            method = message["method"]
            if method == "stop":
                return
            if method == "current":
                result = current(message["namespace"], message["path"], message["digest"])
            elif method == "check-root":
                scopes[message["namespace"]].check_root()
                scope.check_root()
                result = True
            elif method == "profile":
                sock = config.get("inference_socket") or "/run/user/{uid}/inferenced-0.4/inference.sock"
                embedder = stack.enter_context(EmbeddingClient(
                    model=config.get("model", DEFAULT_MODEL), tokenizer_path=config.get("tokenizer"),
                    socket=sock.replace("{uid}", str(os.getuid())),
                ))
                profile = embedding_profile(embedder, min(TARGET_TOKENS, embedder.max_tokens))
                result = profile
            elif method == "query":
                result, = embedder.embed([request["query"]], purpose="query")
            elif method == "stage":
                stage = StagedDocument(message["previous"])
                receipt = ingest(stage, source, embedder, tags=[], passage_tags=[], ocr_language="eng",
                                 authorize_file=authorize, if_changed=True)
                result = {"receipt": receipt, "write": stage.write}
            else:
                raise ValueError("Unrecognized internal directory operation.")
            send(channel, {"result": result})
