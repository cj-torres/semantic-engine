"""Register document and named collection backends and switch verified collections."""

import configparser
from contextlib import contextmanager
import fcntl
from functools import cached_property
import hashlib
import json
import os
import tempfile
from pathlib import Path

from .qdrant_credentials import read_key_file
from .semantic_embedding import DEFAULT_MODEL
from .semantic_store import SemanticStore, initialize_database


def default_config() -> Path:
    base = os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config"
    return Path(base) / "loa-workspace" / "semantic.ini"


def default_database() -> Path:
    base = os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share"
    return Path(base) / "loa-semantic" / "index.sqlite3"


def load_config(path: Path) -> configparser.ConfigParser:
    settings = configparser.ConfigParser(interpolation=None)
    try:
        with path.open(encoding="utf-8") as stream:
            settings.read_file(stream)
    except FileNotFoundError:
        pass
    if not settings.has_section("semantic"):
        settings.add_section("semantic")
    return settings


def config_path(value: str, config: Path) -> Path:
    path = Path(value).expanduser()
    return (config.parent / path).resolve()


def registered_database(settings, config: Path) -> Path | None:
    value = settings.get("sqlite_database") or settings.get("database", "")
    return config_path(value.strip(), config) if value.strip() else None


class ProtectedSources:
    """Exclude the registration, database and credentials from document access."""

    def __init__(self, settings, config: Path):
        key = settings.get("qdrant_api_key_file", "").strip()
        self.key_file = config_path(key, config) if key else None
        managed = settings.get("qdrant_managed_data", "").strip()
        self.private_dir = config_path(managed, config) if managed else None
        self.tls_key = self.private_dir / "tls-key.pem" if self.private_dir else None
        self.paths = {config, registered_database(settings, config), self.key_file} - {None}
        if self.tls_key is not None:
            self.paths.add(self.tls_key)

    def allows(self, name, fd=None) -> bool:
        path = Path(name)
        if path in self.paths or (self.private_dir and path.resolve().is_relative_to(self.private_dir)):
            return False
        try:
            source = os.fstat(fd) if fd is not None else path.stat()
        except (FileNotFoundError, NotADirectoryError):
            # Unscoped searches also support archived documents.
            return True
        except OSError:
            return False
        for reserved in self.paths:
            try:
                if os.path.samestat(source, reserved.stat()):
                    return False
            except (FileNotFoundError, NotADirectoryError):
                continue
            except OSError:
                return False
        return True

    @cached_property
    def key_digest(self):
        if self.key_file is None:
            return None
        try:
            raw = read_key_file(self.key_file)
        except FileNotFoundError:
            return None
        return hashlib.sha256(raw).hexdigest()

    def allows_revision(self, path, digest) -> bool:
        # A removed or replaced hardlink may still have a searchable revision.
        return self.allows(path) and digest != self.key_digest and digest != self.tls_digest

    @cached_property
    def tls_digest(self):
        if self.tls_key is None:
            return None
        with self.tls_key.open("rb") as key:
            return hashlib.file_digest(key, "sha256").hexdigest()


def require_database(settings, config: Path) -> Path:
    path = registered_database(settings, config)
    if path is None:
        raise ValueError(f"No semantic database is registered in {config}. Run register-db PATH first.")
    if not path.is_file():
        raise ValueError(f"Registered semantic database is missing: {path}. Restore it or register a database.")
    return path


def document_backend(settings) -> str:
    name = settings.get("document_backend", "sqlite")
    if name not in ("sqlite", "qdrant"):
        raise ValueError(f"Unknown document backend {name!r} in the semantic registration.")
    return name


def collection_backend(settings) -> str | None:
    # Older mixed registrations served named collections from the SQLite file.
    name = settings.get("collection_backend")
    if name is None:
        if settings.get("sqlite_database", "").strip() or settings.get("database", "").strip():
            return "sqlite"
        return "qdrant" if document_backend(settings) == "qdrant" else None
    if name not in ("sqlite", "qdrant"):
        raise ValueError(f"Unknown collection backend {name!r} in the semantic registration.")
    return name


def open_collection_store(settings, config: Path):
    if collection_backend(settings) == "qdrant":
        from .qdrant_collections import QdrantCollectionStore
        return QdrantCollectionStore(*qdrant_settings(settings, config))
    return SemanticStore(require_database(settings, config))


def _registered_endpoint(settings):
    url = settings.get("qdrant_url", "").strip()
    namespace = settings.get("qdrant_namespace", "").strip()
    if not url or not namespace:
        raise ValueError("Incomplete Qdrant registration. Run register-qdrant --url URL --namespace NAME.")
    return url, namespace


def qdrant_settings(settings, config: Path):
    url, namespace = _registered_endpoint(settings)
    managed = settings.get("qdrant_managed_data")
    if managed:
        from .personal_qdrant import ensure_personal_qdrant
        url, key, ca = ensure_personal_qdrant(config_path(managed, config))
        return url, namespace, key, ca
    key_file = settings.get("qdrant_api_key_file", "").strip()
    return url, namespace, config_path(key_file, config) if key_file else None


def open_document_store(settings, config: Path):
    if document_backend(settings) == "qdrant":
        from .qdrant_store import QdrantStore
        return QdrantStore(*qdrant_settings(settings, config))
    return SemanticStore(require_database(settings, config))


def registration_status(config: Path, database: Path | None, settings) -> dict:
    backend = document_backend(settings)
    status = {
        "database": str(database) if database else None, "config": str(config),
        "model": settings.get("model", DEFAULT_MODEL), "document_backend": backend,
        "collection_backend": collection_backend(settings),
    }
    if "qdrant" in (backend, status["collection_backend"]):
        url, namespace = _registered_endpoint(settings)
        status.update(qdrant_url=url, qdrant_namespace=namespace)
        if settings.get("qdrant_managed_data"):
            status["data_directory"] = str(config_path(settings["qdrant_managed_data"], config))
            # A restart can select a different loopback port. Storage identity is the directory.
            status["qdrant_url"] = qdrant_settings(settings, config)[0]
    return status


def _write_config(config: Path, settings: configparser.ConfigParser) -> None:
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=config.parent, delete=False) as stream:
        temp_path = Path(stream.name)
        try:
            settings.write(stream)
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(temp_path, config)
        finally:
            temp_path.unlink(missing_ok=True)


@contextmanager
def _registration_lock(config: Path, exclusive: bool):
    if exclusive:
        config.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    lock_path = config.with_name(f".{config.name}.lock")
    lock_fd = os.open(lock_path, os.O_CREAT | os.O_RDONLY | os.O_NOFOLLOW, 0o600)
    with os.fdopen(lock_fd, "rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
        yield


@contextmanager
def collection_registration(config: Path):
    if not config.exists():
        raise ValueError(f"No semantic database is registered in {config}. Run register-qdrant or register-db first.")
    # Read the routing decision under the lock, and keep it until the operation ends.
    with _registration_lock(config, exclusive=False):
        yield load_config(config)["semantic"]


@contextmanager
def _updating_config(config: Path):
    with _registration_lock(config, exclusive=True):
        settings = load_config(config)
        yield settings["semantic"]
        _write_config(config, settings)


def _set_model_settings(section, *, model=None, socket=None, tokenizer=None, ocr_language=None):
    for key, value in {"model": model, "socket": socket, "tokenizer": tokenizer, "ocr_language": ocr_language}.items():
        if value is not None:
            section[key] = str(value.expanduser().resolve()) if isinstance(value, Path) else value


def _set_sqlite_path(section, database: Path):
    # Earlier engines route all named writes to "database", ignoring collection_backend.
    # Keep the path available to 0.2 for documents and explicit rollback after a switch.
    if section["collection_backend"] == "qdrant":
        section.pop("database", None)
        section["sqlite_database"] = str(database)
    else:
        section.pop("sqlite_database", None)
        section["database"] = str(database)


def register_database(
    config: Path, database: Path | None = None, *, use_for_documents: bool = False, use_for_collections: bool = False, **model_settings,
) -> dict:
    with _updating_config(config) as section:
        if database is None:
            database = registered_database(section, config) or default_database()
        database = database.expanduser().resolve()
        if database == config:
            raise ValueError("The database and INI configuration must use different paths.")
        selected = collection_backend(section)
        initialize_database(database)
        section["collection_backend"] = "sqlite" if use_for_collections or selected is None else selected
        _set_sqlite_path(section, database)
        if use_for_documents:
            section["document_backend"] = "sqlite"
        _set_model_settings(section, **model_settings)
        return registration_status(config, database, section)


def _configure_qdrant(section, config: Path, url: str, namespace: str, key_file: Path | None):
    from .qdrant_store import initialize_qdrant

    if section.get("qdrant_managed_data"):
        _require_same_target(section, url, namespace)
        if key_file is not None:
            raise ValueError("Personal Qdrant manages its own key. Use a separate registration for an external server.")
        initialize_qdrant(*qdrant_settings(section, config))
        return
    try:
        key = key_file.expanduser().resolve(strict=True) if key_file is not None else None
    except (OSError, RuntimeError):
        raise ValueError("Qdrant API-key file could not be read.") from None
    # Re-registration at the same origin also supports rotating the key file.
    if (key is None and section.get("qdrant_url", "").rstrip("/") == url.rstrip("/")
            and section.get("qdrant_namespace") == namespace):
        key = qdrant_settings(section, config)[2]
    initialize_qdrant(url, namespace, key)
    section.update(qdrant_url=url, qdrant_namespace=namespace)
    if key is None:
        section.pop("qdrant_api_key_file", None)
    else:
        section["qdrant_api_key_file"] = str(key)


def _require_same_target(section, url: str, namespace: str):
    if (section.get("qdrant_url", "").rstrip("/") != url.rstrip("/")
            or section.get("qdrant_namespace") != namespace):
        raise ValueError("A different Qdrant namespace is in use. Use a separate registration for another namespace.")


def setup_personal(config: Path, data_dir=None, binary=None, *, migrate=False, **model_settings):
    from .personal_qdrant import default_data_dir, ensure_personal_qdrant
    from .qdrant_store import initialize_qdrant

    with _registration_lock(config, exclusive=True):
        settings = load_config(config)
        section = settings["semantic"]
        database = registered_database(section, config)
        managed = section.get("qdrant_managed_data")
        if managed:
            managed = config_path(managed, config)
            if data_dir and data_dir.expanduser().resolve() != managed:
                raise ValueError(f"This registration already uses {managed}. Use a separate registration for another directory.")
        elif database or section.get("qdrant_url"):
            if not migrate:
                if data_dir:
                    raise ValueError("An existing database is registered. Use --migrate-collections for SQLite notes, or a separate --config.")
                if any(value is not None for value in model_settings.values()):
                    raise ValueError("Use register-db or register-qdrant to change the model on this existing registration.")
                return {**registration_status(config, database, section), "setup": "existing"}
            if "qdrant" in (collection_backend(section), document_backend(section)):
                raise ValueError("An external Qdrant registration is in use. Keep it or use a separate --config.")

        location = managed or (data_dir or default_data_dir()).expanduser().absolute()
        if config.is_relative_to(location.resolve()):
            raise ValueError("Keep the semantic registration outside the Qdrant storage directory.")
        if migrate and collection_backend(section) != "qdrant":
            database = require_database(section, config)
        url, key, ca = ensure_personal_qdrant(location, binary, initialize=not managed)
        namespace = section.get("qdrant_namespace", "personal")
        connection = (url, namespace, key, ca)
        initialize_qdrant(*connection)
        section.update(qdrant_url=url, qdrant_namespace=namespace, qdrant_managed_data=str(location.resolve()),
                       qdrant_api_key_file=str(key))
        _set_model_settings(section, **model_settings)
        if migrate and collection_backend(section) == "sqlite":
            return {**_migrate_and_select(config, settings, database, connection), "setup": "migrated"}
        if not managed:
            section.update(document_backend="qdrant", collection_backend="qdrant")
        _write_config(config, settings)
        return {**registration_status(config, database, section), "setup": "ready"}


def register_qdrant(config: Path, url: str, namespace: str, *, api_key_file: Path | None = None, **model_settings) -> dict:
    with _updating_config(config) as section:
        selected = collection_backend(section)
        if selected == "qdrant":
            _require_same_target(section, url, namespace)
        _configure_qdrant(section, config, url, namespace, api_key_file)
        section.update(document_backend="qdrant", collection_backend=selected or "qdrant")
        _set_model_settings(section, **model_settings)
        return registration_status(config, registered_database(section, config), section)


def migrate_registered_collections(config: Path, url=None, namespace=None, api_key_file=None) -> dict:
    with _registration_lock(config, exclusive=True):
        settings = load_config(config)
        section = settings["semantic"]
        database = require_database(section, config)
        if (url is None) != (namespace is None):
            raise ValueError("Supply both --url and --namespace to select the Qdrant destination.")
        if url is None:
            url, namespace = _registered_endpoint(section)
        if "qdrant" in (document_backend(section), collection_backend(section)):
            _require_same_target(section, url, namespace)
        _configure_qdrant(section, config, url, namespace, api_key_file)
        return _migrate_and_select(config, settings, database, qdrant_settings(section, config))


def _migrate_and_select(config, settings, database, connection):
    from .collection_migration import migrate_collections
    from .qdrant_collections import QdrantCollectionStore

    section = settings["semantic"]
    with QdrantCollectionStore(*connection) as target, migrate_collections(database, target) as verified:
        section["collection_backend"] = "qdrant"
        _set_sqlite_path(section, database)
        _write_config(config, settings)
    return {**registration_status(config, database, section), "verified": verified}


def configured_socket(settings, config: Path) -> str | None:
    socket = settings.get("socket", "").strip()
    if socket:
        return str(config_path(socket, config))
    if os.environ.get("INFERENCE_SOCKET"):
        return None

    family_config = default_config().with_name("family.json")
    try:
        with family_config.open(encoding="utf-8") as stream:
            value = json.load(stream).get("inference", {}).get("socket")
    except FileNotFoundError:
        return None
    if value is not None and (not isinstance(value, str) or not Path(value).is_absolute()):
        raise ValueError(f"Expected an absolute inferenced socket in {family_config}.")
    return value
