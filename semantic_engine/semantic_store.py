"""Local, explicitly initialized SQLite storage for semantic search."""

from collections.abc import Callable
from contextlib import closing, contextmanager
from itertools import islice
import hashlib
import heapq
import json
import math
import os
from pathlib import Path
import sqlite3
import struct
import tempfile


_APPLICATION_ID = 0x4C4F4153  # LOAS
_SCHEMA_VERSION = 2
_DOCUMENT_TABLES = {"embedding_profiles", "documents", "passages"}
_COLLECTION_TABLES = {"collections", "collection_items"}
_DOCUMENT_SCHEMA = """
CREATE TABLE embedding_profiles (
    profile_key TEXT PRIMARY KEY,
    definition TEXT NOT NULL
);
CREATE TABLE documents (
    profile_key TEXT NOT NULL REFERENCES embedding_profiles(profile_key),
    path TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    tags TEXT NOT NULL,
    PRIMARY KEY (profile_key, path)
);
CREATE TABLE passages (
    profile_key TEXT NOT NULL,
    path TEXT NOT NULL,
    ordinal INTEGER NOT NULL CHECK (ordinal >= 0),
    locator TEXT NOT NULL,
    body TEXT NOT NULL,
    tags TEXT NOT NULL,
    vector BLOB NOT NULL,
    PRIMARY KEY (profile_key, path, ordinal),
    FOREIGN KEY (profile_key, path) REFERENCES documents(profile_key, path)
        ON DELETE CASCADE
);
"""
_COLLECTION_SCHEMA = (
    """
    CREATE TABLE collections (
        collection_id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL UNIQUE,
        model TEXT NOT NULL,
        tokenizer TEXT,
        profile_key TEXT NOT NULL REFERENCES embedding_profiles(profile_key),
        revision INTEGER NOT NULL DEFAULT 0
    )
    """,
    """
    CREATE TABLE collection_items (
        collection_id INTEGER NOT NULL REFERENCES collections(collection_id) ON DELETE CASCADE,
        item_id TEXT NOT NULL,
        body TEXT NOT NULL,
        tags TEXT NOT NULL,
        metadata TEXT NOT NULL,
        vector BLOB NOT NULL,
        PRIMARY KEY (collection_id, item_id)
    )
    """,
)
_COLLECTION_SELECT = """
    SELECT c.collection_id, c.name, c.model, c.tokenizer, p.definition, c.revision,
           (SELECT COUNT(*) FROM collection_items WHERE collection_id = c.collection_id)
    FROM collections AS c JOIN embedding_profiles AS p USING (profile_key)
"""


def _connect(path: Path, mode: str) -> sqlite3.Connection:
    return sqlite3.connect(
        f"{path.as_uri()}?mode={mode}", uri=True, isolation_level="IMMEDIATE"
    )


def _check_database(connection: sqlite3.Connection, path: Path) -> int:
    try:
        application_id = connection.execute("PRAGMA application_id").fetchone()[0]
        version = connection.execute("PRAGMA user_version").fetchone()[0]
        schema = connection.execute("SELECT name FROM sqlite_schema WHERE type = 'table'")
        tables = {name for (name,) in schema}
    except sqlite3.DatabaseError as error:
        raise ValueError(f"Unable to read semantic database at {path}: {error}") from error
    if application_id != _APPLICATION_ID or not _DOCUMENT_TABLES.issubset(tables):
        raise ValueError(f"The file is not a LOA semantic database: {path}")
    if version not in (1, _SCHEMA_VERSION):
        raise ValueError(f"Unsupported LOA semantic database version {version}: {path}")
    if version == _SCHEMA_VERSION and not _COLLECTION_TABLES.issubset(tables):
        raise ValueError(f"The file is missing the LOA semantic collection tables: {path}")
    return version


def _create_collection_tables(connection: sqlite3.Connection) -> None:
    for statement in _COLLECTION_SCHEMA:
        connection.execute(statement)
    connection.execute(f"PRAGMA user_version = {_SCHEMA_VERSION}")


def _ensure_schema(connection: sqlite3.Connection, path: Path) -> None:
    if _check_database(connection, path) == 1:
        with connection:
            connection.execute("BEGIN IMMEDIATE")
            # Another process can migrate the database while we wait for the lock.
            if _check_database(connection, path) == 1:
                _create_collection_tables(connection)


def _check_existing_database(path: Path) -> None:
    if not path.is_file():
        raise ValueError(f"The semantic database path is not a regular file: {path}")
    with closing(_connect(path, "ro")) as connection:
        version = _check_database(connection, path)
    if version == 1:
        with closing(_connect(path, "rw")) as connection:
            _ensure_schema(connection, path)


def initialize_database(path: Path) -> None:
    """Create a private database, or validate and upgrade an existing one."""
    path = Path(path).expanduser().absolute()
    if os.path.lexists(path):
        _check_existing_database(path)
        return

    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd, temporary_name = tempfile.mkstemp(prefix=".loa-semantic-", dir=path.parent)
    os.close(fd)
    temporary_path = Path(temporary_name)
    try:
        with closing(_connect(temporary_path, "rw")) as connection:
            with connection:
                connection.executescript(
                    f"BEGIN IMMEDIATE; PRAGMA application_id = {_APPLICATION_ID}; {_DOCUMENT_SCHEMA}"
                )
                _create_collection_tables(connection)
        try:
            # A competing initializer or unrelated new file must retain its path.
            os.link(temporary_path, path)
        except FileExistsError:
            _check_existing_database(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _json(value) -> str:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def _profile(profile: dict) -> tuple[str, str, int]:
    for field in ("model_id", "vector_space_id"):
        if not isinstance(profile.get(field), str) or not profile[field].strip():
            raise ValueError(f"The embedding profile requires {field}.")
    dimension = profile.get("dimension")
    if type(dimension) is not int or dimension <= 0:
        raise ValueError("The embedding profile requires a positive integer dimension.")
    definition = _json(profile)
    return hashlib.sha256(definition.encode("utf-8")).hexdigest(), definition, dimension


def _tag_names(tags: list[str]) -> list[str]:
    if not isinstance(tags, list) or any(
        not isinstance(tag, str) or not tag.strip() for tag in tags
    ):
        raise ValueError("Tags must be a list of nonempty strings.")
    canonical = {}
    for label in tags:
        label = label.strip()
        canonical.setdefault(label.casefold(), label)
    return [canonical[key] for key in sorted(canonical)]


def _unit_vector(vector: list[float], dimension: int) -> tuple[float, ...]:
    if len(vector) != dimension:
        raise ValueError(f"Expected an embedding with {dimension} components.")
    if any(type(component) not in (float, int) for component in vector):
        raise ValueError("Embedding components must be numbers.")
    try:
        values = tuple(float(component) for component in vector)
    except OverflowError as error:
        raise ValueError("Embedding components must be finite numbers.") from error
    if not all(math.isfinite(value) for value in values):
        raise ValueError("Embedding components must be finite numbers.")
    scale = max(abs(value) for value in values)
    if not scale:
        raise ValueError("A zero embedding has no cosine similarity.")
    scaled = tuple(value / scale for value in values)
    norm = math.hypot(*scaled)
    return tuple(value / norm for value in scaled)


def _score(query: tuple[float, ...], candidate: tuple[float, ...]) -> float:
    score = math.fsum(left * right for left, right in zip(query, candidate))
    return max(-1.0, min(1.0, score))


def _nonempty(value: str, label: str) -> str:
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        raise ValueError(f"{label} must be a nonempty string without NUL characters.")
    return value


def _collection_details(row: tuple) -> dict:
    collection_id, name, model, tokenizer, definition, revision, count = row
    return {
        "collection_id": collection_id, "name": name, "model": model, "tokenizer": tokenizer,
        "profile": json.loads(definition), "revision": revision, "item_count": count,
    }


def _item_details(row: tuple) -> dict:
    item_id, body, labels, metadata = row
    return {"id": item_id, "text": body, "tags": json.loads(labels), "metadata": json.loads(metadata)}


def _tokenizer_path(tokenizer: str | Path | None) -> str | None:
    if tokenizer is None:
        return None
    return str(Path(_nonempty(os.fspath(tokenizer), "Tokenizer path")).expanduser().resolve())


@contextmanager
def collection_export(path: Path):
    """Hold a consistent source and exclude SQLite writes through the registration switch."""
    path = Path(path).expanduser().absolute()
    with closing(_connect(path, "rw")) as connection, connection:
        connection.execute("BEGIN IMMEDIATE")
        version = _check_database(connection, path)
        headers, previous_max_id = [], 0
        if version == _SCHEMA_VERSION:
            for table in ("collections", "collection_items"):
                if connection.execute(f"PRAGMA foreign_key_check({table})").fetchone():
                    raise ValueError("The SQLite collection index contains an invalid reference.")
            headers = [_collection_details(row) for row in connection.execute(_COLLECTION_SELECT + " ORDER BY c.name")]
            sequence = connection.execute("SELECT seq FROM sqlite_sequence WHERE name = 'collections'").fetchone()
            largest_id = max((row["collection_id"] for row in headers), default=0)
            previous_max_id = max(sequence[0] if sequence else 0, largest_id)

        def snapshot(header):
            _, _, dimension = _profile(header["profile"])
            rows = connection.execute(
                """SELECT item_id, body, tags, metadata, vector FROM collection_items
                   WHERE collection_id = ? ORDER BY item_id""", (header["collection_id"],),
            )
            items = []
            for item_id, body, tags, metadata, blob in rows:
                if not isinstance(blob, bytes) or len(blob) != dimension * 8:
                    raise ValueError("A SQLite item vector has the wrong length for its collection.")
                vector = list(struct.unpack(f"<{dimension}d", blob))
                if not math.isclose(math.hypot(*vector), 1.0, rel_tol=1e-12):
                    raise ValueError("A SQLite collection contains an invalid normalized vector.")
                items.append({**_item_details((item_id, body, tags, metadata)), "vector": vector})
            return {**header, "items": items}

        yield headers, previous_max_id, snapshot


class SemanticStore:
    """Read and update an existing, local LOA semantic database."""

    def __init__(self, path: Path):
        path = Path(path).expanduser().absolute()
        if not path.exists():
            raise FileNotFoundError(f"Semantic database has not been initialized: {path}")
        if not path.is_file():
            raise ValueError(f"The semantic database path is not a regular file: {path}")
        self._connection = _connect(path, "rw")
        try:
            _ensure_schema(self._connection, path)
            self._connection.execute("PRAGMA foreign_keys = ON")
        except BaseException:
            self._connection.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        self._connection.close()

    def _save_profile(self, profile_key: str, definition: str) -> None:
        self._connection.execute(
            "INSERT OR IGNORE INTO embedding_profiles (profile_key, definition) VALUES (?, ?)",
            (profile_key, definition),
        )

    def document_matches(self, path: str, sha256: str, tags: list[str], profile: dict) -> bool:
        """Check whether this profile already holds the source revision and tags."""
        profile_key, _, _ = _profile(profile)
        indexed = self._connection.execute(
            "SELECT sha256, tags FROM documents WHERE profile_key = ? AND path = ?",
            (profile_key, os.fspath(path)),
        ).fetchone()
        return indexed == (sha256, _json(_tag_names(tags)))

    def indexed_revision(self, path: Path, profile: dict):
        """Digest and presence of human tags for a conditional folder refresh."""
        key, _, _ = _profile(profile)
        return self._connection.execute(
            """SELECT d.sha256, (d.tags != '[]' OR EXISTS (
                 SELECT 1 FROM passages AS p WHERE p.profile_key=d.profile_key
                 AND p.path=d.path AND p.tags != '[]'))
               FROM documents AS d WHERE d.profile_key=? AND d.path=?""",
            (key, str(path)),
        ).fetchone()

    def replace_document(
        self,
        document: dict,
        passages: list[dict],
        profile: dict,
        *,
        check_source: Callable[[], None] | None = None,
    ) -> None:
        """Atomically replace a source and its passages within one embedding profile."""
        profile_key, definition, dimension = _profile(profile)
        path = os.fspath(document["path"])
        if not isinstance(path, str) or not path:
            raise ValueError("A source path is required.")
        sha256 = document["sha256"]
        if not isinstance(sha256, str) or not sha256:
            raise ValueError("A source revision is required.")
        document_tags = _json(_tag_names(document["tags"]))
        packed = struct.Struct(f"<{dimension}d")
        records = []
        ordinals = set()
        for passage in passages:
            ordinal = passage["ordinal"]
            if type(ordinal) is not int or ordinal < 0 or ordinal in ordinals:
                raise ValueError("Passage ordinals must be distinct nonnegative integers.")
            ordinals.add(ordinal)
            body = passage["text"]
            if not isinstance(body, str):
                raise ValueError("Passage text must be a string.")
            records.append(
                (
                    profile_key,
                    path,
                    ordinal,
                    _json(passage["locator"]),
                    body,
                    _json(_tag_names(passage["tags"])),
                    packed.pack(*_unit_vector(passage["vector"], dimension)),
                )
            )

        with self._connection:
            self._connection.execute("BEGIN IMMEDIATE")
            if check_source is not None:
                check_source()
            self._save_profile(profile_key, definition)
            self._connection.execute(
                """
                INSERT INTO documents (profile_key, path, sha256, tags) VALUES (?, ?, ?, ?)
                ON CONFLICT (profile_key, path) DO UPDATE
                    SET sha256 = excluded.sha256, tags = excluded.tags
                """,
                (profile_key, path, sha256, document_tags),
            )
            self._connection.execute(
                "DELETE FROM passages WHERE profile_key = ? AND path = ?", (profile_key, path)
            )
            self._connection.executemany(
                """
                INSERT INTO passages (profile_key, path, ordinal, locator, body, tags, vector)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                records,
            )

    def search(self, vector: list[float], profile: dict, limit: int, tags: list[str], *,
               document_allowed: Callable[[str, str], bool] | None = None, folder: Path | None = None) -> list[dict]:
        """Return the best cosine matches requiring every requested tag."""
        if type(limit) is not int or limit <= 0:
            raise ValueError("Search limit must be a positive integer.")
        profile_key, definition, dimension = _profile(profile)
        requested_tags = {tag.casefold() for tag in _tag_names(tags)}
        query = _unit_vector(vector, dimension)
        unpack = struct.Struct(f"<{dimension}d").unpack
        profile = json.loads(definition)
        fields = "p.path, d.sha256, p.ordinal, p.locator, p.body, d.tags, p.tags"
        selector = """
            FROM passages AS p JOIN documents AS d USING (profile_key, path)
            WHERE p.profile_key = ?
            """
        parameters = [profile_key]
        if folder is None:
            statement = f"SELECT {fields}, p.vector {selector}"
        else:
            # '/' sorts immediately before '0' in SQLite's BINARY collation. This
            # range uses the (profile_key,path) index and treats %, _ and case literally.
            prefix = str(folder).rstrip("/") + "/"
            parameters.extend([prefix, prefix[:-1] + "0"])
            self._connection.create_function("loa_cosine", 1, lambda blob: _score(query, unpack(blob)))
            statement = """SELECT p.path, p.ordinal, loa_cosine(p.vector) AS similarity
                FROM passages AS p WHERE p.profile_key = ?
                AND p.path >= ? AND p.path < ? ORDER BY similarity DESC, p.path, p.ordinal"""

        def matches(rows):
            for path, sha256, ordinal, locator, body, doc_labels, labels, ranked in rows:
                document_tags = json.loads(doc_labels)
                passage_tags = json.loads(labels)
                combined = _tag_names(document_tags + passage_tags)
                if not requested_tags.issubset(tag.casefold() for tag in combined):
                    continue
                if document_allowed is not None and not document_allowed(path, sha256):
                    continue
                yield {
                    "path": path,
                    "sha256": sha256,
                    "ordinal": ordinal,
                    "locator": json.loads(locator),
                    "text": body,
                    "document_tags": document_tags,
                    "passage_tags": passage_tags,
                    "tags": combined,
                    "score": _score(query, unpack(ranked)) if folder is None else ranked,
                    "profile": profile,
                }

        if folder is None:
            with closing(self._connection.execute(statement, parameters)) as rows:
                return heapq.nsmallest(
                    limit, matches(rows), key=lambda hit: (-hit["score"], hit["path"], hit["ordinal"])
                )

        def finalists(ranked):
            # The sorter holds only keys and scores. Fetch passages in rank order
            # until enough sources satisfy the current file and tag checks.
            details = f"SELECT {fields} {selector} AND p.path = ? AND p.ordinal = ?"
            for path, ordinal, score in ranked:
                record = self._connection.execute(details, (profile_key, path, ordinal)).fetchone()
                yield (*record, score)

        self._connection.execute("SAVEPOINT folder_search")
        try:
            with closing(self._connection.execute(statement, parameters)) as ranked:
                return list(islice(matches(finalists(ranked)), limit))
        finally:
            self._connection.execute("RELEASE folder_search")

    def create_collection(
        self, name: str, model: str, profile: dict, *, tokenizer: str | Path | None = None,
    ) -> dict:
        """Create a named collection with one verified embedding profile."""
        name = _nonempty(name, "Collection name")
        model = _nonempty(model, "Embedding model")
        tokenizer = _tokenizer_path(tokenizer)
        profile_key, definition, _ = _profile(profile)
        with self._connection:
            self._connection.execute("BEGIN IMMEDIATE")
            self._save_profile(profile_key, definition)
            inserted = self._connection.execute(
                """
                INSERT INTO collections (name, model, tokenizer, profile_key) VALUES (?, ?, ?, ?)
                ON CONFLICT (name) DO NOTHING
                """,
                (name, model, tokenizer, profile_key),
            )
            if not inserted.rowcount:
                raise ValueError(f"Collection already exists: {name}")
            return self.get_collection(name)

    def list_collections(self) -> list[dict]:
        rows = self._connection.execute(_COLLECTION_SELECT + " ORDER BY c.name")
        return [_collection_details(row) for row in rows]

    def get_collection(self, name: str, *, expected_id: int | None = None) -> dict:
        name = _nonempty(name, "Collection name")
        row = self._connection.execute(_COLLECTION_SELECT + " WHERE c.name = ?", (name,)).fetchone()
        if row is None:
            raise ValueError(f"Collection does not exist: {name}")
        collection = _collection_details(row)
        if expected_id is not None and collection["collection_id"] != expected_id:
            raise ValueError(f"Collection was replaced: {name}. Retry with the current collection.")
        return collection

    def rename_collection(self, name: str, new_name: str) -> dict:
        new_name = _nonempty(new_name, "Collection name")
        with self._connection:
            self._connection.execute("BEGIN IMMEDIATE")
            collection = self.get_collection(name)
            if name == new_name:
                return collection
            try:
                self._connection.execute(
                    "UPDATE collections SET name = ?, revision = revision + 1 WHERE collection_id = ?",
                    (new_name, collection["collection_id"]),
                )
            except sqlite3.IntegrityError as error:
                raise ValueError(f"Collection already exists: {new_name}") from error
            return self.get_collection(new_name)

    def delete_collection(self, name: str) -> dict:
        with self._connection:
            self._connection.execute("BEGIN IMMEDIATE")
            collection = self.get_collection(name)
            self._connection.execute(
                "DELETE FROM collections WHERE collection_id = ?", (collection["collection_id"],)
            )
            return collection

    def _require_profile(self, name: str, definition: str, expected_id: int | None) -> dict:
        collection = self.get_collection(name, expected_id=expected_id)
        if _json(collection["profile"]) != definition:
            raise ValueError(f"Embedding profile does not match collection {name!r}.")
        return collection

    def _bump_collection_revision(self, collection_id: int) -> None:
        self._connection.execute(
            "UPDATE collections SET revision = revision + 1 WHERE collection_id = ?", (collection_id,)
        )

    def upsert_item(
        self, collection: str, item_id: str, text: str, vector: list[float], profile: dict,
        *, tags: list[str], metadata: dict | None = None, expected_id: int | None = None,
    ) -> dict:
        """Insert or replace one item and its embedding within the named collection."""
        item_id = _nonempty(item_id, "Item ID")
        text = _nonempty(text, "Item text")
        if metadata is None:
            metadata = {}
        if not isinstance(metadata, dict) or any(not isinstance(key, str) for key in metadata):
            raise ValueError("Item metadata must be a JSON object with string keys.")
        labels = _json(_tag_names(tags))
        data = _json(metadata)
        _, definition, dimension = _profile(profile)
        blob = struct.pack(f"<{dimension}d", *_unit_vector(vector, dimension))
        with self._connection:
            self._connection.execute("BEGIN IMMEDIATE")
            target = self._require_profile(collection, definition, expected_id)["collection_id"]
            self._connection.execute(
                """
                INSERT INTO collection_items (collection_id, item_id, body, tags, metadata, vector)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT (collection_id, item_id) DO UPDATE SET
                    body = excluded.body, tags = excluded.tags, metadata = excluded.metadata,
                    vector = excluded.vector
                """,
                (target, item_id, text, labels, data, blob),
            )
            self._bump_collection_revision(target)
        return _item_details((item_id, text, labels, data))

    def _items_for(self, collection_id: int, limit: int | None = None) -> list[dict]:
        rows = self._connection.execute(
            """
            SELECT item_id, body, tags, metadata FROM collection_items
            WHERE collection_id = ? ORDER BY item_id LIMIT ?
            """,
            (collection_id, limit if limit is not None else -1),
        )
        return [_item_details(row) for row in rows]

    def list_items(self, collection: str, limit: int | None = None) -> list[dict]:
        if limit is not None and (type(limit) is not int or limit <= 0):
            raise ValueError("Item list limit must be a positive integer.")
        with self._connection:
            self._connection.execute("BEGIN")
            return self._items_for(self.get_collection(collection)["collection_id"], limit)

    def remove_item(self, collection: str, item_id: str) -> dict:
        item_id = _nonempty(item_id, "Item ID")
        with self._connection:
            self._connection.execute("BEGIN IMMEDIATE")
            target = self.get_collection(collection)["collection_id"]
            row = self._connection.execute(
                """
                SELECT item_id, body, tags, metadata FROM collection_items
                WHERE collection_id = ? AND item_id = ?
                """,
                (target, item_id),
            ).fetchone()
            if row is None:
                raise ValueError(f"Item {item_id!r} does not exist in collection {collection!r}.")
            self._connection.execute(
                "DELETE FROM collection_items WHERE collection_id = ? AND item_id = ?", (target, item_id)
            )
            self._bump_collection_revision(target)
            return _item_details(row)

    def search_collection(
        self, collection: str, vector: list[float], profile: dict, limit: int, tags: list[str],
        *, expected_id: int | None = None,
    ) -> list[dict]:
        """Return the best cosine matches from the collection's exact embedding profile."""
        if type(limit) is not int or limit <= 0:
            raise ValueError("Search limit must be a positive integer.")
        _, definition, dimension = _profile(profile)
        requested_tags = {tag.casefold() for tag in _tag_names(tags)}
        with self._connection:
            self._connection.execute("BEGIN")
            target = self._require_profile(collection, definition, expected_id)
            query = _unit_vector(vector, dimension)
            unpack = struct.Struct(f"<{dimension}d").unpack
            rows = self._connection.execute(
                """
                SELECT item_id, body, tags, metadata, vector FROM collection_items
                WHERE collection_id = ?
                """,
                (target["collection_id"],),
            )

            def matches():
                for item_id, body, labels, metadata, blob in rows:
                    item = _item_details((item_id, body, labels, metadata))
                    if requested_tags.issubset(tag.casefold() for tag in item["tags"]):
                        yield {**item, "score": _score(query, unpack(blob)), "profile": target["profile"]}

            return heapq.nsmallest(limit, matches(), key=lambda hit: (-hit["score"], hit["id"]))

    def snapshot_collection(self, name: str) -> dict:
        """Read a binding, revision, and its item records from one SQLite snapshot."""
        with self._connection:
            self._connection.execute("BEGIN")
            target = self.get_collection(name)
            return {**target, "items": self._items_for(target["collection_id"])}

    def rebind_collection(
        self, name: str, model: str, profile: dict, vectors: dict[str, list[float]],
        *, tokenizer: str | Path | None = None, expected_id: int, expected_revision: int,
    ) -> dict:
        """Publish the new profile and every re-embedded vector in one transaction."""
        model = _nonempty(model, "Embedding model")
        tokenizer = _tokenizer_path(tokenizer)
        profile_key, definition, dimension = _profile(profile)
        pack = struct.Struct(f"<{dimension}d").pack
        blobs = {item_id: pack(*_unit_vector(vector, dimension)) for item_id, vector in vectors.items()}
        with self._connection:
            self._connection.execute("BEGIN IMMEDIATE")
            target = self.get_collection(name, expected_id=expected_id)
            if target["revision"] != expected_revision:
                raise ValueError(f"Collection changed during re-embedding: {name}. Retry the model change.")
            collection_id = target["collection_id"]
            rows = self._connection.execute(
                "SELECT item_id FROM collection_items WHERE collection_id = ?", (collection_id,)
            )
            if blobs.keys() != {item_id for (item_id,) in rows}:
                raise ValueError("Model changes require a new vector for every item in the collection.")
            self._save_profile(profile_key, definition)
            self._connection.executemany(
                "UPDATE collection_items SET vector = ? WHERE collection_id = ? AND item_id = ?",
                ((blob, collection_id, item_id) for item_id, blob in blobs.items()),
            )
            self._connection.execute(
                """
                UPDATE collections SET model = ?, tokenizer = ?, profile_key = ?, revision = revision + 1
                WHERE collection_id = ?
                """,
                (model, tokenizer, profile_key, collection_id),
            )
            return self.get_collection(name)
