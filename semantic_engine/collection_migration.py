"""Transfer the registered SQLite named collections without re-embedding their items."""

from contextlib import contextmanager
import math
import os
from pathlib import Path

from .semantic_store import _json, collection_export


def verify_collection(expected: dict, actual: dict) -> None:
    """Check identities, binding, revision, item contents, and native float32 vectors."""
    name = expected["name"]
    source_header = {k: v for k, v in expected.items() if k != "items"}
    target_header = {k: v for k, v in actual.items() if k != "items"}
    if _json(source_header) != _json(target_header):
        raise ValueError(f"Collection metadata differs in the migration destination: {name!r}.")
    source_items = sorted(expected["items"], key=lambda item: item["id"])
    target_items = sorted(actual["items"], key=lambda item: item["id"])
    if len(source_items) != expected["item_count"] or len(target_items) != len(source_items):
        raise ValueError(f"Collection item count differs in the migration destination: {name!r}.")
    for source, target in zip(source_items, target_items):
        source_data = {k: v for k, v in source.items() if k != "vector"}
        target_data = {k: v for k, v in target.items() if k != "vector"}
        if _json(source_data) != _json(target_data):
            raise ValueError(f"Item contents differ in the migration destination: {name!r}, {source['id']!r}.")
        original = source["vector"]
        stored = target.get("vector")
        # Qdrant stores float32 components and may renormalize a cosine vector.
        if (not isinstance(stored, (list, tuple)) or len(stored) != len(original)
                or not all(type(b) in (int, float) and math.isclose(a, b, rel_tol=2e-6, abs_tol=1e-37)
                           for a, b in zip(original, stored))):
            raise ValueError(f"Item vector differs in the migration destination: {name!r}, {source['id']!r}.")


@contextmanager
def migrate_collections(database, target):
    """Yield verified counts under the SQLite write reservation so the caller can switch."""
    database = Path(database).expanduser().absolute()
    source_identity = database.stat()
    with collection_export(database) as (headers, previous_max_id, snapshot):
        target.import_collections((snapshot(header) for header in headers), previous_max_id=previous_max_id)
        for header in headers:
            verify_collection(snapshot(header), target.export_collection(header["name"]))
        destination = sorted(target.list_collections(), key=lambda header: header["name"])
        if _json(destination) != _json(headers):
            raise ValueError("Named collection catalog changed during migration. The registration cannot be switched.")
        # SQLite locks the opened inode. A separately restored database can replace the configured path.
        if not os.path.samestat(source_identity, database.stat()):
            raise ValueError("The registered SQLite database was replaced during migration.")
        yield {"collections": len(headers), "items": sum(header["item_count"] for header in headers)}
