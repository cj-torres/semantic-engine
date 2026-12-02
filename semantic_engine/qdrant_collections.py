"""Model-bound named collections in an engine-owned Qdrant namespace."""

from contextlib import contextmanager
import heapq
from itertools import batched
import json
import uuid

from .qdrant_store import QdrantStore, _match
from .semantic_store import _json, _nonempty, _profile, _tag_names, _tokenizer_path, _unit_vector


_SCHEMA = "semantic-engine/named-collections-v1"
_BATCH = 16
_QUERY_BATCH = 256
_WRITE = "?wait=true&ordering=strong"


def _new_id():
    return str(uuid.uuid4())


def _public(entry):
    return {key: value for key, value in entry.items() if key != "manifest"}


def _item(item_id, text, tags, metadata):
    if metadata is None:
        metadata = {}
    if not isinstance(metadata, dict) or any(not isinstance(key, str) for key in metadata):
        raise ValueError("Item metadata must be a JSON object with string keys.")
    return {"id": _nonempty(item_id, "Item ID"), "text": _nonempty(text, "Item text"),
            "tags": _tag_names(tags), "metadata": json.loads(_json(metadata))}


class QdrantCollectionStore(QdrantStore):
    """Publish immutable note points and item maps through one conditional catalog update."""

    def _catalog(self):
        point = self._point(self.registry, self._id(_SCHEMA), True)
        if point is None:
            return {"schema": _SCHEMA, "generation": "absent", "max_id": 0, "collections": {}, "retired": []}
        data = point["payload"]
        if data.get("schema") != _SCHEMA or not isinstance(data.get("collections"), dict):
            raise ValueError("Qdrant named collection catalog has an unexpected schema.")
        return data

    @staticmethod
    def _entry(catalog, name, expected_id=None, profile=None):
        entry = catalog["collections"].get(_nonempty(name, "Collection name"))
        if entry is None:
            raise ValueError(f"Collection does not exist: {name}")
        if expected_id is not None and entry["collection_id"] != expected_id:
            raise ValueError(f"Collection was replaced: {name}. Retry with the current collection.")
        if profile is not None and _json(entry["profile"]) != _json(profile):
            raise ValueError(f"Embedding profile does not match collection {name!r}.")
        return entry

    def _space(self, profile, *, create=False):
        profile_key, _, dimension = _profile(profile)
        name = self.prefix + "items_" + profile_key
        marker = {"owner": _SCHEMA, "engine_id": self.engine_id, "profile": profile_key}
        vectors = {"size": dimension, "distance": "Cosine"}
        spec = {"metadata": marker, "vectors": vectors, "on_disk_payload": True} if create else None
        info = self._collection(name, create=spec, metadata=marker)
        if info is None:
            raise ValueError("Qdrant named collection vector storage is missing.")
        params = info["config"]["params"]["vectors"]
        if any(params.get(k) != v for k, v in vectors.items()) or params.get("multivector_config"):
            raise ValueError("Qdrant named collection vector storage has an unexpected schema.")
        if create and "tags" not in info["payload_schema"]:
            self._request("PUT", f"/collections/{name}/index?wait=true", {"field_name": "tags", "field_schema": "keyword"})
        return name

    def _records(self, point_id):
        if point_id is None:
            return {}
        point = self._point(self.registry, point_id, True)
        if point is None or point["payload"].get("schema") != _SCHEMA + "/manifest":
            raise ValueError("Collection changed or its Qdrant item manifest is missing. Retry the operation.")
        return point["payload"]["records"]

    def _put(self, space, points):
        self._request("PUT", f"/collections/{space}/points" + _WRITE, {"points": points})

    def _delete_points(self, space, ids):
        for batch in batched(ids, _QUERY_BATCH):
            self._request("POST", f"/collections/{space}/points/delete" + _WRITE, {"points": batch})

    def _cleanup(self, retired):
        """Retirement is recorded in the catalog until the next successful write."""
        for old in retired:
            manifest = old["manifest"]
            if old["all"]:
                # The manifest is removed last, so an interrupted cleanup can be replayed.
                if self._point(self.registry, manifest, ["schema"]) is None:
                    continue
                ids = self._records(manifest).values()
            else:
                ids = old["removed"]
            if ids:
                space = self._space(old["profile"])
                self._delete_points(space, ids)
            self._delete_points(self.registry, [manifest])

    def _discard(self, staged):
        for space, ids in staged.items():
            try:
                self._delete_points(space, ids)
            except (OSError, ValueError):
                # A transport failure can leave unreachable staging points.
                pass

    @contextmanager
    def _change(self):
        catalog = self._catalog()
        self._cleanup(catalog["retired"])
        catalog["retired"] = []
        staged = {}
        try:
            yield catalog, staged
        except BaseException:
            # These unique points have not been published; independent writes never reference them.
            self._discard(staged)
            raise
        previous = catalog["generation"]
        generation = _new_id()
        catalog["generation"] = generation
        catalog["history"] = [previous, *catalog.get("history", [])[:31]]
        # Once the request has been sent, its effect may be unknown on connection loss.
        # Keep staged points intact; a subsequent call can reconcile the visible catalog.
        self._request("PUT", f"/collections/{self.registry}/points" + _WRITE, {
            "points": [{"id": self._id(_SCHEMA), "vector": {}, "payload": catalog}],
            "update_filter": {"must": [_match("generation", previous)]},
        })
        confirmed = self._catalog()
        if confirmed["generation"] != generation:
            history = confirmed.get("history", [])
            if generation in history:
                # Another writer observed our commit before our receipt was read.
                return
            if previous == confirmed["generation"] or previous in history:
                # Our update lost the comparison; none of these points was published.
                self._discard(staged)
            raise ValueError("Collection changed concurrently. Read the current collection and retry.")
        try:
            self._cleanup(catalog["retired"])
        except (OSError, ValueError):
            # Readers already see the complete new state. The next writer repeats cleanup.
            pass

    def _manifest(self, records, staged):
        if not records:
            return None
        manifest_id = _new_id()
        staged.setdefault(self.registry, []).append(manifest_id)
        self._put(self.registry, [{"id": manifest_id, "vector": {}, "payload": {
            "schema": _SCHEMA + "/manifest", "records": records}}])
        return manifest_id

    @staticmethod
    def _retire(catalog, entry, *, removed=(), all_items=False):
        if entry["manifest"] is not None:
            catalog["retired"].append({"manifest": entry["manifest"], "profile": entry["profile"],
                                       "all": all_items, "removed": list(removed)})

    def _stage_items(self, items, profile, staged):
        """Map public item IDs to new immutable points; preserve arbitrary JSON metadata."""
        records = {}
        space = self._space(profile, create=True)
        for batch in batched(items, _BATCH):
            points = []
            for source in batch:
                item = _item(source["id"], source["text"], source["tags"], source["metadata"])
                item_id = item["id"]
                if item_id in records:
                    raise ValueError("Duplicate item ID in named collection.")
                point_id = _new_id()
                records[item_id] = point_id
                points.append({"id": point_id, "vector": _unit_vector(source["vector"], profile["dimension"]),
                               "payload": {"item": _json(item), "tags": [t.casefold() for t in item["tags"]]}})
            staged.setdefault(space, []).extend(p["id"] for p in points)
            self._put(space, points)
        return records

    def _read_items(self, entry, records, *, vectors=False):
        if not records:
            return []
        space = self._space(entry["profile"])
        items = []
        for batch in batched(records.items(), _BATCH):
            points = self._request("POST", f"/collections/{space}/points", {
                "ids": [point_id for _, point_id in batch], "with_payload": ["item"], "with_vector": vectors})["result"]
            by_id = {p["id"]: p for p in points}
            for item_id, point_id in batch:
                point = by_id.get(point_id)
                if point is None:
                    raise ValueError("Collection changed or a Qdrant item is missing. Retry the operation.")
                item = json.loads(point["payload"]["item"])
                if item["id"] != item_id:
                    raise ValueError("Qdrant named collection item identity mismatch.")
                if vectors:
                    item["vector"] = point["vector"]
                items.append(item)
        return items

    def _unchanged(self, entry):
        current = self._entry(self._catalog(), entry["name"], entry["collection_id"])
        if current["revision"] != entry["revision"] or current["manifest"] != entry["manifest"]:
            raise ValueError("Collection changed while reading. Retry the operation.")

    def get_collection(self, name, *, expected_id=None):
        return _public(self._entry(self._catalog(), name, expected_id))

    def list_collections(self):
        entries = self._catalog()["collections"]
        return [_public(entries[name]) for name in sorted(entries)]

    @staticmethod
    def _binding(name, model, profile, tokenizer, collection_id, revision):
        _profile(profile)
        return {"name": _nonempty(name, "Collection name"), "model": _nonempty(model, "Embedding model"),
                "tokenizer": _tokenizer_path(tokenizer), "profile": profile, "collection_id": collection_id,
                "revision": revision, "item_count": 0, "manifest": None}

    def create_collection(self, name, model, profile, *, tokenizer=None):
        with self._change() as (catalog, _):
            if name in catalog["collections"]:
                raise ValueError(f"Collection already exists: {name}")
            catalog["max_id"] += 1
            entry = self._binding(name, model, profile, tokenizer, catalog["max_id"], 0)
            catalog["collections"][name] = entry
        return _public(entry)

    def rename_collection(self, name, new_name):
        _nonempty(new_name, "Collection name")
        if name == new_name:
            return self.get_collection(name)
        with self._change() as (catalog, _):
            entry = self._entry(catalog, name)
            if new_name in catalog["collections"]:
                raise ValueError(f"Collection already exists: {new_name}")
            del catalog["collections"][name]
            entry.update(name=new_name, revision=entry["revision"] + 1)
            catalog["collections"][new_name] = entry
        return _public(entry)

    def delete_collection(self, name):
        with self._change() as (catalog, _):
            entry = self._entry(catalog, name)
            self._retire(catalog, entry, all_items=True)
            del catalog["collections"][name]
        return _public(entry)

    def upsert_item(self, collection, item_id, text, vector, profile, *, tags, metadata=None, expected_id=None):
        item = _item(item_id, text, tags, metadata)
        with self._change() as (catalog, staged):
            entry = self._entry(catalog, collection, expected_id, profile)
            records = self._records(entry["manifest"])
            self._retire(catalog, entry, removed=[records[item_id]] if item_id in records else [])
            records.update(self._stage_items([{**item, "vector": vector}], profile, staged))
            entry.update(manifest=self._manifest(records, staged), item_count=len(records), revision=entry["revision"] + 1)
        return item

    def remove_item(self, collection, item_id):
        _nonempty(item_id, "Item ID")
        with self._change() as (catalog, staged):
            entry = self._entry(catalog, collection)
            records = self._records(entry["manifest"])
            if item_id not in records:
                raise ValueError(f"Item {item_id!r} does not exist in collection {collection!r}.")
            point_id = records.pop(item_id)
            item, = self._read_items(entry, {item_id: point_id})
            self._retire(catalog, entry, removed=[point_id])
            entry.update(manifest=self._manifest(records, staged), item_count=len(records), revision=entry["revision"] + 1)
        return item

    def list_items(self, collection, limit=None):
        if limit is not None and (type(limit) is not int or limit <= 0):
            raise ValueError("Item list limit must be a positive integer.")
        entry = self._entry(self._catalog(), collection)
        records = self._records(entry["manifest"])
        names = sorted(records)[:limit]
        result = self._read_items(entry, {name: records[name] for name in names})
        self._unchanged(entry)
        return result

    def _snapshot(self, entry, *, vectors):
        records = self._records(entry["manifest"])
        items = self._read_items(entry, {name: records[name] for name in sorted(records)}, vectors=vectors)
        return {**_public(entry), "items": items}

    def snapshot_collection(self, name):
        entry = self._entry(self._catalog(), name)
        result = self._snapshot(entry, vectors=False)
        self._unchanged(entry)
        return result

    def export_collection(self, name):
        entry = self._entry(self._catalog(), name)
        result = self._snapshot(entry, vectors=True)
        self._unchanged(entry)
        return result

    def rebind_collection(self, name, model, profile, vectors, *, tokenizer=None, expected_id, expected_revision):
        with self._change() as (catalog, staged):
            entry = self._entry(catalog, name, expected_id)
            if expected_revision != entry["revision"]:
                raise ValueError(f"Collection changed during re-embedding: {name}. Retry the model change.")
            records = self._records(entry["manifest"])
            if records.keys() != vectors.keys():
                raise ValueError("Model changes require a new vector for every item in the collection.")
            updated = self._binding(name, model, profile, tokenizer, expected_id, expected_revision + 1)
            items = self._read_items(entry, records)
            new_records = self._stage_items(({**item, "vector": vectors[item["id"]]} for item in items), profile, staged)
            updated.update(item_count=len(records), manifest=self._manifest(new_records, staged))
            self._retire(catalog, entry, all_items=True)
            catalog["collections"][name] = updated
        return _public(updated)

    def search_collection(self, collection, vector, profile, limit, tags, *, expected_id=None):
        if type(limit) is not int or limit <= 0:
            raise ValueError("Search limit must be a positive integer.")
        entry = self._entry(self._catalog(), collection, expected_id, profile)
        query = _unit_vector(vector, _profile(profile)[2])
        filters = [_match("tags", tag.casefold()) for tag in _tag_names(tags)]
        records = self._records(entry["manifest"])
        if not records:
            return []
        space = self._space(profile)
        best = []
        # Seek in bounded sets of immutable point IDs. Qdrant filters and scores
        # vectors; equal scores use the public item ID for stable ordering.
        for batch in batched(records.items(), _QUERY_BATCH):
            names = {point_id: item_id for item_id, point_id in batch}
            request = {"query": query, "params": {"exact": True}, "limit": len(batch),
                       "filter": {"must": [*filters, {"has_id": list(names)}]}, "with_payload": False}
            hits = self._request("POST", f"/collections/{space}/points/query", request)["result"]["points"]
            scores = [(-max(-1.0, min(1.0, hit["score"])), names[hit["id"]]) for hit in hits]
            best = heapq.nsmallest(limit, best + scores)
        items = self._read_items(entry, {name: records[name] for _, name in best})
        self._unchanged(entry)
        return [{**item, "score": -score, "profile": profile} for item, (score, _) in zip(items, best, strict=True)]

    def import_collections(self, snapshots, *, previous_max_id):
        """Verify every staged binding and atomically publish the complete SQLite catalog."""
        from .collection_migration import verify_collection

        with self._change() as (catalog, staged):
            existing = catalog["collections"]
            incoming = {}
            ids = set()
            for snapshot in snapshots:
                name, identity = snapshot["name"], snapshot["collection_id"]
                if name in incoming or identity in ids:
                    raise ValueError("Source has duplicate named collection identities.")
                if not existing and identity <= catalog["max_id"]:
                    raise ValueError("Migration would reuse a retired Qdrant collection identity. Use a fresh namespace.")
                ids.add(identity)
                if existing:
                    if name not in existing:
                        raise ValueError("Qdrant contains a different named collection catalog.")
                    entry = existing[name]
                else:
                    entry = self._binding(name, snapshot["model"], snapshot["profile"], snapshot["tokenizer"],
                                          identity, snapshot["revision"])
                    records = self._stage_items(snapshot["items"], entry["profile"], staged)
                    entry.update(manifest=self._manifest(records, staged), item_count=len(records))
                verify_collection(snapshot, self._snapshot(entry, vectors=True))
                incoming[name] = entry
            if existing and set(existing) != set(incoming):
                raise ValueError("Qdrant contains a different named collection catalog.")
            catalog["collections"] = incoming
            catalog["max_id"] = max(catalog["max_id"], previous_max_id, max(ids, default=0))
