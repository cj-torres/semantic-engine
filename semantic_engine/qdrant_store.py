"""Local Qdrant document index. Each point publishes one complete revision."""

import heapq
import http.client
import ipaddress
import json
from pathlib import Path
import re
import ssl
from urllib.parse import urlsplit
import uuid

from .qdrant_credentials import read_key_file
from .semantic_store import _profile, _score, _tag_names, _unit_vector


_OWNER = "semantic-engine/documents-v1"
_MAX_POINT = 16 * 1024 * 1024
_MAX_REPLY = 32 * 1024 * 1024
_PAGE = 16
_MAX_EXCLUDED = 512
_SCAN_BATCH = 128


def _match(key, value):
    return {"key": key, "match": {"value": value}}


class QdrantStore:
    """Authoritative document payloads and passage embeddings on a loopback server."""

    def __init__(self, url, namespace, api_key_file=None, ca_cert=None):
        try:
            parts = urlsplit(url)
            port = parts.port
        except ValueError:
            raise ValueError("Qdrant requires a valid loopback HTTP(S) origin.") from None
        if (parts.scheme not in ("http", "https") or not parts.hostname or port == 0 or parts.username is not None
                or parts.password is not None or parts.path not in ("", "/") or parts.query or parts.fragment):
            raise ValueError("Qdrant requires a local HTTP(S) origin without credentials or a path.")
        try:
            local = parts.hostname == "localhost" or ipaddress.ip_address(parts.hostname).is_loopback
        except ValueError:
            local = False
        if not local:
            raise ValueError("Qdrant document indexing requires a loopback endpoint.")
        if not re.fullmatch("[a-z][a-z0-9_-]{0,39}", namespace):
            raise ValueError("Qdrant namespace must start with a lowercase letter and use up to 40 lowercase letters, digits, underscores or hyphens.")
        self.prefix = f"semantic_engine_{namespace}_"
        self.registry = self.prefix + "registry"
        self.namespace = namespace
        self.engine_id = None
        self.headers = {"Content-Type": "application/json", "Connection": "close"}
        if api_key_file is not None:
            try:
                raw_key = read_key_file(api_key_file)
            except FileNotFoundError:
                raise ValueError("Qdrant API-key file could not be read.") from None
            self.headers["api-key"] = raw_key.decode("ascii").rstrip("\r\n")
        if ca_cert is not None and parts.scheme != "https":
            raise ValueError("A Qdrant CA certificate requires an HTTPS endpoint.")
        if parts.scheme == "https":
            context = ssl.create_default_context(cafile=ca_cert)
            self.connection = http.client.HTTPSConnection(parts.hostname, port or 443, timeout=30, context=context)
        else:
            self.connection = http.client.HTTPConnection(parts.hostname, port or 80, timeout=30)

    def _request(self, method, path, data=None, *, allow_missing=False, allow_conflict=False):
        body = None if data is None else json.dumps(data, separators=(",", ":"), allow_nan=False).encode()
        if body is not None and len(body) > _MAX_POINT:
            raise ValueError("Qdrant document exceeds the 16 MiB encoded point limit. Split this source before indexing.")
        try:
            self.connection.request(method, path, body, self.headers)
            response = self.connection.getresponse()
            raw = response.read(_MAX_REPLY + 1)
        except (OSError, http.client.HTTPException):
            raise ValueError("Qdrant did not confirm the request. Check the local endpoint and retry.") from None
        finally:
            # Model startup and extraction can outlast Qdrant's keepalive timeout.
            # HTTPConnection opens a fresh socket on its next request after close.
            self.connection.close()
        if (allow_missing and response.status == 404) or (allow_conflict and response.status == 409):
            return None
        if not 200 <= response.status < 300:
            raise ValueError(f"Qdrant returned HTTP {response.status}. Check the server settings and credentials.")
        if len(raw) > _MAX_REPLY:
            raise ValueError("Qdrant reply exceeds the 32 MiB limit.")
        try:
            reply = json.loads(raw)
        except (UnicodeError, ValueError):
            raise ValueError("Qdrant returned an invalid JSON response.") from None
        if not isinstance(reply, dict) or (path != "/" and "result" not in reply):
            raise ValueError("Qdrant returned an unexpected response.")
        return reply

    def _collection(self, name, *, create=None, metadata):
        endpoint = "/collections/" + name
        reply = self._request("GET", endpoint, allow_missing=True)
        if reply is None and create is not None:
            self._request("PUT", endpoint, create, allow_conflict=True)
            reply = self._request("GET", endpoint)
        if reply is None:
            return None
        info = reply["result"]
        if not isinstance(info, dict) or not isinstance(info.get("config"), dict):
            raise ValueError("Qdrant returned an invalid collection configuration.")
        marker = info["config"].get("metadata")
        if not isinstance(marker, dict):
            marker = {}
        if any(marker.get(key) != value for key, value in metadata.items()):
            raise ValueError("Qdrant collection name is already in use by a different schema or owner.")
        return info

    def _registry(self, *, create=False, missing_ok=False):
        version = self._request("GET", "/").get("version")
        match = re.match(r"^(\d+)\.(\d+)\.", version) if isinstance(version, str) else None
        if not match or tuple(map(int, match.groups())) < (1, 16):
            raise ValueError("Qdrant 1.16 or newer is required for conditional document updates.")
        marker = {"owner": _OWNER, "namespace": self.namespace, "role": "registry"}
        definition = {"vectors": {}, "metadata": {**marker, "engine_id": str(uuid.uuid4())}} if create else None
        info = self._collection(self.registry, create=definition, metadata=marker)
        if info is None:
            if missing_ok:
                return False
            raise ValueError("Qdrant namespace is missing. Register the intended engine namespace first.")
        try:
            self.engine_id = str(uuid.UUID(info["config"]["metadata"]["engine_id"]))
        except (KeyError, ValueError, TypeError, AttributeError):
            raise ValueError("Qdrant namespace has an invalid engine identity.") from None
        return True

    def open_directory(self, *, create=False):
        """Open a folder namespace, optionally creating it on explicit index requests."""
        return self._registry(create=create, missing_ok=True)

    def __enter__(self):
        try:
            self._registry()
        except BaseException:
            self.close()
            raise
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        self.connection.close()

    def _profile_collection(self, profile, *, create=False):
        key, _, dimension = _profile(profile)
        name = self.prefix + key
        metadata = {"owner": _OWNER, "engine_id": self.engine_id, "profile": key}
        vectors = {"size": dimension, "distance": "Cosine", "multivector_config": {"comparator": "max_sim"}}
        definition = {"vectors": vectors, "metadata": metadata, "on_disk_payload": True} if create else None
        info = self._collection(name, create=definition, metadata=metadata)
        if info is None:
            return None
        params = info["config"].get("params", {}).get("vectors")
        if not isinstance(params, dict) or any(params.get(k) != value for k, value in vectors.items()):
            raise ValueError("Qdrant collection vector schema differs from the registered embedding profile.")
        if create:
            for field in ("folders", "tag_keys"):
                if field not in info["payload_schema"]:
                    self._request("PUT", f"/collections/{name}/index?wait=true",
                                  {"field_name": field, "field_schema": "keyword"})
        return name

    def _point(self, name, point_id, fields, *, vectors=False):
        points = self._request("POST", f"/collections/{name}/points",
                               {"ids": [point_id], "with_payload": fields, "with_vector": vectors})["result"]
        if points == []:
            return None
        if not isinstance(points, list) or len(points) != 1 or not isinstance(points[0], dict):
            raise ValueError("Qdrant returned an unexpected document.")
        point = points[0]
        payload = point.get("payload")
        if point.get("id") != point_id or not isinstance(payload, dict) or (
                isinstance(fields, list) and not all(key in payload for key in fields)):
            raise ValueError("Qdrant document metadata is incomplete.")
        return point

    def _id(self, path):
        return str(uuid.uuid5(uuid.UUID(self.engine_id), str(path)))

    def _header(self, path, profile):
        name = self._profile_collection(profile)
        if name is None:
            return None
        point = self._point(name, self._id(path), ["sha256", "document_tags", "tag_keys", "generation"])
        return point["payload"] if point is not None else None

    def indexed_revision(self, path, profile):
        data = self._header(path, profile)
        return (data["sha256"], bool(data["tag_keys"])) if data is not None else None

    def document_matches(self, path, sha256, tags, profile):
        data = self._header(path, profile)
        return data is not None and data["sha256"] == sha256 and data["document_tags"] == _tag_names(tags)

    def replace_document(self, document, passages, profile, *, check_source=None):
        _, _, dimension = _profile(profile)
        path, digest = str(document["path"]), document["sha256"]
        if not Path(path).is_absolute() or not isinstance(digest, str) or not digest:
            raise ValueError("A document needs an absolute path and source revision.")
        if not passages:
            raise ValueError("A document needs at least one passage.")
        doc_tags = _tag_names(document["tags"])
        tag_keys = {tag.casefold() for tag in doc_tags}
        entries, vectors, ordinals = [], [], set()
        for passage in passages:
            ordinal = passage["ordinal"]
            if type(ordinal) is not int or ordinal < 0 or ordinal in ordinals or not isinstance(passage["text"], str):
                raise ValueError("Each passage needs text and a distinct nonnegative ordinal.")
            ordinals.add(ordinal)
            tags = _tag_names(passage["tags"])
            tag_keys.update(tag.casefold() for tag in tags)
            entries.append({"ordinal": ordinal, "text": passage["text"], "tags": tags, "locator": passage["locator"]})
            vectors.append(_unit_vector(passage["vector"], dimension))
        name = self._profile_collection(profile, create=True)
        point_id = self._id(path)
        current = self._point(name, point_id, ["generation"])
        # Qdrant 1.16 inserts a missing point and applies the generation filter
        # to existing points. This protects a concurrent change after check_source.
        expected = current["payload"]["generation"] if current else "absent"
        generation = str(uuid.uuid4())
        payload = {"generation": generation, "path": path, "sha256": digest,
                   "folders": list(map(str, Path(path).parents)), "document_tags": doc_tags,
                   "tag_keys": sorted(tag_keys), "passages": entries}
        if check_source is not None:
            check_source()
        self._request("PUT", f"/collections/{name}/points?wait=true&ordering=strong", {
            "points": [{"id": point_id, "vector": vectors, "payload": payload}],
            "update_filter": {"must": [_match("generation", expected)]},
        })
        confirmed = self._point(name, point_id, ["generation"])
        if confirmed is None or confirmed["payload"]["generation"] != generation:
            raise ValueError("Qdrant document changed during indexing. Retry this source.")

    def _ranked_pages(self, name, query, filters):
        endpoint = f"/collections/{name}/points"
        request = {"query": [query], "params": {"exact": True}, "limit": _PAGE,
                   "with_payload": ["path", "sha256", "generation"]}
        selection = {"must": filters}
        excluded = []
        # Offset-based nearest-neighbor pages can repeat or omit equal scores.
        while len(excluded) < _MAX_EXCLUDED:
            page = self._request("POST", endpoint + "/query", {**request, "filter": selection})["result"]["points"]
            yield page, True
            if len(page) < _PAGE:
                return
            excluded.extend(hit["id"] for hit in page)
            selection["must_not"] = [{"has_id": excluded}]

        # Many tied or inaccessible documents can prevent early termination.
        # Bound the exclusion filter and rank the rest in stable point-ID batches.
        scroll = {"filter": selection, "limit": _SCAN_BATCH, "with_payload": False, "with_vector": False}
        while True:
            batch = self._request("POST", endpoint + "/scroll", scroll)["result"]
            ids = [point["id"] for point in batch["points"]]
            if ids:
                subset = {"must": [*filters, {"has_id": ids}]}
                page = self._request("POST", endpoint + "/query", {**request, "limit": len(ids), "filter": subset})
                yield page["result"]["points"], False
            if batch["next_page_offset"] is None:
                return
            scroll["offset"] = batch["next_page_offset"]

    def search(self, vector, profile, limit, tags, *, document_allowed=None, folder=None):
        if type(limit) is not int or limit <= 0:
            raise ValueError("Search limit must be a positive integer.")
        _, _, dimension = _profile(profile)
        query = _unit_vector(vector, dimension)
        required = {tag.casefold() for tag in _tag_names(tags)}
        name = self._profile_collection(profile)
        if name is None:
            return []
        filters = [_match("tag_keys", tag) for tag in sorted(required)]
        if folder is not None:
            filters.append(_match("folders", str(folder)))
        best = []
        # MAX_SIM for one query vector is the best cosine of any passage in the
        # document. Include a conservative float32 accumulation margin near ties.
        roundoff = 8 * len(query) * 2**-23
        for page, globally_ranked in self._ranked_pages(name, query, filters):
            for hit in page:
                if len(best) == limit and hit["score"] + roundoff < best[-1]["score"]:
                    if globally_ranked:
                        return best
                    break
                header = hit["payload"]
                path, digest = header["path"], header["sha256"]
                if ((folder is not None and folder not in Path(path).parents)
                        or (document_allowed is not None and not document_allowed(path, digest))):
                    continue
                point = self._point(name, hit["id"], True, vectors=True)
                if point is None or any(point["payload"].get(key) != header[key] for key in ("generation", "path", "sha256")):
                    continue
                payload = point["payload"]
                found = []
                for entry, stored in zip(payload["passages"], point["vector"], strict=True):
                    labels = _tag_names(payload["document_tags"] + entry["tags"])
                    if required.issubset(tag.casefold() for tag in labels):
                        found.append({"path": path, "sha256": digest, "ordinal": entry["ordinal"],
                                      "locator": entry["locator"], "text": entry["text"], "tags": labels,
                                      "document_tags": payload["document_tags"], "passage_tags": entry["tags"],
                                      "score": _score(query, stored), "profile": profile})
                best = heapq.nsmallest(limit, best + found, key=lambda row: (-row["score"], row["path"], row["ordinal"]))
        return best


def initialize_qdrant(url, namespace, api_key_file=None, ca_cert=None):
    store = QdrantStore(url, namespace, api_key_file, ca_cert)
    try:
        store._registry(create=True)
    finally:
        store.close()
