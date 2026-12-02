"""Serve one systemd-accepted Unix connection to a directory-scoped Qdrant index."""

import argparse
import configparser
from contextlib import ExitStack, closing, contextmanager
import os
from pathlib import Path
import re
import socket
import sys

from .directory_client import MAX_REQUEST, receive, send
from .directory_identity import enter_peer, limit_worker_network, peer_identity, seal_credentials
from .directory_worker import work
from .qdrant_store import QdrantStore


def _request(client):
    request = receive(client, MAX_REQUEST)
    if not isinstance(request, dict):
        raise ValueError("Expected a directory index request.")
    operation = request.get("operation")
    fields = {"ingest": {"path"}, "search": {"query", "limit", "filter_candidates"}, "status": set()}
    if not isinstance(operation, str) or operation not in fields:
        raise ValueError("Unknown directory index operation.")
    if request.keys() - ({"operation", "folder", "folder_identity"} | fields[operation]):
        raise ValueError("Unexpected directory index parameters.")
    for key in (("folder", "path") if operation == "ingest" else ("folder",)):
        value = request.get(key)
        if (not isinstance(value, str) or not value.startswith("/") or "\x00" in value
                or len(os.fsencode(value)) > 4095 or ".." in Path(value).parts):
            raise ValueError("Select an absolute local directory or document path.")
    identity = request.get("folder_identity")
    if identity is not None and (not isinstance(identity, str) or not re.fullmatch(r"[0-9]{1,20}:[0-9]{1,20}", identity)):
        raise ValueError("Invalid folder identity.")
    if operation == "search" and (not isinstance(request.get("query"), str) or not request["query"].strip()
                                   or type(request.get("limit")) is not int or not 1 <= request["limit"] <= 100):
        raise ValueError("Search requires text and a limit from 1 to 100.")
    if not isinstance(request.get("filter_candidates", False), bool):
        raise ValueError("Invalid directory search filter.")
    return request


def _reply(channel):
    reply = receive(channel)
    if "error" in reply:
        raise ValueError(reply["error"])
    return reply["result"]


@contextmanager
def _worker(identity, request, config):
    broker, child = socket.socketpair()
    try:
        pid = os.fork()
    except BaseException:
        broker.close()
        child.close()
        raise
    if not pid:
        try:
            broker.close()
            enter_peer(identity, child)
            limit_worker_network()
            child.settimeout(300)
            work(child, request, config)
        except (Exception, KeyboardInterrupt) as error:
            try:
                send(child, {"error": str(error)[:1200]})
            except (OSError, ValueError):
                pass
        finally:
            os._exit(0)
    child.close()
    try:
        # No further identity transitions are necessary in the broker.
        seal_credentials()
        broker.settimeout(300)
        yield broker
    finally:
        broker.close()
        os.waitpid(pid, 0)


def _call(channel, method, **parameters):
    send(channel, {"method": method, **parameters})
    return _reply(channel)


def _ingest(worker, store, namespace, source):
    profile = _call(worker, "profile")
    previous = store.indexed_revision(source, profile)
    prepared = _call(worker, "stage", previous=previous)
    receipt = prepared["receipt"]
    digest = receipt["sha256"]

    def verify_source():
        if not _call(worker, "current", namespace=namespace, path=source, digest=digest):
            raise ValueError("The document changed or became inaccessible. Index it again.")
        if previous != store.indexed_revision(source, profile):
            raise ValueError("The document was indexed concurrently. Retry this file.")

    if prepared["write"] is not None:
        write = prepared["write"]
        store.replace_document(write["document"], write["passages"], profile, check_source=verify_source)
    else:
        verify_source()
    return {"document_backend": "qdrant", **receipt}


def _search(worker, stores, scope, limit, filter_client):
    folder = Path(scope["root"])
    tables = list(scope["tables"])
    if not stores:
        return []
    profile = _call(worker, "profile")
    vector = _call(worker, "query")
    ranked = []
    for namespace, store in stores:
        def allowed(path, digest):
            if not _call(worker, "current", namespace=namespace, path=path, digest=digest):
                return False
            if filter_client is None:
                return True
            # A client may narrow results (e.g. LOA workspace exclusions),
            # after the broker has independently authorized the candidate.
            send(filter_client, {"candidate": [path, digest]})
            return receive(filter_client, MAX_REQUEST) == {"allow": True}

        matches = store.search(vector, profile, limit, [], document_allowed=allowed, folder=folder)
        ranked.extend((row, namespace) for row in matches)
    ranked.sort(key=lambda match: (-match[0]["score"], match[0]["path"], match[0]["ordinal"]))
    result, seen, checked = [], set(), {}
    for row, namespace in ranked:
        doc = namespace, row["path"], row["sha256"]
        passage = row["path"], row["sha256"], row["ordinal"]
        if passage in seen:
            continue
        if doc not in checked:
            checked[doc] = _call(worker, "current", namespace=namespace, path=doc[1], digest=doc[2])
        if checked[doc]:
            seen.add(passage)
            row["directory_scope"] = {
                "folder_identity": scope["tables"][tables[0]], "ancestor_levels": tables.index(namespace),
                "table_identity": scope["tables"][namespace],
            }
            result.append(row)
            if len(result) == limit:
                break
    return result


def _serve(client, config, identity, request):
    worker_config = {k: config[k] for k in ("model", "tokenizer", "inference_socket") if k in config}
    # Fork before constructing any Qdrant client or reading the private API key.
    with _worker(identity, request, worker_config) as worker, ExitStack() as stack:
        scope = _reply(worker)
        stores = []
        for namespace in scope["tables"]:
            store = stack.enter_context(closing(QdrantStore(
                config["qdrant_url"], namespace, config["qdrant_api_key_file"])))
            if store.open_directory(create=request["operation"] == "ingest"):
                stores.append((namespace, store))
        if request["operation"] == "ingest":
            namespace, store = stores[0]
            result = _ingest(worker, store, namespace, scope["source"])
        elif request["operation"] == "search":
            result = _search(worker, stores, scope, request["limit"],
                             client if request.get("filter_candidates") else None)
        else:
            result = {"folder": scope["root"], "indexed": bool(stores), "document_backend": "qdrant"}
        _call(worker, "check-root", namespace=next(iter(scope["tables"])))
        send(client, {"result": result})


def serve(client, config):
    try:
        client.settimeout(300)
        identity = peer_identity(client)
        if identity[0] in (0, os.getuid()):
            raise ValueError("Select the directory index from a desktop user account.")
        request = _request(client)
        _serve(client, config, identity, request)
    except (ValueError, OSError, RuntimeError, EOFError, RecursionError) as error:
        send(client, {"error": str(error)[:1200] or "Directory index service unavailable."})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args(argv)
    settings = configparser.ConfigParser(interpolation=None)
    with args.config.open(encoding="utf-8") as stream:
        settings.read_file(stream)
    config = settings["directory"]
    if not config.get("qdrant_url") or not Path(config["qdrant_api_key_file"]).is_absolute():
        raise ValueError("Configure the service's local Qdrant URL and private API-key path.")
    with socket.socket(fileno=os.dup(sys.stdin.fileno())) as client:
        serve(client, config)


if __name__ == "__main__":
    main()
