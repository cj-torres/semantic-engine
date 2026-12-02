"""Local protocol and CLI client for the Ridulian directory index."""

import json
import os
from pathlib import Path
import socket
import struct

DEFAULT_SOCKET = "/run/ridulian/index.sock"
MAX_FRAME = 32 * 1024 * 1024
MAX_REQUEST = 32 * 1024


def _read(sock, size):
    parts = bytearray()
    while len(parts) < size:
        part = sock.recv(min(size - len(parts), 65536))
        if not part:
            raise EOFError("Directory index connection closed.")
        parts.extend(part)
    return parts


def receive(sock, maximum=MAX_FRAME):
    length, = struct.unpack("!I", _read(sock, 4))
    if not 0 < length <= maximum:
        raise ValueError("Directory index message exceeds its size limit.")
    return json.loads(_read(sock, length))


def send(sock, obj, maximum=MAX_FRAME):
    data = json.dumps(obj, separators=(",", ":"), allow_nan=False).encode()
    if len(data) > maximum:
        raise ValueError("Directory index message exceeds its size limit.")
    sock.sendall(struct.pack("!I", len(data)) + data)


def add_commands(sub):
    for name in ("ingest", "search", "status"):
        parser = sub.add_parser("directory-" + name, help=f"{name} using the system directory index")
        parser.add_argument("--folder", required=True, type=Path)
        parser.add_argument("--folder-identity", help="device:inode from folder discovery")
        parser.add_argument("--socket", type=Path, help="directory index Unix socket")
        if name == "ingest":
            parser.add_argument("path", type=Path)
        if name == "search":
            parser.add_argument("--limit", type=int, default=10)
            parser.add_argument("query")


def run(args, *, document_allowed=None):
    operation = args.command.removeprefix("directory-")
    request = {"operation": operation, "folder": str(args.folder.expanduser().absolute()),
               "folder_identity": args.folder_identity}
    if operation == "ingest":
        request["path"] = str(args.path.expanduser().absolute())
    elif operation == "search":
        request.update(query=args.query, limit=args.limit)
        if document_allowed is not None:
            request["filter_candidates"] = True
    endpoint = args.socket or os.environ.get("RIDULIAN_INDEX_SOCKET") or DEFAULT_SOCKET
    try:
        with socket.socket(socket.AF_UNIX) as sock:
            sock.settimeout(300)
            sock.connect(os.fspath(endpoint))
            send(sock, request, MAX_REQUEST)
            reply = receive(sock)
            while isinstance(reply, dict) and "candidate" in reply and document_allowed is not None:
                path, digest = reply["candidate"]
                send(sock, {"allow": bool(document_allowed(path, digest))}, MAX_REQUEST)
                reply = receive(sock)
    except (ConnectionError, FileNotFoundError, EOFError) as error:
        raise ValueError(f"Directory index service unavailable at {endpoint}. Check ridulian-index.socket.") from error
    if not isinstance(reply, dict) or not {"result", "error"}.intersection(reply):
        raise ValueError("Invalid reply from the directory index service.")
    if "error" in reply:
        raise ValueError(reply["error"])
    return reply["result"]
