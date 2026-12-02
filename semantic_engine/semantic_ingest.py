"""Index local documents and search model-bound collections of text items."""

import argparse
import configparser
from contextlib import contextmanager
from functools import cache
import json
import sqlite3
import sys
from pathlib import Path

from .semantic_config import (
    ProtectedSources,
    collection_registration,
    config_path,
    configured_socket,
    default_config,
    default_database,
    document_backend,
    load_config,
    migrate_registered_collections,
    open_collection_store,
    open_document_store,
    register_database,
    register_qdrant,
    registered_database,
    registration_status,
    setup_personal,
)
from .semantic_embedding import DEFAULT_MODEL, EmbeddingClient
from .semantic_index import TARGET_TOKENS, embedding_profile, ingest
from .semantic_index import make_passages as make_passages
from .semantic_scope import FolderScope


def get_embedder(settings, config: Path, *, model=None, tokenizer_path=None) -> EmbeddingClient:
    if model is None:
        model = settings.get("model", DEFAULT_MODEL)
        if settings.get("tokenizer"):
            tokenizer_path = config_path(settings["tokenizer"], config)
    return EmbeddingClient(
        model=model,
        socket=configured_socket(settings, config),
        tokenizer_path=tokenizer_path,
    )


def add_collection_commands(sub) -> None:
    for name, help_text in (
        ("create-collection", "create a collection bound to an embedding model"),
        ("rebind-collection", "re-embed a collection with another embedding model"),
    ):
        command = sub.add_parser(name, help=help_text)
        command.add_argument("collection")
        command.add_argument("--model", required=name == "rebind-collection", help="registered inferenced model")
        command.add_argument("--tokenizer", type=Path, help="local tokenizer.json for this model")
    sub.add_parser("list-collections", help="list named collections and their models")
    for name, help_text in (
        ("show-collection", "show a collection's binding and item count"),
        ("rename-collection", "rename a named collection"),
        ("delete-collection", "delete a named collection and all its items"),
        ("list-items", "list the items in a named collection"),
        ("delete-item", "remove an item from a named collection"),
    ):
        command = sub.add_parser(name, help=help_text)
        command.add_argument("collection")
        if name == "rename-collection":
            command.add_argument("new_name")
        if name == "delete-item":
            command.add_argument("item_id")
        if name == "list-items":
            command.add_argument("--limit", type=int, help="maximum number of items to return")
    item = sub.add_parser("add-item", help="add or replace a text item without a source file")
    item.add_argument("collection")
    item.add_argument("item_id")
    text_source = item.add_mutually_exclusive_group(required=True)
    text_source.add_argument("text", nargs="?", help="text to embed")
    text_source.add_argument("--stdin", action="store_true", help="read text from standard input")
    item.add_argument("--tag", action="append", default=[], help="item tag, repeatable")
    item.add_argument("--metadata", help="optional JSON object attached to the item")


def parser(prog: str = "semantic-engine") -> argparse.ArgumentParser:
    command = argparse.ArgumentParser(prog=prog, description=__doc__)
    command.add_argument("--config", type=Path, default=default_config(), help="semantic INI file")
    sub = command.add_subparsers(dest="command", required=True)
    from . import directory_client
    directory_client.add_commands(sub)
    setup = sub.add_parser("setup-personal", help="prepare private Qdrant storage for the current account")
    setup.add_argument("--data-dir", type=Path, help="private directory (default: XDG_DATA_HOME/semantic-engine/qdrant)")
    setup.add_argument("--qdrant-binary", type=Path, help="path to the Qdrant 1.16+ executable")
    setup.add_argument("--migrate-collections", action="store_true", help="copy and verify existing SQLite named collections before switching")
    register = sub.add_parser("register-db", help="register or initialize an index at PATH")
    register.add_argument("path", type=Path, nargs="?", help=f"default: {default_database()}")
    register.add_argument("--use-for-documents", action="store_true", help="select this SQLite database for document search")
    register.add_argument("--use-for-collections", action="store_true", help="explicitly select this SQLite file for named collections")
    qdrant = sub.add_parser("register-qdrant", help="register a local Qdrant namespace for documents and new collections")
    migrate = sub.add_parser("migrate-collections", help="copy and verify registered SQLite named collections, then select Qdrant")
    for command_parser in (qdrant, migrate):
        command_parser.add_argument("--url", required=command_parser is qdrant, help="loopback Qdrant HTTP(S) endpoint")
        command_parser.add_argument("--namespace", required=command_parser is qdrant, help="engine namespace on the Qdrant server")
        command_parser.add_argument("--api-key-file", type=Path, help="local file containing the Qdrant API key")
    for registration in (register, qdrant, setup):
        registration.add_argument("--model", help=f"registered inferenced model, default: {DEFAULT_MODEL}")
        registration.add_argument("--socket", type=Path, help="existing inferenced public socket")
        registration.add_argument("--tokenizer", type=Path, help="local tokenizer.json matching the model's profile")
        registration.add_argument("--ocr-language", help="Tesseract language, for example eng or eng+spa")
    sub.add_parser("status", help="show the registered storage backends and embedding model")
    add = sub.add_parser("ingest", help="extract, embed, and register a document")
    add.add_argument("path", type=Path)
    add.add_argument("--folder", type=Path, help="require the opened document to stay within this directory")
    add.add_argument("--folder-identity", metavar="DEVICE:INODE", help="expected decimal device and inode of --folder at discovery")
    add.add_argument("--if-changed", action="store_true", help="skip unchanged documents and preserve manually tagged records")
    add.add_argument("--tag", action="append", default=[], help="document tag, repeatable")
    add.add_argument("--passage-tag", action="append", default=[], metavar="ORDINAL=TAG", help="passage tag, repeatable")
    add.add_argument("--ocr-language", help="override the OCR language for this document")
    search = sub.add_parser("search", help="return nearest document passages or collection items")
    search.add_argument("query")
    scope = search.add_mutually_exclusive_group()
    scope.add_argument("--collection", help="search this named collection")
    scope.add_argument("--folder", type=Path, help="search current indexed documents beneath this directory")
    search.add_argument("--tag", action="append", default=[], help="required item, document, or passage tag, repeatable")
    search.add_argument("--limit", type=int, default=5)
    add_collection_commands(sub)
    return command


@contextmanager
def collection_embedder(settings, config: Path, collection: dict):
    with get_embedder(
        settings, config, model=collection["model"], tokenizer_path=collection["tokenizer"],
    ) as embedder:
        if embedder.profile != collection["profile"]:
            raise ValueError(
                f"The registered model for {collection['name']!r} no longer matches its embedding profile. "
                "Use rebind-collection to regenerate its vectors."
            )
        yield embedder


def configure_collection(args, store, settings, config: Path) -> dict:
    default_model = settings.get("model", DEFAULT_MODEL)
    model = default_model if args.model is None else args.model
    tokenizer = args.tokenizer
    if tokenizer is None and model == default_model and settings.get("tokenizer"):
        tokenizer = config_path(settings["tokenizer"], config)
    tokenizer_path = str(tokenizer.expanduser().resolve()) if tokenizer is not None else None
    if args.command == "create-collection":
        with get_embedder(settings, config, model=model, tokenizer_path=tokenizer_path) as embedder:
            return store.create_collection(args.collection, model, embedder.profile, tokenizer=tokenizer_path)

    snapshot = store.snapshot_collection(args.collection)
    items = snapshot["items"]
    with get_embedder(settings, config, model=model, tokenizer_path=tokenizer_path) as embedder:
        vectors = embedder.embed([item["text"] for item in items], purpose="document") if items else []
        return store.rebind_collection(
            args.collection, model, embedder.profile,
            {item["id"]: vector for item, vector in zip(items, vectors, strict=True)},
            tokenizer=tokenizer_path,
            expected_id=snapshot["collection_id"], expected_revision=snapshot["revision"],
        )


def run_collection(args, store, settings, config: Path) -> dict | list:
    match args.command:
        case "create-collection" | "rebind-collection":
            return configure_collection(args, store, settings, config)
        case "list-collections":
            return store.list_collections()
        case "show-collection":
            return store.get_collection(args.collection)
        case "rename-collection":
            return store.rename_collection(args.collection, args.new_name)
        case "delete-collection":
            return store.delete_collection(args.collection)
        case "list-items":
            return store.list_items(args.collection, args.limit)
        case "delete-item":
            return store.remove_item(args.collection, args.item_id)
        case "add-item":
            text = sys.stdin.read(65537) if args.stdin else args.text
            if not text.strip() or len(text.encode("utf-8")) > 65536:
                raise ValueError("An item needs nonblank text of at most 65536 UTF-8 bytes.")
            metadata = json.loads(args.metadata) if args.metadata is not None else None
            if args.metadata is not None and not isinstance(metadata, dict):
                raise ValueError("Item metadata must be a JSON object.")
            collection = store.get_collection(args.collection)
            with collection_embedder(settings, config, collection) as embedder:
                vector, = embedder.embed([text], purpose="document")
            return store.upsert_item(
                args.collection, args.item_id, text, vector, collection["profile"],
                tags=args.tag, metadata=metadata, expected_id=collection["collection_id"],
            )
    raise ValueError(f"Unknown collection command: {args.command}")


def run(args, *, authorize_file=None, document_allowed=None) -> dict | list:
    if args.command.startswith("directory-"):
        from . import directory_client
        return directory_client.run(args, document_allowed=document_allowed)
    config = args.config.expanduser().resolve()
    if args.command == "migrate-collections":
        return migrate_registered_collections(config, args.url, args.namespace, args.api_key_file)
    if args.command in ("register-db", "register-qdrant", "setup-personal"):
        model_settings = dict(model=args.model, socket=args.socket, tokenizer=args.tokenizer, ocr_language=args.ocr_language)
        if args.command == "setup-personal":
            return setup_personal(config, args.data_dir, args.qdrant_binary, migrate=args.migrate_collections, **model_settings)
        if args.command == "register-db":
            return register_database(config, args.path, use_for_documents=args.use_for_documents,
                                     use_for_collections=args.use_for_collections, **model_settings)
        return register_qdrant(config, args.url, args.namespace, api_key_file=args.api_key_file, **model_settings)

    if args.command == "search" and (not args.query.strip() or not 1 <= args.limit <= 100):
        raise ValueError("Search requires a non-empty query and a limit from 1 to 100.")
    documents = args.command in ("status", "ingest") or (args.command == "search" and args.collection is None)
    if not documents:
        with collection_registration(config) as section, open_collection_store(section, config) as store:
            if args.command != "search":
                return run_collection(args, store, section, config)
            collection = store.get_collection(args.collection)
            with collection_embedder(section, config, collection) as embedder:
                vector, = embedder.embed([args.query], purpose="query")
            return store.search_collection(
                args.collection, vector, collection["profile"], args.limit, args.tag,
                expected_id=collection["collection_id"],
            )

    section = load_config(config)["semantic"]
    database = registered_database(section, config)
    with open_document_store(section, config) as store:
        if args.command == "status":
            return registration_status(config, database, section)
        if args.command == "ingest":
            if args.if_changed and (args.tag or args.passage_tag or args.ocr_language):
                raise ValueError("Use explicit ingestion to change tags or the OCR language.")
            if args.folder is None and args.folder_identity is not None:
                raise ValueError("--folder-identity requires --folder.")
            folder = FolderScope(args.folder, args.folder_identity) if args.folder is not None else None
            selected = folder.source(args.path) if folder is not None else args.path.expanduser().resolve(strict=True)
            protected = ProtectedSources(section, config)

            def authorize(path, fd=None):
                if folder is not None:
                    if path != selected:
                        raise ValueError("The selected file changed since discovery.")
                    folder.authorize(path, fd)
                if authorize_file is not None:
                    authorize_file(path, fd)
                if not protected.allows(path, fd):
                    raise ValueError("The index, its configuration and its credentials cannot be ingested as documents.")

            authorize(selected)
            with get_embedder(section, config) as embedder:
                result = ingest(
                    store, selected, embedder, tags=args.tag, passage_tags=args.passage_tag,
                    ocr_language=args.ocr_language or section.get("ocr_language", "eng"),
                    authorize_file=authorize, if_changed=args.if_changed,
                )
            storage = document_backend(section)
            target = f"{section['qdrant_url']}#{section['qdrant_namespace']}" if storage == "qdrant" else str(database)
            return {"database": target, "document_backend": storage, **result}
        folder = FolderScope(args.folder) if args.folder is not None else None
        protected = ProtectedSources(section, config)
        scope_check = document_allowed or (folder.current if folder is not None else None)

        @cache
        def allowed(path, digest):
            return protected.allows_revision(path, digest) and (scope_check is None or scope_check(path, digest))

        with get_embedder(section, config) as embedder:
            vector, = embedder.embed([args.query], purpose="query")
            profile = embedding_profile(embedder, min(TARGET_TOKENS, embedder.max_tokens))
        return store.search(vector, profile, args.limit, args.tag, document_allowed=allowed,
                            folder=folder.root if folder is not None else None)


def main(argv=None, *, authorize_file=None, document_allowed=None, prog="semantic-engine") -> int:
    args = parser(prog).parse_args(argv)
    try:
        result = run(args, authorize_file=authorize_file, document_allowed=document_allowed)
    except (ValueError, OSError, RuntimeError, sqlite3.Error, configparser.Error) as exc:
        print(f"{prog}: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def compat_main() -> int:
    return main(prog="loa-semantic")


if __name__ == "__main__":
    raise SystemExit(main())
