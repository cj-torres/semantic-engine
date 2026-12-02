"""Build, tag, and embed passages for the local semantic index."""

import hashlib
import os
import re
import stat
from pathlib import Path

from .semantic_extract import MAX_FILE_BYTES, extract_document


TARGET_TOKENS = 384
BATCH_SIZE = 8
CHUNKER_VERSION = "sections-paragraphs-v1"
PARAGRAPHS = re.compile(r"\n(?:[^\S\n]*\n)+")
WORD_BOUNDARY = re.compile(r"\s+|[。！？；]")


def choose_split(text: str, count_tokens, target: int) -> int:
    """Find a bounded prefix that fits the model, preferring a nearby word boundary."""
    high = min(len(text), 8 * target)
    low = 0
    while low < high:
        middle = (low + high + 1) // 2
        if count_tokens(text[:middle]) <= target:
            low = middle
        else:
            high = middle - 1
    if low == 0:
        raise ValueError("The embedding input limit cannot fit a character from this document.")
    boundaries = list(WORD_BOUNDARY.finditer(text, low // 2, low))
    if boundaries:
        boundary = boundaries[-1].end()
        if count_tokens(text[:boundary].rstrip()) <= target:
            return boundary
    return low


def make_passages(sections, embedder, target: int) -> list[dict]:
    count_tokens = embedder.count_tokens
    result = []
    for section in sections:
        current = ""
        paragraphs = PARAGRAPHS.split(section.text.strip())
        for paragraph in paragraphs:
            paragraph = paragraph.strip()
            if not paragraph:
                continue
            if current:
                candidate = f"{current}\n\n{paragraph}"
                if len(candidate) <= 8 * target and count_tokens(candidate) <= target:
                    current = candidate
                    continue
                result.append((section.locator, current))
                current = ""
            while len(paragraph) > 8 * target or count_tokens(paragraph) > target:
                boundary = choose_split(paragraph, count_tokens, target)
                passage = paragraph[:boundary].strip()
                if passage:
                    result.append((section.locator, passage))
                paragraph = paragraph[boundary:].lstrip()
            current = paragraph
        if current:
            result.append((section.locator, current))
    return [
        {"ordinal": ordinal, "locator": locator, "text": text, "tags": []}
        for ordinal, (locator, text) in enumerate(result, start=1)
    ]


def apply_passage_tags(passages: list[dict], specifications: list[str]) -> None:
    for specification in specifications:
        number, separator, tag = specification.partition("=")
        if not separator or not number.isascii() or not number.isdecimal() or not tag.strip():
            raise ValueError("Passage tags use ORDINAL=TAG, for example 1=methods.")
        ordinal = int(number)
        if not 1 <= ordinal <= len(passages):
            raise ValueError(f"Passage {ordinal} does not exist. This document has {len(passages)} passages.")
        passages[ordinal - 1]["tags"].append(tag.strip())


def file_revision(info: os.stat_result, path: Path) -> tuple:
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"Expected a regular document file: {path}")
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def embedding_profile(embedder, target: int) -> dict:
    return {**embedder.profile, "chunker_version": CHUNKER_VERSION, "target_tokens": target}


def ingest(store, path: Path, embedder, *, tags: list[str], passage_tags: list[str], ocr_language: str,
           authorize_file=None, if_changed=False) -> dict:
    path = path.expanduser().resolve(strict=True)
    revision = file_revision(path.stat(), path)

    def verify_source():
        if authorize_file is not None:
            authorize_file(path)
        if file_revision(path.stat(), path) != revision:
            raise ValueError("Source changed during ingestion. Run ingestion again on the updated file.")

    def verify_open_file(fd):
        if authorize_file is not None:
            authorize_file(path, fd)
        if file_revision(os.fstat(fd), path) != revision:
            raise ValueError("Source changed during extraction. Run ingestion again on the updated file.")

    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        verify_open_file(stream.fileno())
        if os.fstat(fd).st_size > MAX_FILE_BYTES:
            raise ValueError("The source exceeds the extraction byte limit.")
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    verify_source()
    target = min(TARGET_TOKENS, embedder.max_tokens)
    profile = embedding_profile(embedder, target)
    previous = store.indexed_revision(path, profile) if if_changed else None
    if previous is not None:
        if digest == previous[0]:
            return {"path": str(path), "sha256": digest, "unchanged": True}
        if previous[1]:
            return {"path": str(path), "sha256": digest, "skipped": True, "reason": "manual_tags"}

    sections = extract_document(path, ocr_language=ocr_language, check_open_file=verify_open_file)
    passages = make_passages(sections, embedder, target)
    if not passages:
        raise ValueError("The document has no indexable text.")
    apply_passage_tags(passages, passage_tags)
    for offset in range(0, len(passages), BATCH_SIZE):
        batch = passages[offset:offset + BATCH_SIZE]
        vectors = embedder.embed([passage["text"] for passage in batch], purpose="document")
        for passage, vector in zip(batch, vectors, strict=True):
            passage["vector"] = vector

    def check_commit():
        verify_source()
        if if_changed and store.indexed_revision(path, profile) != previous:
            raise ValueError("The indexed document changed during refresh. Retry this file.")

    store.replace_document(
        {"path": str(path), "sha256": digest, "tags": tags}, passages, profile,
        check_source=check_commit,
    )
    return {
        "path": str(path), "sha256": digest, "model_id": profile["model_id"],
        "passages": [{"ordinal": row["ordinal"], "locator": row["locator"]} for row in passages],
    }
