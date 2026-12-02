"""Bounded, local document extraction for the semantic worker."""

from email import policy
from email.parser import BytesParser
from html.parser import HTMLParser
from pathlib import Path, PurePosixPath
from urllib.parse import unquote, urlsplit
from xml.etree import ElementTree as ET
import csv
import io
import json
import os
import posixpath
import re
import stat
import zipfile

from . import semantic_extract_support as support
from .semantic_extract_support import MAX_TEXT_BYTES, ExtractedSection, ExtractionError, decode_text
from .semantic_pdf import extract_pdf


PLAIN_SUFFIXES = {
    "", ".txt", ".md", ".markdown", ".rst", ".log", ".tex", ".org", ".yaml", ".yml", ".ini", ".cfg",
}
SUPPORTED_SUFFIXES = frozenset(PLAIN_SUFFIXES | {
    ".csv", ".tsv", ".json", ".xml", ".html", ".htm", ".rtf", ".doc",
    ".docx", ".odt", ".pdf", ".epub", ".eml",
})
MAX_FILE_BYTES = 64 * 1024 * 1024
MAX_SECTIONS = 25_000
MAX_EPUB_CHAPTERS = 512
MAX_ARCHIVE_MEMBERS = 10_000
MAX_ARCHIVE_EXPANSION = 256 * 1024 * 1024


def _read_text_bytes(source) -> bytes:
    data = source.read(MAX_TEXT_BYTES + 1)
    if len(data) > MAX_TEXT_BYTES:
        raise ExtractionError("The source exceeds the text extraction byte limit")
    return data


class _SafeXMLTreeBuilder(ET.TreeBuilder):
    def doctype(self, name, public_id, system_id):
        raise ExtractionError("XML document type declarations are unsupported")


def _xml(data: bytes):
    return ET.fromstring(data, parser=ET.XMLParser(target=_SafeXMLTreeBuilder()))


class _VisibleHTML(HTMLParser):
    _ignored = {"head", "script", "style", "template", "noscript"}
    _blocks = {
        "article", "aside", "blockquote", "br", "dd", "div", "dl", "dt", "figcaption",
        "figure", "footer", "h1", "h2", "h3", "h4", "h5", "h6", "header", "hr", "li",
        "main", "ol", "p", "pre", "section", "table", "tr", "ul",
    }

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.ignored = []
        self.parts = []

    def handle_starttag(self, tag, attrs):
        if tag in self._ignored:
            self.ignored.append(tag)
        elif not self.ignored and tag in self._blocks:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if self.ignored:
            if tag == self.ignored[-1]:
                self.ignored.pop()
        elif tag in self._blocks:
            self.parts.append("\n")
        elif tag in {"td", "th"}:
            self.parts.append("\t")

    def handle_data(self, data):
        if not self.ignored:
            self.parts.append(data)


def _html(text: str) -> str:
    parser = _VisibleHTML()
    parser.feed(text)
    parser.close()
    return "\n".join(line.strip() for line in "".join(parser.parts).splitlines() if line.strip())


def _zip_member(archive, name):
    with archive.open(name) as member:
        return _read_text_bytes(member)


def _local_name(element):
    return element.tag.rsplit("}", 1)[-1]


def _docx(archive):
    root = _xml(_zip_member(archive, "word/document.xml"))
    namespace = root.tag.partition("}")[0] + "}"
    if namespace not in {
        "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}",
        "{http://purl.oclc.org/ooxml/wordprocessingml/main}",
    }:
        raise ExtractionError("Invalid Word document namespace")
    body = root.find(namespace + "body")
    if body is None:
        raise ExtractionError("Word document body is missing")
    separators = {namespace + "br": "\n", namespace + "cr": "\n", namespace + "tab": "\t"}
    for index, paragraph in enumerate(body.iter(namespace + "p"), 1):
        text = "".join(
            (item.text or "") if item.tag == namespace + "t" else separators.get(item.tag, "")
            for item in paragraph.iter()
        )
        yield ExtractedSection(text, f"paragraph {index}")


def _odt_paragraph(node, namespace):
    yield node.text or ""
    for child in node:
        if child.tag == namespace + "s":
            count = int(child.get(namespace + "c", "1"))
            if not 1 <= count <= 1000:
                raise ExtractionError("OpenDocument whitespace exceeds the extraction limit")
            yield " " * count
        elif child.tag == namespace + "tab":
            yield "\t"
        elif child.tag == namespace + "line-break":
            yield "\n"
        else:
            yield from _odt_paragraph(child, namespace)
        yield child.tail or ""


def _odt(archive):
    root = _xml(_zip_member(archive, "content.xml"))
    office = "{urn:oasis:names:tc:opendocument:xmlns:office:1.0}"
    namespace = "{urn:oasis:names:tc:opendocument:xmlns:text:1.0}"
    body = root.find(f"{office}body/{office}text")
    if body is None:
        raise ExtractionError("OpenDocument text body is missing")
    paragraphs = (node for node in body.iter() if node.tag in {namespace + "p", namespace + "h"})
    for index, paragraph in enumerate(paragraphs, 1):
        parts = []
        characters = 0
        for part in _odt_paragraph(paragraph, namespace):
            characters += len(part)
            if characters > MAX_TEXT_BYTES:
                raise ExtractionError("OpenDocument paragraph exceeds the extraction limit")
            parts.append(part)
        yield ExtractedSection("".join(parts), f"paragraph {index}")


def _archive_reference(base, reference):
    href = urlsplit(reference)
    resource = unquote(href.path)
    resolved = posixpath.normpath(posixpath.join(str(base.parent), resource))
    if href.scheme or href.netloc or not resource or resolved.startswith(("../", "/")) or resolved == "..":
        raise ExtractionError("EPUB resource is outside the archive")
    return resolved


def _epub(archive):
    container = _xml(_zip_member(archive, "META-INF/container.xml"))
    rootfile = next((node for node in container.iter() if _local_name(node) == "rootfile"), None)
    if rootfile is None or not rootfile.get("full-path"):
        raise ExtractionError("EPUB package document is missing")
    name = _archive_reference(PurePosixPath("container.xml"), rootfile.get("full-path"))
    package = _xml(_zip_member(archive, name))
    manifest = next((node for node in package if _local_name(node) == "manifest"), None)
    spine = next((node for node in package if _local_name(node) == "spine"), None)
    if manifest is None or spine is None or len(spine) > MAX_EPUB_CHAPTERS:
        raise ExtractionError("EPUB reading order is missing or exceeds the extraction limit")
    resources = {node.get("id"): node for node in manifest}
    for index, entry in enumerate(spine, 1):
        resource = resources.get(entry.get("idref"))
        if resource is None or not resource.get("href"):
            raise ExtractionError(f"EPUB spine item {index} is missing its resource")
        if resource.get("media-type") not in {"application/xhtml+xml", "text/html"}:
            raise ExtractionError(f"EPUB spine item {index} is not an HTML document")
        member = _archive_reference(PurePosixPath(name), resource.get("href"))
        yield ExtractedSection(_html(decode_text(_zip_member(archive, member))), f"chapter {index}")


def _eml(data):
    message = BytesParser(policy=policy.default).parsebytes(data)
    if message.defects:
        raise ExtractionError("Malformed email source")
    if subject := message.get("Subject"):
        yield ExtractedSection(str(subject), "subject")
    body = message.get_body(preferencelist=("plain", "html"))
    if body is not None:
        content = body.get_content()
        yield ExtractedSection(_html(content) if body.get_content_type() == "text/html" else content, "body")


def _extract(source, suffix, ocr_language):
    if suffix == ".pdf":
        yield from extract_pdf(source, ocr_language)
        return
    if suffix in {".doc", ".rtf"}:
        header = source.read(16)
        source.seek(0)
        is_rtf = header.startswith(b"{\\rtf")
        if not is_rtf and (suffix != ".doc" or not header.startswith(bytes.fromhex("d0cf11e0a1b11ae1"))):
            raise ExtractionError("The source is not a supported Word or RTF document")
        value = support.run_helper(
            "catdoc", ["-w", "-d", "utf-8", f"/proc/self/fd/{source.fileno()}"], source,
        )
        yield ExtractedSection(decode_text(value), "body")
        return
    if suffix in {".docx", ".odt", ".epub"}:
        with zipfile.ZipFile(source) as archive:
            entries = archive.infolist()
            if (len(entries) > MAX_ARCHIVE_MEMBERS
                    or sum(entry.file_size for entry in entries) > MAX_ARCHIVE_EXPANSION
                    or len(set(archive.namelist())) != len(entries)):
                raise ExtractionError("Document archive exceeds extraction limits or has duplicate members")
            extractor = {".docx": _docx, ".odt": _odt, ".epub": _epub}[suffix]
            yield from extractor(archive)
        return
    data = _read_text_bytes(source)
    if suffix == ".eml":
        yield from _eml(data)
        return
    if suffix == ".xml":
        value = " ".join(item.strip() for item in _xml(data).itertext() if item.strip())
    else:
        value = decode_text(data)
    if not suffix and re.search(r"[\x01-\x08\x0b\x0e-\x1f\x7f]", value):
        raise ExtractionError("Extensionless source contains non-text control characters")
    if suffix in {".csv", ".tsv"}:
        delimiter = "," if suffix == ".csv" else "\t"
        for index, row in enumerate(csv.reader(io.StringIO(value, newline=""), delimiter=delimiter, strict=True), 1):
            yield ExtractedSection("\t".join(row), f"row {index}")
        return
    if suffix == ".json":
        json.loads(value)
    if suffix in {".html", ".htm"}:
        value = _html(value)
    yield ExtractedSection(value, "body")


def extract_document(path: Path, *, ocr_language: str = "eng", check_open_file=None) -> list[ExtractedSection]:
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise ExtractionError(f"Unsupported document format: {suffix or '(no extension)'}")
    language = r"(?:script/)?[a-zA-Z0-9_]+"
    if len(ocr_language) > 80 or not re.fullmatch(rf"{language}(?:\+{language})*", ocr_language):
        raise ExtractionError("Invalid Tesseract language list")
    sections = []
    total_bytes = 0
    try:
        descriptor = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
        with os.fdopen(descriptor, "rb") as source:
            if check_open_file is not None:
                check_open_file(source.fileno())
            metadata = os.fstat(source.fileno())
            if not stat.S_ISREG(metadata.st_mode) or metadata.st_size > MAX_FILE_BYTES:
                raise ExtractionError("The source is not a regular file or exceeds the extraction byte limit")
            for index, section in enumerate(_extract(source, suffix, ocr_language), 1):
                if index > MAX_SECTIONS:
                    raise ExtractionError("The source exceeds the extraction section limit")
                value = section.text.strip()
                if not value:
                    continue
                total_bytes += len(value.encode("utf-8"))
                if total_bytes > MAX_TEXT_BYTES:
                    raise ExtractionError("The extracted text exceeds the extraction byte limit")
                sections.append(ExtractedSection(value, section.locator))
    except ExtractionError:
        raise
    except (OSError, ValueError, LookupError, RecursionError, ET.ParseError, csv.Error,
            zipfile.BadZipFile, RuntimeError) as exc:
        raise ExtractionError(f"Could not extract {suffix} document: {exc}") from exc
    if not sections:
        raise ExtractionError("The document contains no extractable text")
    return sections
