from pathlib import Path
import shutil
import zipfile
import zlib

import pytest

from semantic_engine import semantic_extract as extraction
from semantic_engine import semantic_extract_support as support


def test_structured_text_and_locators(tmp_path):
    source = tmp_path / "data.csv"
    source.write_bytes(b'Name,Notes\r\nAlice,"line one\r\nline two"\r\n')
    sections = extraction.extract_document(source)
    assert [section.locator for section in sections] == ["row 1", "row 2"]
    assert sections[1].text == "Alice\tline one\r\nline two"

    source = tmp_path / "note.txt"
    source.write_bytes("A UTF-16 note".encode("utf-16"))
    assert extraction.extract_document(source)[0].text == "A UTF-16 note"


@pytest.mark.parametrize("name", ["notes.log", "notes.tex", "notes.org", "settings.yaml", "settings.yml",
                                  "settings.ini", "settings.cfg", "README"])
def test_common_plain_text_names(tmp_path, name):
    source = tmp_path / name
    source.write_text("A readable file")
    assert extraction.extract_document(source) == [extraction.ExtractedSection("A readable file", "body")]


def test_extensionless_binary_is_rejected(tmp_path):
    source = tmp_path / "data"
    source.write_bytes(b"\x01not text")
    with pytest.raises(extraction.ExtractionError, match="non-text control characters"):
        extraction.extract_document(source)


def test_rtf_uses_local_word_parser(tmp_path):
    if not shutil.which("catdoc") or not shutil.which("prlimit"):
        pytest.skip("catdoc or prlimit not installed")
    source = tmp_path / "document.rtf"
    source.write_bytes(rb"{\rtf1\ansi\ansicpg1252\deff0{\fonttbl{\f0 Arial;}}\f0\fs24 RTF \u945? caf\u233?.}")
    assert extraction.extract_document(source) == [extraction.ExtractedSection("RTF α café.", "body")]


def test_xml_rejects_doctype_even_when_utf16(tmp_path):
    source = tmp_path / "data.xml"
    source.write_bytes('<!DOCTYPE x [<!ENTITY x "unsafe">]><x>&x;</x>'.encode("utf-16"))
    with pytest.raises(extraction.ExtractionError, match="document type"):
        extraction.extract_document(source)


def test_extracts_only_local_docx_paragraph_content(tmp_path):
    source = tmp_path / "report.docx"
    with zipfile.ZipFile(source, "w") as document:
        document.writestr("word/document.xml", """\
            <w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
              <w:body>
                <w:p><w:r><w:t>First line</w:t><w:br/><w:t>Second line</w:t></w:r></w:p>
                <w:p><w:r><w:t>Last paragraph</w:t></w:r></w:p>
              </w:body>
            </w:document>""")
        document.writestr("../escaped.txt", "Unreferenced archive entry")
    assert extraction.extract_document(source) == [
        extraction.ExtractedSection("First line\nSecond line", "paragraph 1"),
        extraction.ExtractedSection("Last paragraph", "paragraph 2"),
    ]
    assert not (tmp_path.parent / "escaped.txt").exists()


def test_epub_reads_spine_order_and_ignores_html_scripts(tmp_path):
    source = tmp_path / "book.epub"
    with zipfile.ZipFile(source, "w") as book:
        book.writestr("META-INF/container.xml", '<container><rootfile full-path="OPS/book.opf"/></container>')
        book.writestr("OPS/book.opf", """\
            <package><manifest>
              <item id="b" href="second.xhtml" media-type="application/xhtml+xml"/>
              <item id="a" href="first%20chapter.xhtml" media-type="application/xhtml+xml"/>
            </manifest><spine><itemref idref="a"/><itemref idref="b"/></spine></package>""")
        book.writestr("OPS/first chapter.xhtml", "<h1>First chapter</h1><script>ignored()</script>")
        book.writestr("OPS/second.xhtml", "<p>Second <em>chapter</em></p>")
    assert extraction.extract_document(source) == [
        extraction.ExtractedSection("First chapter", "chapter 1"),
        extraction.ExtractedSection("Second chapter", "chapter 2"),
    ]


def test_email_ignores_attachments(tmp_path):
    source = tmp_path / "sample.eml"
    source.write_text("""\
Subject: An update
MIME-Version: 1.0
Content-Type: multipart/mixed; boundary="boundary"

--boundary
Content-Type: text/plain; charset=utf-8

The body content.
--boundary
Content-Type: text/plain; charset=utf-8
Content-Disposition: attachment; filename="attachment.txt"

The attachment content.
--boundary--
""")
    assert extraction.extract_document(source) == [
        extraction.ExtractedSection("An update", "subject"),
        extraction.ExtractedSection("The body content.", "body"),
    ]


def write_pdf(path, *, image=None, page_number=False, two_columns=False):
    def stream(headers, content):
        return f"<< /Length {len(content)} {headers} >>\nstream\n".encode() + content + b"\nendstream"

    resources = b"/Resources << /Font << /F1 7 0 R >> >>"
    second = b""
    second_resources = b""
    if image:
        second = b"q 612 0 0 792 0 0 cm /Scan Do Q"
        second_resources = b"/Resources << /XObject << /Scan 8 0 R >> /Font << /F1 7 0 R >> >>"
        if page_number:
            second += b" BT /F1 12 Tf 300 25 Td (2) Tj ET"
    native = b"BT /F1 18 Tf 72 700 Td (Selectable native text) Tj ET"
    if two_columns:
        # The content stream itself alternates between left and right columns.
        native = b" ".join(
            f"BT /F1 12 Tf {x} {700 - row * 18} Td ({label} column line {row + 1}) Tj ET".encode()
            for row in range(9) for x, label in ((60, "Left"), (330, "Right"))
        )
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Count 2 /Kids [3 0 R 4 0 R] /MediaBox [0 0 612 792] >>",
        b"<< /Type /Page /Parent 2 0 R /Contents 5 0 R " + resources + b" >>",
        b"<< /Type /Page /Parent 2 0 R /Contents 6 0 R " + second_resources + b" >>",
        stream("", native),
        stream("", second),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    if image:
        width, height, pixels = image
        objects.append(stream(
            f"/Type /XObject /Subtype /Image /Width {width} /Height {height} "
            "/ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /FlateDecode",
            zlib.compress(pixels),
        ))
    document = bytearray(b"%PDF-1.4\n")
    offsets = []
    for index, obj in enumerate(objects, 1):
        offsets.append(len(document))
        document.extend(f"{index} 0 obj\n".encode() + obj + b"\nendobj\n")
    xref = len(document)
    document.extend(f"xref\n0 {len(offsets) + 1}\n0000000000 65535 f \n".encode())
    for offset in offsets:
        document.extend(f"{offset:010} 00000 n \n".encode())
    document.extend(f"trailer\n<< /Size {len(offsets) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode())
    path.write_bytes(document)


@pytest.fixture
def poppler():
    for helper in ("pdfinfo", "pdftotext", "pdfimages", "pdftoppm", "prlimit"):
        if not shutil.which(helper):
            pytest.skip(f"{helper} not installed")


def test_pdf_reads_native_text_and_leaves_blank_page_out(tmp_path, poppler):
    source = tmp_path / "native.pdf"
    write_pdf(source)
    assert extraction.extract_document(source) == [
        extraction.ExtractedSection("Selectable native text", "page 1"),
    ]


def test_pdf_reads_native_columns_in_sequence(tmp_path, poppler):
    source = tmp_path / "columns.pdf"
    write_pdf(source, two_columns=True)
    value = extraction.extract_document(source)[0].text
    assert value.index("Left column line 9") < value.index("Right column line 1")


def test_pdf_ocr_routes_scanned_page_and_passes_requested_languages(tmp_path, poppler, monkeypatch):
    source = tmp_path / "mixed.pdf"
    write_pdf(source, image=(64, 64, bytes(64 * 64)))
    real_run = support.run_helper

    def run_helper(name, args, file, **kwargs):
        if name == "tesseract":
            if args == ["--list-langs"]:
                return b"List of available languages (2):\neng\ndeu\n"
            assert kwargs["data"].startswith(b"\x89PNG\r\n\x1a\n")
            assert args[args.index("-l") + 1] == "eng+deu"
            return b"Scanned document page\n"
        if name == "pdftoppm":
            assert args[:4] == ["-f", "2", "-l", "2"]
        return real_run(name, args, file, **kwargs)

    monkeypatch.setattr(support, "run_helper", run_helper)
    assert extraction.extract_document(source, ocr_language="eng+deu") == [
        extraction.ExtractedSection("Selectable native text", "page 1"),
        extraction.ExtractedSection("Scanned document page", "page 2"),
    ]


def test_scanned_pdf_with_installed_ocr(tmp_path, poppler):
    try:
        support.find_helper("tesseract")
    except extraction.ExtractionError:
        pytest.skip("Tesseract not installed")
    image_module = pytest.importorskip("PIL.Image")
    image_draw = pytest.importorskip("PIL.ImageDraw")
    image_font = pytest.importorskip("PIL.ImageFont")
    font_path = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    if not font_path.exists():
        pytest.skip("OCR fixture font not installed")
    image = image_module.new("L", (612, 792), 255)
    draw = image_draw.Draw(image)
    draw.text((65, 95), "This is a scanned page.", font=image_font.truetype(str(font_path), 32), fill=0)
    source = tmp_path / "mixed.pdf"
    write_pdf(source, image=(image.width, image.height, image.tobytes()), page_number=True)
    assert "This is a scanned page." in extraction.extract_document(source)[1].text
    with pytest.raises(extraction.ExtractionError, match="Tesseract language data is unavailable for missinglanguage"):
        extraction.extract_document(source, ocr_language="eng+missinglanguage")
