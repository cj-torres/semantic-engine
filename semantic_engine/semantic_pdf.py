"""Extract PDF pages with Poppler and apply Tesseract to scan-like pages."""

import re
import time

from . import semantic_extract_support as support
from .semantic_extract_support import HELPER_TIMEOUT, ExtractedSection, ExtractionError, decode_text


MAX_PDF_PAGES = 512
OCR_TIMEOUT = 120


def _text_signals(text):
    return sum(character.isalnum() for character in text), text.count("\ufffd")


def _scan_like_pages(images, sizes):
    for line in images.splitlines():
        fields = line.split()
        if len(fields) < 14 or fields[2] != b"image":
            continue
        try:
            page, width, height = map(int, (fields[0], fields[3], fields[4]))
            x_ppi, y_ppi = map(float, fields[-4:-2])
            page_width, page_height = sorted(sizes[page])
        except (KeyError, ValueError):
            continue
        if min(width, height) < 32 or min(x_ppi, y_ppi, page_width, page_height) <= 0:
            continue
        image_width, image_height = sorted((72 * width / x_ppi, 72 * height / y_ppi))
        if image_width >= 0.45 * page_width and image_height >= 0.45 * page_height:
            yield page


def _require_ocr_languages(source, languages):
    listed = decode_text(support.run_helper("tesseract", ["--list-langs"], source, limit=64 * 1024))
    installed = {line.strip() for line in listed.splitlines()}
    missing = sorted(set(languages.split("+")) - installed)
    if missing:
        raise ExtractionError(f"Tesseract language data is unavailable for {', '.join(missing)}")


def extract_pdf(source, ocr_language):
    target = f"/proc/self/fd/{source.fileno()}"
    info = support.run_helper("pdfinfo", ["-f", "1", "-l", str(MAX_PDF_PAGES), target], source, limit=128 * 1024)
    pages_match = re.search(rb"^Pages:\s+([0-9]+)\s*$", info, re.MULTILINE)
    if not pages_match or not 1 <= int(pages_match[1]) <= MAX_PDF_PAGES:
        raise ExtractionError("PDF page count is missing or exceeds the extraction limit")
    pages = int(pages_match[1])
    if re.search(rb"^Encrypted:\s+yes\b", info, re.MULTILINE):
        raise ExtractionError("Encrypted PDF sources are unsupported")
    native = decode_text(support.run_helper("pdftotext", ["-enc", "UTF-8", target, "-"], source))
    page_text = native.split("\f")
    if len(page_text) != pages + 1 or page_text[-1].strip():
        raise ExtractionError("PDF native extraction did not account for every page")
    native_signals = {index: _text_signals(value) for index, value in enumerate(page_text[:-1], 1)}
    weak_pages = {index for index, (characters, unknown) in native_signals.items()
                  if characters < 32 or unknown >= 3 and unknown * 4 >= characters}
    scan_pages = set()
    if weak_pages:
        sizes = {
            int(number): (float(width), float(height))
            for number, width, height in re.findall(
                rb"^Page\s+(\d+) size:\s+([\d.]+) x ([\d.]+) pts\b", info, re.MULTILINE,
            )
        }
        images = support.run_helper("pdfimages", ["-list", target], source)
        scan_pages = weak_pages.intersection(_scan_like_pages(images, sizes))

    deadline = time.monotonic() + OCR_TIMEOUT
    ocr_ready = False

    def remaining():
        budget = deadline - time.monotonic()
        if budget <= 0:
            raise ExtractionError("PDF exceeded the document OCR time limit")
        return min(budget, HELPER_TIMEOUT)

    for index, value in enumerate(page_text[:-1], 1):
        if index in scan_pages:
            try:
                if not ocr_ready:
                    _require_ocr_languages(source, ocr_language)
                    ocr_ready = True
                image = support.run_helper(
                    "pdftoppm", ["-f", str(index), "-l", str(index), "-scale-to", "3600",
                                 "-gray", "-png", "-singlefile", target],
                    source, limit=16 * 1024 * 1024, timeout=remaining(),
                )
                candidate = decode_text(support.run_helper(
                    "tesseract", ["stdin", "stdout", "-l", ocr_language, "--psm", "3"],
                    source, data=image, timeout=remaining(),
                ))
                characters, unknown = native_signals[index]
                recovered, ocr_unknown = _text_signals(candidate)
                if recovered > 0 and recovered - 4 * ocr_unknown > characters - 4 * unknown:
                    value = candidate
            except ExtractionError as exc:
                raise ExtractionError(f"PDF page {index} OCR failed for {ocr_language}: {exc}") from exc
        yield ExtractedSection(value, f"page {index}")
