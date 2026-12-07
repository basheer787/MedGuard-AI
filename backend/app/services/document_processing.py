from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import pymupdf
import pytesseract
from PIL import Image, UnidentifiedImageError
from pypdf import PdfReader


MAX_PAGE_TEXT_CHARS = 50_000
MAX_OCR_PAGES = 20
MIN_TEXT_CHARS = 24
Image.MAX_IMAGE_PIXELS = 30_000_000


@dataclass
class ExtractedPage:
    page_number: int
    text: str
    method: str
    warning: str | None = None


class DocumentProcessingError(ValueError):
    pass


def sniff_media_type(path: Path) -> str:
    with path.open("rb") as file:
        header = file.read(16)
    if header.startswith(b"%PDF-"):
        return "application/pdf"
    if header.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if header.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    raise DocumentProcessingError("Unsupported file. Upload a valid PDF, PNG, or JPEG file.")


def _clean_text(value: str) -> str:
    cleaned = "\n".join(line.rstrip() for line in value.replace("\x00", "").splitlines()).strip()
    return cleaned[:MAX_PAGE_TEXT_CHARS]


def _ocr_available() -> bool:
    try:
        pytesseract.get_tesseract_version()
        return True
    except Exception:
        return False


def _ocr_image(image: Image.Image) -> str:
    image.thumbnail((2400, 2400))
    return _clean_text(pytesseract.image_to_string(image, timeout=20))


def _extract_pdf(path: Path, max_pages: int) -> list[ExtractedPage]:
    try:
        reader = PdfReader(str(path), strict=True)
        if reader.is_encrypted:
            raise DocumentProcessingError("Encrypted PDFs are not supported. Export an unencrypted synthetic document.")
        page_count = len(reader.pages)
        if page_count == 0:
            raise DocumentProcessingError("The PDF contains no pages.")
        if page_count > max_pages:
            raise DocumentProcessingError(f"The PDF has {page_count} pages; the current limit is {max_pages}.")
        pages: list[ExtractedPage] = []
        needs_ocr = []
        for number, page in enumerate(reader.pages, 1):
            try:
                text = _clean_text(page.extract_text() or "")
            except Exception:
                text = ""
            pages.append(ExtractedPage(number, text, "pdf_text" if text else "none"))
            if len(text) < MIN_TEXT_CHARS:
                needs_ocr.append(number - 1)
        if needs_ocr and _ocr_available():
            if len(needs_ocr) > MAX_OCR_PAGES:
                for page_index in needs_ocr[MAX_OCR_PAGES:]:
                    pages[page_index].warning = "OCR page limit reached; this page was not OCR processed."
                needs_ocr = needs_ocr[:MAX_OCR_PAGES]
            try:
                with pymupdf.open(path) as pdf:
                    for page_index in needs_ocr:
                        try:
                            pixmap = pdf.load_page(page_index).get_pixmap(matrix=pymupdf.Matrix(1.5, 1.5), alpha=False)
                            image = Image.open(BytesIO(pixmap.tobytes("png")))
                            text = _ocr_image(image)
                            if text:
                                pages[page_index].text = text
                                pages[page_index].method = "ocr"
                            else:
                                pages[page_index].warning = "OCR found no readable text on this page."
                        except Exception as exc:
                            pages[page_index].warning = f"OCR could not process this page: {type(exc).__name__}."
            except Exception:
                for page_index in needs_ocr:
                    pages[page_index].warning = "Scanned page detected; PDF OCR rendering was unavailable."
        elif needs_ocr:
            for page_index in needs_ocr:
                pages[page_index].warning = "Scanned page detected; install the Tesseract OCR engine to extract image text."
        return pages
    except DocumentProcessingError:
        raise
    except Exception as exc:
        raise DocumentProcessingError("Could not read this PDF. It may be damaged or use unsupported encryption.") from exc


def extract_document(path: Path, media_type: str, max_pages: int) -> tuple[list[ExtractedPage], str]:
    if media_type == "application/pdf":
        pages = _extract_pdf(path, max_pages)
    else:
        try:
            with Image.open(path) as source:
                source.verify()
            with Image.open(path) as source:
                if source.width * source.height > Image.MAX_IMAGE_PIXELS:
                    raise DocumentProcessingError("The image dimensions exceed the safe processing limit.")
                source.load()
                if not _ocr_available():
                    pages = [ExtractedPage(1, "", "none", "Image saved; install the Tesseract OCR engine to extract text.")]
                else:
                    text = _ocr_image(source.copy())
                    warning = None if text else "OCR found no readable text in this image."
                    pages = [ExtractedPage(1, text, "ocr", warning)]
        except DocumentProcessingError:
            raise
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
            raise DocumentProcessingError("The uploaded image is damaged or exceeds safe image limits.") from exc
        except Exception as exc:
            raise DocumentProcessingError(f"Image OCR failed ({type(exc).__name__}).") from exc
    if any(page.text for page in pages):
        return pages, "processed"
    return pages, "needs_ocr"
