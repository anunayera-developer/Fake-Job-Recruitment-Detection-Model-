from __future__ import annotations

from functools import lru_cache
from io import BytesIO
from pathlib import PurePath

import numpy as np
from PIL import Image, UnidentifiedImageError


MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_PDF_PAGES = 100
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def _validate_size(content: bytes) -> None:
    if not content:
        raise ValueError("The uploaded file is empty.")
    if len(content) > MAX_UPLOAD_BYTES:
        raise ValueError("The uploaded file exceeds the 10 MB limit.")


@lru_cache(maxsize=1)
def _easyocr_reader():
    import easyocr

    return easyocr.Reader(["en"], gpu=False)


def _ocr(image: Image.Image) -> str:
    try:
        import pytesseract

        return pytesseract.image_to_string(image)
    except Exception as tesseract_error:
        try:
            lines = _easyocr_reader().readtext(np.asarray(image), detail=0, paragraph=True)
            return "\n".join(lines)
        except Exception as easyocr_error:
            raise RuntimeError(
                "OCR failed with Tesseract and EasyOCR. Install Tesseract or allow EasyOCR to download its English model weights."
            ) from easyocr_error


def extract_image_text(filename: str, content: bytes) -> str:
    _validate_size(content)
    if PurePath(filename).suffix.lower() not in IMAGE_EXTENSIONS:
        raise ValueError("Supported image types are JPG, JPEG, PNG, and WebP.")
    try:
        image = Image.open(BytesIO(content))
        image.verify()
        image = Image.open(BytesIO(content)).convert("RGB")
    except (UnidentifiedImageError, OSError) as error:
        raise ValueError("The uploaded image is invalid or unreadable.") from error
    return _ocr(image).strip()


def extract_pdf_text(filename: str, content: bytes) -> str:
    _validate_size(content)
    if PurePath(filename).suffix.lower() != ".pdf" or not content.startswith(b"%PDF"):
        raise ValueError("The uploaded file is not a valid PDF.")
    try:
        import fitz
    except ImportError:
        from pypdf import PdfReader

        try:
            reader = PdfReader(BytesIO(content))
        except Exception as error:
            raise ValueError("The uploaded PDF could not be opened.") from error
        if len(reader.pages) > MAX_PDF_PAGES:
            raise ValueError(f"PDFs are limited to {MAX_PDF_PAGES} pages.")
        return "\n".join((page.extract_text() or "").strip() for page in reader.pages if (page.extract_text() or "").strip())

    try:
        document = fitz.open(stream=content, filetype="pdf")
    except Exception as error:
        raise ValueError("The uploaded PDF could not be opened.") from error
    if document.page_count > MAX_PDF_PAGES:
        document.close()
        raise ValueError(f"PDFs are limited to {MAX_PDF_PAGES} pages.")
    pages = []
    try:
        for page in document:
            page_text = page.get_text().strip()
            if len(page_text) < 20:
                pixmap = page.get_pixmap(matrix=fitz.Matrix(1.5, 1.5), alpha=False)
                image = Image.open(BytesIO(pixmap.tobytes("png"))).convert("RGB")
                page_text = _ocr(image).strip()
            pages.append(page_text)
    finally:
        document.close()
    return "\n".join(text for text in pages if text)
