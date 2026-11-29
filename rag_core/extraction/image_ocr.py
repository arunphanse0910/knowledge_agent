"""
OCR for standalone images (PNG/JPG) and for scanned PDF pages
(pdf_extractor.py rasterises the page and calls ocr_image on it).

Requires the tesseract-ocr system binary in addition to the pytesseract
python wrapper - see README "System dependencies".
"""
from __future__ import annotations

from typing import Union

import pytesseract
from PIL import Image, ImageOps


def load_image(path_or_image: Union[str, Image.Image]) -> Image.Image:
    if isinstance(path_or_image, Image.Image):
        return path_or_image
    return Image.open(path_or_image)


def _preprocess_for_ocr(image: Image.Image) -> Image.Image:
    """Light preprocessing that measurably helps Tesseract on scanned
    office documents: greyscale + autocontrast. We deliberately avoid
    aggressive binarisation, which can lose faint text on low-quality
    scans more often than it helps."""
    grey = ImageOps.grayscale(image)
    return ImageOps.autocontrast(grey)


def ocr_image(path_or_image: Union[str, Image.Image], lang: str = "eng") -> str:
    image = load_image(path_or_image)
    processed = _preprocess_for_ocr(image)
    try:
        text = pytesseract.image_to_string(processed, lang=lang)
    except pytesseract.TesseractNotFoundError as exc:
        raise RuntimeError(
            "Tesseract OCR engine is not installed on this machine. "
            "Install it with `apt-get install tesseract-ocr` (Linux) or "
            "`brew install tesseract` (macOS) - the pytesseract *python* "
            "package alone is not enough, it just calls the binary."
        ) from exc
    return text.strip()


def ocr_image_with_boxes(path_or_image: Union[str, Image.Image], lang: str = "eng") -> dict:
    """Returns word-level bounding boxes alongside text - this is the
    'bounding box if available' field the blueprint asks each chunk to
    retain (Module 3). Not required for the MVP citation viewer, but
    used by evaluation to sanity-check OCR quality on the sample dataset.
    """
    image = load_image(path_or_image)
    processed = _preprocess_for_ocr(image)
    data = pytesseract.image_to_data(processed, lang=lang, output_type=pytesseract.Output.DICT)
    words = []
    for i, word in enumerate(data["text"]):
        if word.strip():
            words.append({
                "text": word,
                "left": data["left"][i],
                "top": data["top"][i],
                "width": data["width"][i],
                "height": data["height"][i],
                "confidence": data["conf"][i],
            })
    return {"words": words, "full_text": " ".join(w["text"] for w in words)}
