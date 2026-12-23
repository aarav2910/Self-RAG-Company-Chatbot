"""Parse PDF, DOCX, Markdown and text files into Docling's document format.

Every parsed file is saved as JSON to ``parsed/<file name with extension>.json``.

Digital PDF pages are converted with OCR off and scanned pages with OCR on.
DOCX and Markdown go straight through Docling; text files are read as they are.

Usage:
    python src/doc_parsing.py <file or folder>
"""

import re
import sys
from functools import lru_cache
from itertools import groupby
from pathlib import Path

import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c
from docling_core.types.doc import DocItemLabel, DoclingDocument

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "parsed"
SUPPORTED = {".pdf", ".docx", ".md", ".txt"}

MIN_TEXT_CHARS = 50  # fewer characters than this: the page is scanned
IMAGE_PAGE_TEXT_CHARS = 200  # a mostly-image page needs this many to count as digital


def _is_scanned(page) -> bool:
    textpage = page.get_textpage()
    chars = len(textpage.get_text_range().strip())
    textpage.close()
    if chars < MIN_TEXT_CHARS:
        return True
    if chars >= IMAGE_PAGE_TEXT_CHARS:
        return False

    width, height = page.get_size()
    image_area = 0.0
    for image in page.get_objects(filter=[pdfium_c.FPDF_PAGEOBJ_IMAGE]):
        left, bottom, right, top = image.get_bounds()
        image_area += max(0.0, min(right, width) - max(left, 0.0)) * max(
            0.0, min(top, height) - max(bottom, 0.0)
        )
    return image_area > 0.5 * width * height


def classify_pages(path: Path) -> list[bool]:
    """Return one flag per PDF page: True if the page is scanned."""
    pdf = pdfium.PdfDocument(path)
    try:
        return [_is_scanned(pdf[index]) for index in range(len(pdf))]
    finally:
        pdf.close()


@lru_cache(maxsize=None)
def _pdf_converter(ocr: bool):
    """Build each of the two PDF converters (digital and scanned) once."""
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import OcrMode, PdfPipelineOptions, RapidOcrOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    if ocr:
        options = PdfPipelineOptions(
            do_ocr=True,
            ocr_options=RapidOcrOptions(lang=["en"], mode=OcrMode.FULL_PAGE),
        )
    else:
        options = PdfPipelineOptions(do_ocr=False)
    return DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)}
    )


@lru_cache(maxsize=None)
def _office_converter():
    """Converter for DOCX and Markdown, which need no OCR or AI models."""
    from docling.document_converter import DocumentConverter

    return DocumentConverter()


def _convert(converter, path: Path, **kwargs) -> DoclingDocument:
    from docling.datamodel.base_models import ConversionStatus

    result = converter.convert(path, **kwargs)
    if result.status != ConversionStatus.SUCCESS:
        errors = "; ".join(error.error_message for error in result.errors)
        raise RuntimeError(f"conversion status {result.status.value}. {errors}".strip())
    return result.document


def _parse_pdf(path: Path) -> DoclingDocument:
    flags = classify_pages(path)
    parts = []
    start = 1  # Docling page numbers start at 1
    for scanned, group in groupby(flags):
        end = start + len(list(group)) - 1
        parts.append(_convert(_pdf_converter(scanned), path, page_range=(start, end)))
        start = end + 1

    if not parts:
        raise RuntimeError("the PDF has no pages")
    document = parts[0] if len(parts) == 1 else DoclingDocument.concatenate(parts)

    # concatenate renumbers pages when one is missing, so a short result is unusable
    if len(document.pages) != len(flags):
        raise RuntimeError(f"expected {len(flags)} pages but parsed {len(document.pages)}")
    return document


def _parse_txt(path: Path) -> DoclingDocument:
    document = DoclingDocument(name=path.stem)
    for part in re.split(r"\n\s*\n", path.read_text(encoding="utf-8")):
        if part.strip():
            document.add_text(label=DocItemLabel.TEXT, text=part.strip())
    return document


def parse_file(path: Path, output_dir: Path = DEFAULT_OUTPUT_DIR) -> DoclingDocument:
    """Parse one file, save it as JSON in output_dir and return the document."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        document = _parse_pdf(path)
    elif suffix in {".docx", ".md"}:
        document = _convert(_office_converter(), path)
    elif suffix == ".txt":
        document = _parse_txt(path)
    else:
        raise ValueError(f"Unsupported file type: {suffix}")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    document.save_as_json(output_dir / f"{path.name}.json")
    return document


def page_texts(document: DoclingDocument) -> list[tuple[int, str]]:
    """Return (page number, Markdown) pairs. Formats without pages count as page 1."""
    options = {"escape_underscores": False, "escape_html": False, "image_placeholder": ""}
    if not document.pages:
        return [(1, document.export_to_markdown(**options))]
    return [
        (number, document.export_to_markdown(page_no=number, **options))
        for number in sorted(document.pages)
    ]


def parse_path(target: Path, output_dir: Path = DEFAULT_OUTPUT_DIR) -> list[Path]:
    """Parse a file or every supported file in a folder. Returns the files that failed."""
    target = Path(target)
    if target.is_dir():
        files = sorted(
            p for p in target.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED
        )
    elif target.is_file():
        files = [target]
    else:
        raise FileNotFoundError(f"No such file or folder: {target}")

    failed = []
    for path in files:
        try:
            parse_file(path, output_dir)
            print(f"Parsed: {path.name}")
        except Exception as exc:
            print(f"Failed: {path.name}: {exc}")
            failed.append(path)
    return failed


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python src/doc_parsing.py <file or folder>")
    sys.exit(1 if parse_path(Path(sys.argv[1])) else 0)
