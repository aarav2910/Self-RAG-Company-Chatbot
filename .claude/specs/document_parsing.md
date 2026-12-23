# Spec: doc_parsing

## Goal

Convert PDF, Word (`.docx`), Markdown (`.md`) and text (`.txt`) files to JSON
using Docling's document format.

## Requirements

- Digital PDF pages: OCR **off**
- Scanned PDF pages: OCR **on**
- DOCX: parse directly, no OCR
- MD and TXT: parse normally, no OCR or AI models

## Setup

- Python 3.11+
- `pip install "docling[rapidocr]==2.159.1" pypdfium2`

## Files

- `doc_parsing.py`: all the code
- `test_doc_parsing.py`: tests

## How it works

Usage: `python doc_parsing.py <file or folder>`

1. For a PDF, check each page with `pypdfium2`. A page is **scanned** if it has
   under 50 characters of text, or if it is mostly an image with under 200
   characters. Otherwise it is **digital**.
2. Group consecutive pages of the same type.
3. Convert each group with `converter.convert(path, page_range=(start, end))`,
   using page numbers that start at 1.
4. Join the results with `DoclingDocument.concatenate`.
5. For MD, use Docling's `DocumentConverter`, which keeps headings and tables.
6. For TXT, read the file as UTF-8, split it on blank lines, and add each part to
   a `DoclingDocument` with `add_text(label=DocItemLabel.TEXT, text=part)`.
7. Save every result to `parsed/<file name with extension>.json` using `save_as_json`.

Create two PDF converters, once each:

- Digital: `PdfPipelineOptions(do_ocr=False)`
- Scanned: `PdfPipelineOptions(do_ocr=True, ocr_options=RapidOcrOptions(lang=["en"], mode=OcrMode.FULL_PAGE))`

## Errors

- If a file fails, print its name and the error, then continue with the next.
- Treat any status other than `SUCCESS` as a failure.
- After joining, the page count must equal the original. If it does not, fail
  the file, because `concatenate` renumbers pages when one is missing.

## Tests

- [ ] A digital PDF is parsed with OCR off
- [ ] A scanned PDF returns its text
- [ ] A PDF with both keeps the correct page numbers
- [ ] A DOCX keeps its headings and tables
- [ ] An MD file keeps its headings
- [ ] A TXT file keeps all its text
- [ ] One corrupt file does not stop the folder
