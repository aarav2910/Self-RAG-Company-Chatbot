"""Tests for doc_parsing.py. Run with: python src/test_doc_parsing.py"""

import sys
import tempfile
import unittest
from pathlib import Path

import pypdfium2 as pdfium
from docx import Document as WordDocument
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))

import doc_parsing  # noqa: E402

DIGITAL_LINES = [
    "Employees receive ten days of paid vacation every year.",
    "Overtime must be approved by the Executive Director in advance.",
    "The normal work week runs from Monday through Friday.",
    "Personal leave days may be used after ninety days of employment.",
    "Sick leave is not paid out when employment ends.",
]


def write_digital_pdf(path: Path) -> Path:
    """Write a one-page PDF with a real text layer."""
    stream = "BT /F1 12 Tf 72 720 Td 18 TL " + " ".join(f"({line}) Tj T*" for line in DIGITAL_LINES) + " ET"
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        "/Resources << /Font << /F1 5 0 R >> >> >>",
        f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    data = b"%PDF-1.4\n"
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(data))
        data += f"{number} 0 obj\n{body}\nendobj\n".encode("latin-1")
    xref = len(data)
    data += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    data += "".join(f"{offset:010d} 00000 n \n" for offset in offsets).encode()
    data += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    path.write_bytes(data)
    return path


def write_scanned_pdf(path: Path) -> Path:
    """Write a one-page PDF that is only a picture of some text."""
    image = Image.new("RGB", (1224, 1584), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=48)
    draw.text((100, 150), "PARKING POLICY", fill="black", font=font)
    draw.text((100, 260), "Visitors must register at reception.", fill="black", font=font)
    image.save(path, "PDF", resolution=144)
    return path


class DocParsingTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.output = self.folder / "parsed"

    def parse(self, path: Path) -> str:
        document = doc_parsing.parse_file(path, self.output)
        self.assertTrue((self.output / f"{path.name}.json").is_file())
        return "\n".join(text for _, text in doc_parsing.page_texts(document))

    def test_digital_pdf_is_parsed_with_ocr_off(self):
        path = write_digital_pdf(self.folder / "digital.pdf")
        self.assertEqual(doc_parsing.classify_pages(path), [False])
        options = doc_parsing._pdf_converter(False).format_to_options
        self.assertFalse(next(v for k, v in options.items() if k.value == "pdf").pipeline_options.do_ocr)
        self.assertIn("paid vacation", self.parse(path))

    def test_scanned_pdf_returns_its_text(self):
        path = write_scanned_pdf(self.folder / "scanned.pdf")
        self.assertEqual(doc_parsing.classify_pages(path), [True])
        self.assertIn("reception", self.parse(path).lower())

    def test_mixed_pdf_keeps_page_numbers(self):
        digital = write_digital_pdf(self.folder / "digital.pdf")
        scanned = write_scanned_pdf(self.folder / "scanned.pdf")
        mixed = pdfium.PdfDocument.new()
        sources = [pdfium.PdfDocument(p) for p in (digital, scanned, digital)]
        for source in sources:
            mixed.import_pages(source)
        path = self.folder / "mixed.pdf"
        mixed.save(path)
        for document in [mixed, *sources]:
            document.close()

        self.assertEqual(doc_parsing.classify_pages(path), [False, True, False])
        pages = dict(doc_parsing.page_texts(doc_parsing.parse_file(path, self.output)))
        self.assertEqual(sorted(pages), [1, 2, 3])
        self.assertIn("paid vacation", pages[1])
        self.assertIn("reception", pages[2].lower())
        self.assertIn("paid vacation", pages[3])

    def test_docx_keeps_headings_and_tables(self):
        word = WordDocument()
        word.add_heading("Leave Policy", level=1)
        table = word.add_table(rows=2, cols=2)
        for (row, column), value in {(0, 0): "Year", (0, 1): "Days", (1, 0): "3", (1, 1): "15"}.items():
            table.cell(row, column).text = value
        path = self.folder / "leave.docx"
        word.save(path)

        text = self.parse(path)
        self.assertRegex(text, r"(?m)^#+ Leave Policy")
        self.assertRegex(text, r"\|\s*Year\s*\|\s*Days\s*\|")
        self.assertRegex(text, r"\|\s*3\s*\|\s*15\s*\|")

    def test_md_keeps_headings(self):
        path = self.folder / "policy.md"
        path.write_text("# Travel\n\n## Meals\n\nMeals are reimbursed.\n", encoding="utf-8")
        text = self.parse(path)
        self.assertRegex(text, r"(?m)^#+ Travel")
        self.assertRegex(text, r"(?m)^#+ Meals")

    def test_txt_keeps_all_text(self):
        path = self.folder / "notes.txt"
        parts = ["First part with a file_name.", "Second part: <tag> & more.", "Third part."]
        path.write_text("\n\n".join(parts), encoding="utf-8")
        text = self.parse(path)
        for part in parts:
            self.assertIn(part, text)

    def test_corrupt_file_does_not_stop_the_folder(self):
        source = self.folder / "docs"
        source.mkdir()
        (source / "broken.pdf").write_bytes(b"this is not a pdf")
        (source / "good.txt").write_text("Still parsed.", encoding="utf-8")

        failed = doc_parsing.parse_path(source, self.output)
        self.assertEqual([p.name for p in failed], ["broken.pdf"])
        self.assertTrue((self.output / "good.txt.json").is_file())


if __name__ == "__main__":
    unittest.main()
