"""PDF lab reports: each table row must stay together (name, result, unit, range)."""
from src.ingestion.ingestion import HealthcareDocumentIngestor


def make_pdf(path, texts):
    """Write a one-page PDF. texts = [(x, y, text)], drawn in the order given."""
    stream = "".join(f"BT /F1 10 Tf 1 0 0 1 {x} {y} Tm ({t}) Tj ET\n" for x, y, t in texts).encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"endstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out, offsets = b"%PDF-1.4\n", []
    for i, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{o:010d} 00000 n \n".encode() for o in offsets)
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF".encode()
    path.write_bytes(out)


# Drawn like the real report: values first, names later, column headings last
REPORT = [
    (300, 700, "7.20"), (360, 700, "ng/mL"), (430, 700, "20 - 110"),
    (300, 680, "29.71"), (360, 680, "ug/dL"), (430, 680, "50 - 170"),
    (50, 700, "FERRITIN"), (50, 680, "IRON"),
    (50, 740, "Parameter"), (300, 740, "Result"), (360, 740, "Unit"), (430, 740, "Biological Ref. Interval"),
]


def test_row_stays_on_one_line(tmp_path):
    pdf = tmp_path / "report.pdf"
    make_pdf(pdf, REPORT)
    docs = HealthcareDocumentIngestor.read_pdf(str(pdf))
    lines = docs[0].page_content.splitlines()
    assert "FERRITIN 7.20 ng/mL 20 - 110" in lines
    assert "IRON 29.71 ug/dL 50 - 170" in lines


def test_column_headings_come_first(tmp_path):
    pdf = tmp_path / "report.pdf"
    make_pdf(pdf, REPORT)
    lines = HealthcareDocumentIngestor.read_pdf(str(pdf))[0].page_content.splitlines()
    assert lines[0] == "Parameter Result Unit Biological Ref. Interval"


def test_upload_uses_layout_and_keeps_metadata(tmp_path):
    pdf = tmp_path / "report.pdf"
    make_pdf(pdf, REPORT)
    ingestor = HealthcareDocumentIngestor.__new__(HealthcareDocumentIngestor)
    docs = ingestor.load_file(str(pdf), display_name="report.pdf", uploaded=True)
    # the row is read whole, then labelled by lab_values (see test_lab_values.py)
    assert "FERRITIN: result 7.20 ng/mL; reference range 20 - 110; LOW" in docs[0].page_content
    assert docs[0].metadata["source_file"] == "report.pdf"
    assert docs[0].metadata["uploaded"] is True
    assert docs[0].metadata["page"] == 0


def test_empty_pdf_page_gives_no_documents(tmp_path):
    pdf = tmp_path / "blank.pdf"
    make_pdf(pdf, [])
    ingestor = HealthcareDocumentIngestor.__new__(HealthcareDocumentIngestor)
    assert ingestor.load_file(str(pdf)) == []
