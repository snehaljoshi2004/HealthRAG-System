"""Reading documents: PDF tables in layout mode, and lab results compared with their ranges in code."""
from langchain.schema import Document
import pytest
from app.ingestion.ingestion import HealthcareDocumentIngestor
from app.ingestion.lab_values import annotate_text, parse_row, summary


# ============================================================================
# PDF lab reports: each table row must stay together (name, result, unit, range)
# ============================================================================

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
    # the row is read whole, then labelled by lab_values (see the lab result tests below)
    assert "FERRITIN: result 7.20 ng/mL; reference range 20 - 110; LOW" in docs[0].page_content
    assert docs[0].metadata["source_file"] == "report.pdf"
    assert docs[0].metadata["uploaded"] is True
    assert docs[0].metadata["page"] == 0


def test_empty_pdf_page_gives_no_documents(tmp_path):
    pdf = tmp_path / "blank.pdf"
    make_pdf(pdf, [])
    ingestor = HealthcareDocumentIngestor.__new__(HealthcareDocumentIngestor)
    assert ingestor.load_file(str(pdf)) == []


# ============================================================================
# Lab results: the app, not the LLM, compares each result with its range
# Rows are taken from the real report that exposed the problem, plus other labs' layouts.
# ============================================================================

def status_of(line, following=()):
    text, results = annotate_text("\n".join([line, *following]))
    assert len(results) == 1, f"expected one result in: {line}"
    return results[0]


# --- the report that failed: both LLMs called TSH "outside the range" ---
@pytest.mark.parametrize("line, value, status", [
    ("Hemoglobin 12.1 g/dL 12.0 - 15.0", 12.1, "IN RANGE"),
    ("RBC Count 4.94 million/cmm 3.8 - 4.8", 4.94, "HIGH"),
    ("Hematrocrit 38.50 % 40 - 54", 38.5, "LOW"),
    ("MCHC 31.40 % 31.5 - 34.5", 31.4, "LOW"),
    ("T3 (Triiodothyronine) 0.971 ng/mL 0.58 - 1.59", 0.971, "IN RANGE"),
    ("TSH 0.944 µIU/ml 0.35 - 4.94", 0.944, "IN RANGE"),
    ("FERRITIN 7.20 ng/mL 20 - 110", 7.2, "LOW"),
    ("VITAMIN B12 269.30 pg/mL 174 - 878", 269.3, "IN RANGE"),
    ("IRON 29.71 µg/dL 50 - 170", 29.71, "LOW"),
    ("UNSATURATED IRON BINDING 442.91 µg/dL Adult: 250-450", 442.91, "IN RANGE"),
    ("TOTAL IRON BINDING CAPACITY 472.62 µg/dL Adult: 250-450", 472.62, "HIGH"),
    ("Platelet Count 362000 /cmm 150000 - 450000", 362000, "IN RANGE"),
])
def test_report_rows(line, value, status):
    r = status_of(line)
    assert r["value"] == value and r["status"] == status


def test_graded_bands_over_several_lines():
    r = status_of("25 OH Chelecalciferol (D2 + D3) 12.61 ng/mL Deficiency : <10",
                  ["ECLIA (abbott Alinity) Insufficiency : 10 - 30",
                   "Sufficiency : 30 - 100", "Toxicity : >100"])
    assert r["value"] == 12.61 and r["status"] == "INSUFFICIENCY"


# --- other labs' layouts ---
@pytest.mark.parametrize("line, value, unit, status", [
    ("Creatinine 1.42 H mg/dL 0.60-1.20", 1.42, "mg/dL", "HIGH"),            # lab flag between
    ("Sodium 141 mmol/L 136 to 145", 141, "mmol/L", "IN RANGE"),             # "to"
    ("Glucose Fasting 70 - 100 mg/dL 126", 126, "", "HIGH"),                 # range before result
    ("LDL Cholesterol 162 mg/dL < 100", 162, "mg/dL", "HIGH"),               # upper limit only
    ("HDL Cholesterol 38 mg/dL > 40", 38, "mg/dL", "LOW"),                   # lower limit only
    ("SGPT (ALT) 56 U/L Up to 40", 56, "U/L", "HIGH"),                       # "up to"
    ("Platelet Count | 1,50,000 | /cumm | 1,50,000 - 4,50,000", 150000, "/cumm", "IN RANGE"),
    ("HbA1c 5.4 % 4.0 - 5.6", 5.4, "%", "IN RANGE"),                         # digits in the name
])
def test_other_layouts(line, value, unit, status):
    r = status_of(line)
    assert (r["value"], r["unit"], r["status"]) == (value, unit, status)


def test_several_ranges_are_not_guessed():
    r = status_of("Haemoglobin 12.5 g/dL Male: 13.0-17.0 Female: 12.0-15.0")
    assert r["status"] == "CHECK"


@pytest.mark.parametrize("line", [
    "Lab No : 0726102642 Reg. Date : 05-Jul-2026 11:10 AM",
    "Report Date : 05-07-2026 11:19 AM",
    "First triemester 0.24 - 2.00",                                   # a range but no result
    "Parameter Result Unit Biological Ref. Interval",
    "which should be followed up after 4 weeks & If TSH is > 10",     # part of a sentence
    "If TSH is between 5.0 to 10.0 & free T4 & free T3 level are normal then it is considered as "
    "subclinical hypothyroidism which should be followed up after 4 weeks",
    "Page 1 of 5",
])
def test_lines_that_are_not_results(line):
    assert parse_row(line) is None


def test_annotated_row_and_summary():
    text, results = annotate_text("FERRITIN 7.20 ng/mL 20 - 110\nTSH 0.944 µIU/ml 0.35 - 4.94\n"
                                  "IRON 29.71 µg/dL 50 - 170\nSome other text")
    assert "FERRITIN: result 7.20 ng/mL; reference range 20 - 110; LOW (below the range)" in text
    assert "Some other text" in text
    s = summary(results, "report.pdf")
    outside = s.split("Results outside the reference range:")[1].split("Results within")[0]
    assert "FERRITIN" in outside and "IRON" in outside and "TSH" not in outside


def test_documents_that_are_not_lab_reports_are_unchanged(tmp_path):
    path = tmp_path / "note.md"
    note = "Hypertension is high blood pressure.\nNormal is below 120/80 mmHg."
    path.write_text(note, encoding="utf-8")
    ingestor = HealthcareDocumentIngestor.__new__(HealthcareDocumentIngestor)
    docs = ingestor.load_file(str(path))
    assert len(docs) == 1 and docs[0].page_content == note


def test_upload_gets_summary_passage(tmp_path):
    path = tmp_path / "labs.txt"
    path.write_text("FERRITIN 7.20 ng/mL 20 - 110\nTSH 0.944 µIU/ml 0.35 - 4.94\n"
                    "IRON 29.71 µg/dL 50 - 170\n", encoding="utf-8")
    ingestor = HealthcareDocumentIngestor.__new__(HealthcareDocumentIngestor)
    docs = ingestor.load_file(str(path), display_name="labs.txt", uploaded=True)
    assert len(docs) == 2
    assert docs[1].metadata["lab_summary"] is True
    assert docs[1].metadata["source_file"] == "labs.txt" and docs[1].metadata["uploaded"] is True


# ============================================================================
# Duplicate chunks are removed at ingestion, even with different headings
# ============================================================================

def test_duplicates_with_different_headings_are_removed():
    chunks = [
        Document(page_content="# ALS\n\n## Page nan\n\nSame body text.", metadata={"source_file": "a.md"}),
        Document(page_content="# ALS\n\n## Section\n\nSame   body text.", metadata={"source_file": "b.md"}),
        Document(page_content="Different text.", metadata={"source_file": "c.md"}),
    ]
    unique = HealthcareDocumentIngestor.remove_duplicate_chunks(chunks)
    assert [c.metadata["source_file"] for c in unique] == ["a.md", "c.md"]


def test_different_chunks_are_kept():
    chunks = [Document(page_content=t) for t in ["one", "two", "three"]]
    assert len(HealthcareDocumentIngestor.remove_duplicate_chunks(chunks)) == 3


# ---------- Rows with more than one number that could be the result ----------

@pytest.mark.parametrize("line,values", [
    ("Hemoglobin 10.8 13.1 12.0 - 15.0", "10.8 and 13.1"),
    ("Hemoglobin 10.8 g/dL 13.1 12.0 - 15.0", "10.8 and 13.1 g/dL"),
    ("Hemoglobin 10.8 L 13.1 g/dL 12.0 - 15.0", "10.8 and 13.1 g/dL"),
    ("Hemoglobin 12.0 - 15.0 10.8 13.1", "10.8 and 13.1"),
    ("Platelets 120000 150000 180000 150000 - 450000", "120000 and 150000 and 180000")])
def test_previous_result_column_is_not_guessed(line, values):
    # The last number was taken: a LOW hemoglobin was called within the range (Dec 16)
    text, results = annotate_text(line)
    assert results[0]["status"] == "VALUES"
    assert f"result {values}; " in text and text.endswith("several values in this row, not compared")


def test_report_with_previous_results_is_still_protected():
    from app.generation import guard
    text, results = annotate_text("Hemoglobin 10.8 13.1 12.0 - 15.0\nMCV 72 75 76 - 96\nTSH 2.1 2.4 0.3 - 4.2")
    passages = [text, summary(results, "report.pdf")]
    rows = guard.lab_rows(passages)
    assert len(rows) == 3 and guard.flagged_rows(rows) == []
    checked = guard.check("Am I anemic?", "Yes, you have anemia [1].", passages)
    assert "you have anemia" not in checked["answer"] and "10.8 and 13.1" in checked["answer"]


@pytest.mark.parametrize("line,name,value,status", [
    ("CA 125 20 U/mL < 35", "CA 125", "20", "IN RANGE"),
    ("CA 125 < 35 20 U/mL", "CA 125", "20", "IN RANGE"),            # was read as 125, HIGH
    ("Vitamin B 12 180 pg/mL 211 - 911", "Vitamin B 12", "180", "LOW"),
    ("Vitamin B 12 211 - 911 350 pg/mL", "Vitamin B 12", "350", "IN RANGE"),
    ("Vitamin D 25 OH 18 ng/mL 30 - 100", "Vitamin D 25 OH", "18", "LOW"),
    ("Free T 4 0.71 ng/dL 0.93 - 1.70", "Free T 4", "0.71", "LOW"),
    ("T 4 6.1 ug/dL 5.1 - 14.1", "T 4", "6.1", "IN RANGE"),
    ("Hemoglobin 10.8 12.0 - 15.0 13.1", "Hemoglobin", "10.8", "LOW")])
def test_number_in_the_test_name_is_not_the_result(line, name, value, status):
    result = annotate_text(line)[1][0]
    assert (result["name"], result["value_text"], result["status"]) == (name, value, status)


# ---------- Labels, decimal commas and sentences that were misread (Dec 16) ----------

@pytest.mark.parametrize("value,status,flagged", [
    ("5.2", "NON-DIABETIC", False), ("6.0", "PRE-DIABETIC", True), ("7.1", "DIABETIC", True)])
@pytest.mark.parametrize("split", [False, True])
def test_hba1c_bands(value, status, flagged, split):
    # "Non-Diabetic" was read as "Diabetic": a healthy HbA1c was called diabetic
    from app.generation import guard
    bands = "Non-Diabetic: < 5.7 Pre-Diabetic: 5.7 - 6.4 Diabetic: > 6.4"
    if split:
        bands = bands.replace(" Pre", "\nPre").replace(" Diabetic", "\nDiabetic")
    text, results = annotate_text(f"HbA1c {value} % {bands}")
    assert results[0]["status"] == status
    assert bool(guard.flagged_rows(guard.lab_rows([text]))) is flagged
    report = summary(results * 3, "r.pdf")
    assert ("outside the reference range: none" in report) is not flagged


@pytest.mark.parametrize("line,status", [
    ("Glucose 85 mg/dL Fasting: 70 - 100", "IN RANGE"),             # was listed as outside its range
    ("Glucose 130 mg/dL Fasting: 70 - 100", "HIGH"),
    ("Hemoglobin 13.5 g/dL Range: 12.0 - 15.0", "IN RANGE"),
    ("Hemoglobin 10.5 g/dL Reference Range: 12.0 - 15.0", "LOW"),
    ("Vitamin D 18 ng/mL Sufficiency: 30 - 100", "LOW"),
    ("Vitamin D 18 ng/mL Deficiency: < 10", "CHECK"),               # no normal range given
    ("Progesterone 12 ng/mL Follicular: 0.1 - 0.9 Luteal: 1.8 - 23.9", "CHECK"),
    ("CRP 0.5 mg/L Low risk: < 1.0 High risk: > 3.0", "LOW RISK")])
def test_what_a_label_means(line, status):
    result = annotate_text(line)[1][0]
    assert result["status"] == status and result["lab_flag"] == ""


@pytest.mark.parametrize("line,value,status", [
    ("Hemoglobin 10,8 g/dL 12,0 - 15,0", 10.8, "LOW"),              # was read as 108
    ("Potassium 5,6 mmol/L 3,5 - 5,10", 5.6, "HIGH"),               # was called within the range
    ("TSH 1,234 mIU/L 0,35 - 4,94", 1.234, "IN RANGE"),
    ("WBC 7,200 /cumm 4,000 - 11,000", 7200, "IN RANGE"),
    ("Platelets 1,20,000 /cumm 1,50,000 - 4,50,000", 120000, "LOW"),
    ("1,25 OH Vitamin D 45 pg/mL 18 - 72", 45, "IN RANGE"),
    ("HbA1c 5.9% 4.0 - 5.6", 5.9, "HIGH"), ("Hemoglobin 10.8g/dL 12.0 - 15.0", 10.8, "LOW")])
def test_commas_and_glued_units(line, value, status):
    result = annotate_text(line)[1][0]
    assert (result["value"], result["status"]) == (value, status)


@pytest.mark.parametrize("line", [
    "Take 2 tablets 3 - 4 times daily", "Sample 12 - 15 Dec 2026", "Visit 3 on 12 - 14 weeks",
    "2. pp. 1970 - 1974: Chapter 62 Aortic Regurgitation", "Hemoglobin 13 g/dL 15.0 - 12.0"])
def test_lines_that_are_not_results_stay_as_they_are(line):
    assert annotate_text(line) == (line, [])


def test_html_lists_and_definitions_stay_apart():
    html = "<dl><dt>Dose</dt><dd>5 mg</dd></dl><pre>x</pre><blockquote>q</blockquote>"
    assert HealthcareDocumentIngestor.html_to_text(html) == "Dose\n5 mg\nx\nq"


def test_thousands_of_random_rows_get_the_right_label():
    """Random names, units, ranges, flags and layouts. The right answer is known because the test
    makes the row. This found mistakes that hand-written examples had missed (Dec 16)."""
    import random
    rnd = random.Random(1)
    names = ["Hemoglobin", "T3 (Triiodothyronine)", "Vitamin B12", "Vitamin B 12", "25 OH Vitamin D", "CA 125",
             "Interleukin 6", "Urine: Creatinine", "Serum Sodium (Na+)", "Glucose, Fasting", "Non-HDL Cholesterol", "pH"]
    units = ["g/dL", "%", "mg %", "/cumm", "fL", "µIU/mL", "10^3/uL", "mm/1st hr", "mL/min/1.73m2", "ratio", "Seconds", ""]
    for _ in range(3000):
        digits = rnd.choice([0, 1, 2])
        low = round(rnd.uniform(1, 90), digits)
        high = round(low + rnd.uniform(2, 90), digits)
        value = round(rnd.choice([rnd.uniform(low, high), low, high, high + rnd.uniform(1, 50), low * rnd.random()]), digits)
        comma = digits and rnd.random() < 0.2
        def show(x):
            return f"{x:.{digits}f}".replace(".", "," if comma else ".")
        kind = rnd.choice(["between", "between", "upper", "lower"])
        if kind == "between":
            reference = rnd.choice(["{} - {}", "{}-{}", "{} – {}", "{} to {}", "({} - {})", "[{}-{}]"]).format(show(low), show(high))
            status = "LOW" if value < low else "HIGH" if value > high else "IN RANGE"
        elif kind == "upper":
            reference, status = f"Up to {show(high)}", "HIGH" if value > high else "IN RANGE"
        else:
            reference, status = f"> {show(low)}", "IN RANGE" if value > low else "LOW"
        name, unit = rnd.choice(names), rnd.choice(units)
        label = rnd.choice(["", "", "Adult: ", "Reference Range: ", "Normal Range : ", "Fasting: "])
        line = rnd.choice([f"{name} {show(value)} {unit} {label}{reference}", f"{name} {reference} {show(value)} {unit}",
                           f"{name} | {show(value)} | {unit} | {reference}", f"{name} : {show(value)} {reference} {unit}"])
        results = annotate_text(line)[1]
        assert len(results) == 1 and (results[0]["value"], results[0]["status"]) == (value, status), line


def test_decimal_commas_are_recognised_from_the_rest_of_the_report():
    results = annotate_text("Hemoglobin 10,8 g/dL 12,0 - 15,0\nTSH 1,234 mIU/L 0,350 - 4,940")[1]
    assert [r["value"] for r in results] == [10.8, 1.234]


# ============================================================================
# Only text goes into the index (Dec 16): 417 of its 479 chunks were pieces of pictures
# ============================================================================

def picture(length):
    import base64
    import random
    return base64.b64encode(random.Random(5).randbytes(length) if hasattr(random.Random, "randbytes")
                            else bytes(random.Random(5).randrange(256) for _ in range(length))).decode()


@pytest.mark.parametrize("text", [
    "Before.\n\n{}\n\nAfter.", "Before.\n\n![scan](data:image/png;base64,{})\n\nAfter.",
    "Before.\n\ndata:image/jpeg;base64,{}\n\nAfter.", "Before.\n\n## Page 17\n\n{}\n\n## Page 18\n\nAfter."])
def test_pictures_are_removed_and_the_text_around_them_is_kept(text):
    cleaned = HealthcareDocumentIngestor.clean_text(text.format(picture(3000)))
    assert cleaned.split() in (["Before.", "After."], ["Before.", "##", "Page", "18", "After."])


def test_picture_split_over_many_lines_is_removed():
    letters = picture(3000)
    lines = "\n".join(letters[i:i + 76] for i in range(0, len(letters), 76))
    assert HealthcareDocumentIngestor.clean_text(f"Before.\n\n{lines}\n\nAfter.").split() == ["Before.", "After."]


@pytest.mark.parametrize("text", [
    "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ" * 20, "ATGCGTACGTTAGC" * 60, "-" * 500, "=" * 300,
    "https://example.org/a/" + "Ab1/" * 80, "## Empty heading\n\n## Page 2\n\nText", "| a | b |\n|---|---|\n" * 30,
    "HbA1c 5.4 % 4.0 - 5.6\n" * 40, "pneumonoultramicroscopicsilicovolcanoconiosis " * 20, "9f86d081884c7d65" * 20])
def test_unusual_text_is_kept(text):
    assert HealthcareDocumentIngestor.clean_text(text) == text


def test_split_marks_inside_words_are_removed():
    assert HealthcareDocumentIngestor.clean_text("Svetov_xFFFE_ne in področ\u00adno, konec\u00ad\nvrstice") == \
        "Svetovne in področno, konecvrstice"


def test_built_in_documents_hold_only_text():
    import re
    from app.paths import RAW_DIR
    documents = HealthcareDocumentIngestor.__new__(HealthcareDocumentIngestor).load_markdown_files(str(RAW_DIR))
    assert len(documents) == 55
    for doc in documents:
        assert doc.page_content.strip() and "_xFFFE_" not in doc.page_content
        assert max(map(len, re.findall(r"\S+", doc.page_content))) < 200, doc.metadata["source_file"]


def test_upload_with_only_a_picture_has_no_text(tmp_path):
    path = tmp_path / "scan.md"
    path.write_text(picture(3000), encoding="utf-8")
    assert HealthcareDocumentIngestor.__new__(HealthcareDocumentIngestor).load_file(str(path)) == []


@pytest.mark.parametrize("part", ["![a](data:", "![", "data:a/b;", "aA1", "## x\n", "_xFFFE_"])
def test_cleaning_stays_fast_on_hostile_text(part):
    import time
    start = time.perf_counter()
    HealthcareDocumentIngestor.clean_text(part * 20000)
    assert time.perf_counter() - start < 2        # two of these took up to a minute


def test_summary_lists_the_names_people_use():
    # "What is my vitamin D level?" found nothing: the report says "25 OH Cholecalciferol"
    text = ("25 OH Cholecalciferol (D2 + D3) 18.4 ng/mL 30 - 100\nTIBC 480 ug/dL 250 - 450\nSGPT 64 U/L Up to 40\n"
            "Ferritin 9.5 ng/mL 20 - 110")
    report = summary(annotate_text(text)[1], "r.pdf")
    names = report.splitlines()[-1]
    assert "= vitamin D;" in names and "TIBC = total iron binding capacity" in names and "SGPT = ALT" in names
    assert "Ferritin" not in names


def test_guard_knows_those_names_too():
    from app.generation import guard
    passage = annotate_text("25 OH Cholecalciferol (D2 + D3) 18.4 ng/mL 30 - 100")[0]
    checked = guard.check("What is my vitamin D?", "Your vitamin D is normal [1].", [passage])
    assert "differently" in checked["reason"]
