"""Lab results: the app, not the LLM, compares each result with its range.
Rows are taken from the real report that exposed the problem, plus other labs' layouts."""
import pytest
from src.ingestion.ingestion import HealthcareDocumentIngestor
from src.ingestion.lab_values import annotate_text, parse_row, summary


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
