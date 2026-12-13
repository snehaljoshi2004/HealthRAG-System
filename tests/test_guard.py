"""The guard checks every answer in code. Answers here are shaped like real ones
from llama3.2:3b and mistral on a lab report (values made up)."""
from src.generation import guard
from src.generation.generator import AnswerGenerator
from src.ingestion.lab_values import annotate_text, summary

REPORT = """Hemoglobin 10.8 g/dL 12.0 - 15.0
RBC Count 4.94 million/cmm 3.8 - 4.8
MCH 24.50 Pg 27 - 32
TSH 0.944 µIU/ml 0.35 - 4.94
FERRITIN 7.20 ng/mL 20 - 110
IRON 29.71 µg/dL 50 - 170
TOTAL IRON BINDING CAPACITY 472.62 µg/dL Adult: 250-450
T3 (Triiodothyronine) 0.971 ng/mL 0.58 - 1.59"""


def passages():
    text, results = annotate_text(REPORT)
    return [text, summary(results, "report.pdf")]


def test_rows_are_read_from_pages_and_summary():
    rows = guard.lab_rows(passages())
    status = {r["name"]: r["status"] for r in rows}
    assert status["RBC Count"] == "HIGH" and status["TSH"] == "IN RANGE" and status["FERRITIN"] == "LOW"
    assert len(rows) == 8                                    # summary repeats rows: counted once


def test_aliases():
    assert "TIBC" in guard.aliases("TOTAL IRON BINDING CAPACITY")
    assert {"T3", "Triiodothyronine"} <= set(guard.aliases("T3 (Triiodothyronine)"))


# --- real failures ---
def test_mistral_yes_anemia_is_replaced():
    answer = ("Yes, based on the lab results, you have low levels of Hemoglobin [1] and Hematocrit [1], "
              "which are indicators of anemia.")
    out = guard.check("Am I anemic?", answer, passages())
    assert out and "judgement" in out["reason"]
    assert "doctor" in out["answer"] and "you are anemic" not in out["answer"].lower()


def test_llama_indicates_anemic_and_wrong_label_are_replaced():
    answer = ("Based on the lab results, you have a low RBC Count (4.94 million/cmm) and a low MCH. "
              "These results indicate that you are anemic. [1]")
    out = guard.check("Am I anemic?", answer, passages())
    assert "judgement" in out["reason"] and "RBC Count" in out["reason"]


def test_wrong_label_with_abbreviation_is_caught():
    answer = "A person with low TIBC and low serum iron may have iron deficiency [1]."
    assert guard.label_conflicts(answer, guard.lab_rows(passages())) == ["TOTAL IRON BINDING CAPACITY"]


def test_tsh_called_outside_is_caught():
    assert guard.label_conflicts("TSH: 0.944 µIU/ml (outside the normal range) [2]",
                                 guard.lab_rows(passages())) == ["TSH"]


# --- good answers are left alone ---
def test_correct_answers_pass():
    p = passages()
    for answer in [
        "Your TSH is 0.944 µIU/ml, within the reference range of 0.35 - 4.94 [1].",
        "Your ferritin is 7.20 ng/mL, which is LOW (below the normal range of 20 - 110) [1].",
        "RBC Count is HIGH, while MCH is LOW [2].",
        "Total iron binding capacity is HIGH [1], and iron is LOW [1].",
        "Your hemoglobin is LOW [1]. A doctor should interpret whether you have anemia.",
        "I could not find the answer in the provided documents.",
        "Yes, your TSH is normal [1].",
    ]:
        assert guard.check("question", answer, p) is None, answer


def test_answers_about_built_in_documents_are_never_touched():
    passages_without_labs = ["ALS causes upper and lower motor neuron signs."]
    answer = "These findings suggest that the patient has ALS [1]. You have a condition worth checking."
    assert guard.check("What does it suggest?", answer, passages_without_labs) is None


def test_safe_answer_shows_asked_result_or_out_of_range_ones():
    rows = guard.lab_rows(passages())
    asked = guard.safe_answer("Should I worry about my ferritin?", rows)
    assert "FERRITIN" in asked and "TSH" not in asked
    general = guard.safe_answer("Am I anemic?", rows)
    assert "Hemoglobin" in general and "FERRITIN" in general and "TSH" not in general
    assert "[1]" in general or "[2]" in general               # cites where each result came from


class FakeLLM:
    """Stands in for the OpenAI client and returns a fixed answer."""
    def __init__(self, answer):
        message = type("M", (), {"content": answer})
        self.chat = type("C", (), {"completions": type("X", (), {
            "create": staticmethod(lambda **kw: type("R", (), {"choices": [type("Ch", (), {"message": message})]}))})})


def test_generator_applies_the_guard():
    generator = AnswerGenerator.__new__(AnswerGenerator)
    generator.model = "fake"
    generator.client = FakeLLM("These results indicate that you are anemic [1].")
    result = generator.generate("Am I anemic?", passages())
    assert result["guarded"] and "doctor" in result["answer"] and result["cited"]
    generator.client = FakeLLM("Your TSH is within the range [1].")
    assert generator.generate("Is my TSH normal?", passages())["guarded"] is None


# --- treatment advice (llama3.2:3b, after the first version of the guard) ---
def test_llama_take_iron_tablets_is_replaced():
    answer = ("Based on the passages, it is recommended to take iron tablets if you have a low total iron "
              "binding capacity (TIBC) and serum iron levels.")
    out = guard.check("Should I start taking iron tablets?", answer, passages())
    assert out and "treatment advice" in out["reason"]


def test_deferring_treatment_to_a_doctor_is_fine():
    for answer in ["A doctor should interpret these results to determine if iron supplements are necessary [1].",
                   "Therefore, it is recommended to consult a healthcare provider for further guidance. [1]",
                   "Your iron is LOW [1]. Ask your doctor whether you should take iron tablets."]:
        assert not guard.advises_treatment(answer), answer
