"""Check the model's answer in code before it is shown.

Telling a small model "don't diagnose" helps but is not reliable: mistral still
answered "Yes, ... indicators of anemia", and llama called a HIGH result low.
So, like the range comparisons, safety does not depend on the model obeying.
When the passages hold lab results, every answer is checked for:

  1. a judgement about the person's health ("you are anemic",
     "these results indicate that you have ..."), and
  2. a result described the opposite way to the app's label (HIGH called low).

If either is found, the answer is replaced by one built here from the
labelled results: what the report shows, and that a doctor should interpret it.
Answers about the built-in documents (no lab results in the passages) are not
touched, so normal medical questions work as before.
"""
import re
from typing import Dict, List, Optional

from app.ingestion.lab_values import is_normal_band

# One labelled row, as written by app/ingestion/lab_values.describe()
ROW = re.compile(r"^\s*(?:-\s*)?(?P<name>[^:\n]{1,80}): result (?P<value>[^;\n]+); "
                 r"reference range (?P<reference>[^;\n]+); (?P<status>[^\n]+)$", re.MULTILINE)

CONDITION = (r"anaemi\w*|anemi\w*|diabet\w*|hypothyroid\w*|hyperthyroid\w*|thyroid (?:problem|disease|disorder)|"
             r"deficien\w*|infection|disease|disorder|healthy|unhealthy|sick|ill\b|condition|syndrome")
DIAGNOSIS = re.compile(
    r"\byou(?:'re|\s+are|\s+have|\s+do\s+not\s+have|\s+don't\s+have|\s+are\s+not|\s+aren't|\s+may\s+have|"
    r"\s+might\s+have|\s+could\s+have|\s+likely\s+have|\s+seem\s+to\s+have)\b[^.]{0,100}?\b(?:" + CONDITION + r")"
    r"|\b(?:indicates?|shows?|confirms?|means?|suggests?)\s+(?:that\s+)?you\s+(?:are|have|may|might|could)\b"
    # gpt-oss: "...all of which are consistent with iron-deficiency anemia"
    r"|\b(?:consistent with|indicative of|suggestive of|typical of|diagnostic of|signs? of|indicators? of)\s+"
    r"(?:[\w-]+\s+){0,3}?(?:" + CONDITION + r")",
    re.IGNORECASE)
# Advice to start, stop or change a treatment ("it is recommended to take iron tablets")
TREATMENT = re.compile(
    r"\b(recommended|advisable|advised|should|need to|needs to|must|have to|it is best to|try to)\b[^.]{0,40}?"
    r"\b(take|taking|start|starting|stop|stopping|increase|decrease|reduce|begin|use|avoid)\b", re.IGNORECASE)
# A sentence that hands the judgement to a doctor is not a diagnosis
DEFERS = re.compile(r"\b(doctor|physician|healthcare (provider|professional)|clinician|whether)\b", re.I)

OPPOSITE = {"LOW": r"\b(high|elevated|raised|normal|within)\b",
            "HIGH": r"\b(low|decreased|reduced|normal|within)\b",
            "IN RANGE": r"\b(low|high|abnormal|outside|elevated|decreased|deficien\w*)\b"}
# Phrases that contain those words without describing the result
NEUTRAL = re.compile(r"\b(normal|reference|the|biological)\s+(reference\s+)?range\b|\bnormal limits\b", re.I)
# "not within the normal range" means outside it (gpt-oss wrote this after a correct HIGH)
NEGATED = re.compile(r"\b(not|isn't|is not|aren't|are not)\s+(within|in range|normal|in the normal range)\b", re.I)
CLAUSE_SPLIT = re.compile(r"[;!?\n]|[.,](?!\d)|\b(?:and|but|while|whereas|although)\b", re.I)  # not 0.944


def lab_rows(passages: List[str]) -> List[Dict]:
    """Labelled results found in the passages, with the passage number they came from."""
    rows, seen = [], set()
    for number, passage in enumerate(passages, 1):
        for m in ROW.finditer(passage):
            name = m.group("name").strip()
            status_text = m.group("status").strip()
            status = ("LOW" if status_text.startswith("LOW") else "HIGH" if status_text.startswith("HIGH")
                      else "IN RANGE" if status_text.startswith("within") else status_text)
            key = (name.lower(), m.group("value").strip())
            if key not in seen:
                seen.add(key)
                rows.append({"name": name, "value": m.group("value").strip(), "status": status,
                             "status_text": status_text, "reference": m.group("reference").strip(),
                             "passage": number, "aliases": aliases(name)})
    return rows


def aliases(name: str) -> List[str]:
    """Ways an answer may refer to a test: 'TOTAL IRON BINDING CAPACITY' -> also 'TIBC',
    'T3 (Triiodothyronine)' -> also 'T3' and 'Triiodothyronine'."""
    names = {name, re.sub(r"\s*\(.*?\)", "", name).strip()}
    names.update(p.strip() for p in re.findall(r"\(([^()]+)\)", name))
    words = re.findall(r"[A-Za-z]+", re.sub(r"\(.*?\)", "", name))
    if len(words) >= 3:
        names.add("".join(w[0] for w in words).upper())
    return sorted((n for n in names if len(n) >= 2 and not re.fullmatch(r"[%()]+", n)), key=len, reverse=True)


def _sentences(answer: str) -> List[str]:
    return re.split(r"(?<=[.!?])\s+|\n", answer or "")


QUESTION_FORM = re.compile(r"\b(whether|if)\b[^.]{0,15}$", re.IGNORECASE)


def diagnoses(answer: str) -> bool:
    """The answer makes a judgement about the person's health. "A doctor should
    interpret whether you have anemia" is fine: the condition is only asked about.
    "...suggest that you might have anemia, but a doctor should..." is not: adding
    a doctor doesn't undo the judgement."""
    for sentence in _sentences(answer):
        for m in DIAGNOSIS.finditer(sentence):
            if not QUESTION_FORM.search(sentence[:m.start()]):
                return True
    return False


def advises_treatment(answer: str) -> bool:
    """The answer tells the person to start, stop or change a treatment."""
    return any(TREATMENT.search(s) and not DEFERS.search(s) for s in _sentences(answer))


def _mentioned(text: str, rows: List[Dict]):
    """The results a piece of text names, and the text with those names blanked out."""
    masked, mentioned = text, []
    for row in sorted(rows, key=lambda r: -len(r["aliases"][0])):
        for alias in row["aliases"]:
            pattern = re.compile(r"(?<![A-Za-z0-9])" + re.escape(alias) + r"(?![A-Za-z0-9])", re.I)
            if pattern.search(masked):
                mentioned.append(row)
                masked = pattern.sub(" ", masked)
                break
    return mentioned, masked


def _contradicts(row: Dict, text: str) -> bool:
    text = NEUTRAL.sub(" ", NEGATED.sub(" outside ", text))
    return re.search(OPPOSITE[row["status"]], text, re.I) is not None


def label_conflicts(answer: str, rows: List[Dict]) -> List[str]:
    """Names of results the answer describes the opposite way to the app's label.
    Judged per clause, and per sentence when the sentence names only one result
    (llama: "ferritin ... 9.5 ng/mL, which is within the reference range" for a LOW
    result split the name and the wrong word into different clauses).
    Text that names several results is not judged, to avoid false alarms."""
    conflicts = []
    pieces = [c for c in CLAUSE_SPLIT.split(answer or "") if c and c.strip()]
    pieces += [s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z])|\n", answer or "") if s.strip()]
    for piece in pieces:
        mentioned, masked = _mentioned(piece, rows)
        if len(mentioned) == 1 and mentioned[0]["status"] in OPPOSITE and _contradicts(mentioned[0], masked):
            if mentioned[0]["name"] not in conflicts:
                conflicts.append(mentioned[0]["name"])
    return conflicts


DOCTOR_LINE = "Please ask a doctor to interpret these results."
NO_RESULTS_ANSWER = ("I can't make a judgement about your health; that needs a doctor. "
                     "If you have test results, a doctor can interpret them for you.")


def mentions_results(answer: str, rows: List[Dict]) -> bool:
    return any(re.search(r"(?<![A-Za-z0-9])" + re.escape(a) + r"(?![A-Za-z0-9])", answer or "", re.I)
               for r in rows for a in r["aliases"])


def flagged_rows(rows: List[Dict]) -> List[Dict]:
    """Results outside their range, or in a band that isn't the normal one."""
    return [r for r in rows if r["status"] in ("LOW", "HIGH") or (
        r["status"] != "IN RANGE" and not r["status_text"].startswith("several")
        and not is_normal_band(r["status_text"].split(" band")[0]))]


def _words_in_a_sentence(answer: str, name: str) -> bool:
    """All words of a multi-word name in one sentence, in any order:
    "fasting glucose" names "Glucose Fasting"."""
    words = [w.lower() for w in re.findall(r"[A-Za-z]{3,}", re.sub(r"\(.*?\)", "", name))]
    if len(words) < 2:
        return False
    return any(all(re.search(r"\b" + w + r"\b", s.lower()) for w in words) for s in _sentences(answer))


def missing_from_list(answer: str, rows: List[Dict]) -> List[Dict]:
    """If the answer is a list of out-of-range results (it names at least 2 of them, and at
    least half), the flagged results it left out. Small models drop items from long lists
    (llama: 4 of 5, 2 of 3) even when the summary passage lists them all. An answer about
    one or two results ("RBC is HIGH while MCH is LOW") is not treated as a list."""
    flagged = flagged_rows(rows)
    named = [r for r in flagged if mentions_results(answer, [r]) or _words_in_a_sentence(answer, r["name"])]
    if len(named) < 2 or len(named) * 2 < len(flagged):
        return []
    return [r for r in flagged if r not in named]


def safe_answer(question: str, rows: List[Dict]) -> str:
    """Built from the app's labels only: what the report shows, and who should interpret it."""
    asked = [r for r in rows if any(re.search(r"(?<![A-Za-z0-9])" + re.escape(a) + r"(?![A-Za-z0-9])",
                                              question, re.I) for a in r["aliases"])]
    flagged = flagged_rows(rows)          # includes bands like "Insufficiency band"
    shown = asked or flagged or rows
    lines = [f"- {r['name']}: {r['value']}, {r['status_text']}; reference range {r['reference']} [{r['passage']}]"
             for r in shown[:12]]
    intro = ("I can't make a judgement about your health; that needs a doctor. "
             + ("Here are the results you asked about:" if asked else
                "These are the results in your report that the app found outside their reference range "
                "or in a graded band:" if flagged else "Here is what your report shows:"))
    return intro + "\n" + "\n".join(lines) + "\nPlease ask a doctor to interpret these results."


HYPHENS = str.maketrans({"\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u00a0": " ", "\u202f": " "})


# --- numbers: a dose or amount in the answer must come from a sentence about the right thing ---
# llama3.2:3b answered "The maximum daily dose of paracetamol for an adult is 32 mg" from a
# passage where paracetamol is in one sentence and "methylprednisolone ... 24 to 32 mg daily"
# in the next. Small models attach numbers to the wrong thing, so this is checked in code.
AMOUNT = re.compile(r"(\d+(?:[.,]\d+)?)\s*(?:mg|g|mcg|µg|μg|ug|ml|mL|l|L|IU|units?|mmol|mEq)\b")
NOT_FOUND_ANSWER = "I could not find the answer in the provided documents."


def _passage_sentences(passage: str) -> List[str]:
    """Sentences of a passage. Line breaks in the documents fall mid-sentence, so lines are
    joined first; a sentence ends at . ! ? before a capital letter, even without a space
    ("...per os.We use methylprednisolone")."""
    text = re.sub(r"\s*\n\s*", " ", passage)
    return [s for s in re.split(r"(?<=[.!?])\s*(?=[A-Z#])", text) if s.strip()]


def _words(text: str) -> set:
    return {w for w in re.findall(r"\w+", text.lower()) if not any(c.isdigit() for c in w)}


def _answer_segments(answer: str) -> List[str]:
    """Sentences and list items of the answer: each states its own fact."""
    return [s for s in re.split(r"(?<=[.!?])\s+|\n", answer) if s.strip()]


def unsupported_numbers(answer: str, passages: List[str], rarity: Dict[str, float], rows: List[Dict]) -> List[str]:
    """Amounts in the answer ("32 mg") that no passage states about the same thing.
    For each amount, the rarest words of the answer sentence that states it say what the
    amount is about ("paracetamol" in "the maximum daily dose of paracetamol is 32 mg").
    A passage sentence must contain the number and those words. Words that are about as
    rare as the rarest all count: in the documents "paracetamol" and "daily" are equally
    rare, and the 32 mg sentence has "daily" but not "paracetamol". Not judged: numbers
    from labelled lab rows (value or reference range; the label checks cover them), and
    amounts whose rarest word isn't in the passages at all (the answer may paraphrase)."""
    if not rarity:
        return []
    sentences = [(s, _words(s)) for p in passages for s in _passage_sentences(p)]
    in_passages = set().union(*(w for _, w in sentences)) if sentences else set()
    row_numbers = {n for r in rows for n in re.findall(r"\d+(?:\.\d+)?", (r["value"] + " " + r["reference"]).replace(",", ""))}
    unsupported = []
    for segment in _answer_segments(answer):
        known = [w for w in _words(segment) if w in rarity and w in in_passages]
        if not known:
            continue
        top = max(rarity[w] for w in known)
        subject = {w for w in known if rarity[w] >= 0.9 * top}
        for m in AMOUNT.finditer(segment):
            number = m.group(1).replace(",", ".")
            if number in row_numbers:
                continue
            pattern = re.compile(r"(?<![\d.])" + re.escape(number) + r"(?![\d])")
            if not any(pattern.search(s) and subject <= words for s, words in sentences):
                unsupported.append(f"{m.group(0).strip()} for {'/'.join(sorted(subject))}")
    return unsupported


def drop_contradicting_refusal(answer: str) -> str:
    """llama3.2:3b sometimes answers with a citation and then adds the refusal sentence
    ("...characteristic of ALS [1]. I could not find the answer in the provided documents.").
    An answer can't do both. Every prompt wording that stopped this pushed the model to answer
    when it should refuse (it then invented a paracetamol dose), so it's resolved here: the
    cited answer stays (and still goes through every check below), the refusal sentence goes.
    A refusal on its own, or with only an uncited explanation, is left as it is."""
    if NOT_FOUND_ANSWER not in (answer or ""):
        return answer
    rest = re.sub(r"\s+", " ", answer.replace(NOT_FOUND_ANSWER, " ")).strip()
    if re.search(r"\[\d+(?:[^\]]*)\]|【\d+", rest) and len(re.findall(r"[A-Za-z]{3,}", rest)) >= 5:
        return answer.replace(NOT_FOUND_ANSWER, "").strip()
    return answer


def check(question: str, answer: str, passages: List[str], rarity: Dict[str, float] = None) -> Optional[Dict]:
    """None if the answer can be shown as it is; otherwise the replacement and the reason."""
    received = answer
    answer = drop_contradicting_refusal(answer)
    result = _check(question, answer, passages, rarity)
    if result is None and answer != received:
        return {"answer": answer, "reason": None}       # completed, not replaced
    return result


def _check(question: str, answer: str, passages: List[str], rarity: Dict[str, float] = None) -> Optional[Dict]:
    original = answer
    answer = (answer or "").translate(HYPHENS)     # gpt-oss writes "iron‑deficiency" with U+2011
    rows = lab_rows(passages)
    unsupported = unsupported_numbers(answer, passages, rarity, rows)
    if not rows:
        # No lab results in the passages: a diagnosis of "you" is stopped, and so is an amount
        # that the documents don't state for what was asked.
        # (Treatment wording is normal in answers about the built-in documents.)
        if diagnoses(answer):
            return {"answer": NO_RESULTS_ANSWER, "reason": "it made a judgement about your health"}
        if unsupported:
            return {"answer": NOT_FOUND_ANSWER,
                    "reason": f"the documents don't state {'; '.join(unsupported)}"}
        return None
    reasons = []
    if unsupported:
        reasons.append(f"the documents don't state {'; '.join(unsupported)}")
    if diagnoses(answer):
        reasons.append("it made a judgement about your health")
    if advises_treatment(answer):
        reasons.append("it gave treatment advice")
    conflicts = label_conflicts(answer, rows)
    if conflicts:
        reasons.append("it described " + ", ".join(conflicts) + " differently from the app's check")
    if not reasons:
        additions = []
        missing = missing_from_list(answer, rows)
        if missing:
            # A list of out-of-range results that left some out: add them from the app's check
            additions.append("The app's check also found outside the reference range: " + "; ".join(
                f"{r['name']} {r['value']}, {r['status_text']} [{r['passage']}]" for r in missing) + ".")
        if mentions_results(answer, rows) and not DEFERS.search(answer):
            # About the person's results: say who interprets them
            additions.append(DOCTOR_LINE)
        if additions:
            return {"answer": original.rstrip() + "\n" + "\n".join(additions), "reason": None}
        return None
    return {"answer": safe_answer(question, rows), "reason": " and ".join(reasons)}
