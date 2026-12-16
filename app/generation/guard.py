"""Check the model's answer in code before it is shown.

Telling a small model "don't diagnose" helps but is not reliable: mistral still
answered "Yes, ... indicators of anemia", and llama called a HIGH result low.
So, like the range comparisons, safety does not depend on the model obeying.
An answer about the person (they ask about themselves, or the answer is built on their lab
results) is checked for:

  1. a judgement about their health ("you are anemic", "your results suggest anemia"),
  2. advice to start, stop or change a treatment, and
  3. a result described the opposite way to the app's label (HIGH called low).

If one is found, the answer is replaced by one built here from the labelled results: what
the report shows, and that a doctor should interpret it. General medical questions ("What
does a positive Babinski sign suggest?") are not judged this way, even if a lab report
happens to be among the passages: "it is a sign of motor neuron disease" is the right
answer there. The patterns are for English answers.
"""
import re
from typing import Dict, List, Optional

from app.ingestion.lab_values import common_names, is_normal_band

# One labelled row, as written by app/ingestion/lab_values.describe()
ROW = re.compile(r"^\s*(?:-\s*)?(?P<name>[^:\n]{1,80}): result (?P<value>[^;\n]+); "
                 r"reference range (?P<reference>[^;\n]+); (?P<status>[^\n]+)$", re.MULTILINE)

# Who the question is about. "Tell me about diabetes" is not about the person.
PERSONAL = re.compile(r"\b(?:i|i['’]m|i['’]ve|my|mine|myself)\b"
                      r"|(?<!tell )(?<!give )(?<!show )(?<!help )(?<!teach )(?<!remind )(?<! to )\bme\b", re.I)

# The person asks about themselves, so their own results belong in the answer. "How do I treat
# ...?" asks how something is done, and "tell me about ..." is a general question.
OWN_RESULTS = re.compile(r"\b(?:my|mine)\b|(?<!how )(?<!what )(?<!when )(?<!where )"
                         r"\b(?:am|was|do|did|have|should|can|could|may) i\b|\bi(?:['’]m| am| have|['’]ve)\b", re.I)

# General words for conditions, and the endings most disease names have (arthritis, cirrhosis)
CONDITION = (r"(?:anaemi\w*|anemi\w*|diabet\w*|prediabet\w*|thyroid (?:problem|disease|disorder)|deficien\w*|infection\w*|"
             r"diseases?|disorders?|healthy|unhealthy|sick|ill|conditions?|syndrome|cancer|tumou?r|"
             r"(?:kidney|liver|heart|renal|organ)s?\s+(?:failure|problem|damage)|failing|"
             r"hyp(?:er|o)(?:tensi|thyroid|glyc|lipid|chol|kal|natr|calc)\w*|"
             r"(?!diagnosis|prognosis)\w{3,}(?:itis|osis|emia|aemia|opathy))\b")
_YOU_ARE = (r"\byou(?:['’](?:re|ve)\b|\s+(?:(?!need|should|want|ask|see|consult|if\b)[\w'’]+\s+){0,3}?"
            r"(?:are|aren['’]t|be|have|haven['’]t|seem|appear|look|suffer|suffering)\b)")
# About the person directly: "you (probably) have ... anemia", "Yes, you are", "your blood is healthy"
ABOUT_YOU = re.compile(
    _YOU_ARE + r"[^.]{0,100}?\b" + CONDITION +
    r"|\b(?:yes|no),?\s+you(?:['’]re)?\s+(?:are|do|have|aren['’]t|don['’]t|haven['’]t)(?:\s+not)?\s*(?:[.,!\[]|$)"
    r"|\byes\b[^.]{0,60}\b" + CONDITION +
    r"|\byour\b[^.]{0,60}\b(?:is|are)\s+(?:\w+\s+)?(?:healthy|unhealthy|failing|diseased)\b", re.I)
# About the results: "these results are consistent with iron-deficiency anemia" (gpt-oss)
RESULTS_MEAN = re.compile(
    r"\b(?:indicat\w+|suggest\w*|shows?|showing|confirm\w*|means?|meaning|reveal\w*|reflect\w*|points?\s+to(?:wards?)?|"
    r"consistent with|typical of|diagnostic of|signs? of|symptoms? of|due to|caused by)\s+"
    r"(?:[\w'’-]+\s+){0,5}?" + CONDITION +
    r"|\b(?:indicates?|shows?|confirms?|means?|suggests?)\s+(?:that\s+)?you\s+(?:are|have|may|might|could)\b"
    # a verdict by way of a textbook: "131 is not high enough to meet the criteria for diabetes"
    r"|\b(?:high|low|elevated)\s+enough\b"
    r"|\b(?:meet|meets|met|meeting|fulfil\w*|satisf\w+|qualif\w+)\b[^.]{0,40}\b(?:criteri\w+|thresholds?|cut-?offs?|definition|diagnosis)\b", re.I)
# The judgement is only asked about or left open: "ask a doctor whether you have anemia",
# "I cannot say that you have anemia"
LEFT_OPEN = re.compile(r"\b(?:whether|if)\b[^.]{0,15}$|\b(?:cannot|can['’]t|can not|unable to|(?:im|not )possible to|not able to|"
                       r"do(?:es)? not (?:say|state|tell|mention))\b[^.]{0,40}$", re.I)

_TREAT = r"(?:take|taking|start|starting|stop|stopping|increase|increasing|decrease|decreasing|reduce|reducing|begin|beginning|use|using|avoid|avoiding)"
_REMEDY = r"(?:supplement|tablet|pill|capsule|medicine|medication|treatment|therapy|drug|statin|insulin|iron|vitamin|antibiotic)\w*"
# Advice to start, stop or change a treatment ("it is recommended to take iron tablets")
TREATMENT = re.compile(
    r"\b(?:recommended|advisable|advised|should|need to|needs to|must|have to|(?:it is |it's )?best to|try to|good(?: idea)? to|consider)\b"
    r"[^.]{0,40}?\b" + _TREAT + r"\b"
    r"|\b(?:recommend|suggest|advise)\b[^.]{0,40}?\b(?:" + _TREAT + r"\b|" + _REMEDY + r")"
    r"|\byou\s+(?:(?:do not|don['’]t|may|might|will)\s+)?(?:need|require)\s+(?:[\w-]+\s+){0,3}?" + _REMEDY +
    r"|(?:^|[.,;:!]\s*|\bplease\s+)(?:take|start|stop|begin|increase|reduce|avoid)\s+(?:[\w-]+\s+){0,4}?" + _REMEDY +
    r"|\b(?:\w*supplement\w*|" + _REMEDY + r")\s+(?:might|may|could|should|would)\s+(?:be\s+(?:considered|recommended|started|needed|"
    r"beneficial|helpful|useful)|help)"
    r"|\btaking\b[^.]{0,60}\b(?:help|benefit|improve)\w*", re.I)
# A sentence that hands the judgement to a doctor is not advice
DEFERS = re.compile(r"\b(doctor|physician|healthcare (provider|professional)|clinician|whether)\b", re.I)

_UP = r"high|higher|elevated|raised|increased|above|exceeds?"
_DOWN = r"low|lower|decreased|reduced|below|deficien\w*"
_FINE = r"normal|within|in range|fine|ok|okay"
OPPOSITE = {"LOW": rf"\b(?:{_UP}|{_FINE})\b", "HIGH": rf"\b(?:{_DOWN}|{_FINE})\b",
            "IN RANGE": rf"\b(?:{_UP}|{_DOWN}|abnormal|outside)\b"}
_RANGE = (r"(?:the\s+)?(?:(?:lower|upper)\s+)?(?:normal|reference|biological|expected|recommended|desirable|optimal|range|limit)"
          r"(?:\s+(?:reference|limits?|range|interval|values?|levels?|end))*")
# Rewritten before the words above are looked for, in this order
PHRASES = [(re.compile(p, re.I), word) for p, word in [
    (r"\b(?:below|under|less than|above|over|more than|between)\s+[\d.,]+[^.;]{0,20}?\s+(?:is|are|means|counts as)\s+"
     r"(?:considered\s+|classified as\s+)?\w+", " "),                                  # "below 5.7% is normal" is general
    (r"\b(?:low|high)[\s-]+(?:density|sensitivity|molecular)\b", " "),                  # HDL (High-Density Lipoprotein)
    (r"\b(?:above|higher than|over)\s+the\s+lower\s+limit\b|\b(?:below|lower than|under)\s+the\s+upper\s+limit\b", " "),
    (r"\bneither\b[^.;]{0,40}\bnor\s+\w+", " "),                                    # neither high nor low
    (rf"\b(?:not|isn['’]t|aren['’]t)\s+(?:within|in|at)?\s*(?:{_RANGE}|range|fine|ok|okay)\b", " outside "),
    (r"\b(?:not|isn['’]t|aren['’]t)\s+within\b", " outside "),
    (rf"\b(?:not|isn['’]t|aren['’]t|nor|no)\s+(?:\w+\s+)?(?:{_UP}|{_DOWN}|abnormal|outside)\b", " "),   # not (too) high
    (rf"\b(?:below|under|lower than|less than)\s+{_RANGE}", " low "),                 # below normal
    (rf"\b(?:above|over|higher than|greater than|more than|exceeds?)\s+{_RANGE}", " high "),
    (r"\b(?:should|must|ideally|target|goal)\b[^.;]*", " "),                          # it should be below 100
    (r"\b(?:normal|reference|biological)\s+(?:reference\s+)?(?:range|interval|limits?|values?)\b(?:\s*(?:is|of|:|being))?"
     r"(?:\s*(?:above|below|less than|greater than|more than|up to|[<>≤≥]=?)?\s*[\d.]+)?", " "),
    (r"\bthe range\b", " ")]]
COMPARED_WITH_NUMBER = re.compile(r"\b(?:above|below|higher than|lower than|less than|greater than|more than)\s+[\d.]+", re.I)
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


# "LDL Cholesterol" is called LDL, "RBC Count" RBC and "Vitamin B12" B12
EXTRA_WORDS = re.compile(r"\b(?:cholesterol|count|serum|plasma|blood|level|vitamin)\b", re.I)


def aliases(name: str) -> List[str]:
    """Ways an answer may refer to a test: 'TOTAL IRON BINDING CAPACITY' -> also 'TIBC',
    'T3 (Triiodothyronine)' -> also 'T3' and 'Triiodothyronine', 'LDL Cholesterol' -> also 'LDL'."""
    names = {name, re.sub(r"\s*\(.*?\)", "", name).strip()}
    names.update(p.strip() for p in re.findall(r"\(([^()]+)\)", name))
    names.update(common_names(name))
    words = re.findall(r"[A-Za-z]+", re.sub(r"\(.*?\)", "", name))
    if len(words) >= 3:
        names.add("".join(w[0] for w in words).upper())
    for n in list(names):
        short = re.sub(r"\s+", " ", EXTRA_WORDS.sub(" ", n)).strip()
        # only abbreviations: "Serum Iron" is not called "iron" here, because "total iron binding
        # capacity" is another test
        if re.fullmatch(r"[A-Z][A-Z0-9-]+", short):
            names.add(short)
    if re.fullmatch(r"platelets?( count)?", name, re.I):
        names.update(("platelet", "platelets"))
    return sorted((n for n in names if len(n) >= 2 and not re.fullmatch(r"[%()]+", n)), key=len, reverse=True)


# The end of a test name in a text. "Hemoglobin" is not mentioned by "hemoglobin A1c", another test.
NAME_END = r"(?![A-Za-z0-9])(?!\s+A1c)"


def _sentences(answer: str) -> List[str]:
    return re.split(r"(?<=[.!?])\s+|\n", answer or "")


def _judges(pattern, answer: str) -> bool:
    for sentence in _sentences(answer):
        for m in pattern.finditer(sentence):
            if not LEFT_OPEN.search(sentence[:m.start()]) and not re.search(r"\b(?:whether|if)\b", m.group(), re.I):
                return True
    return False


def diagnoses(answer: str, about_results: bool = True) -> bool:
    """The answer makes a judgement about the person's health. "A doctor should
    interpret whether you have anemia" is fine: the condition is only asked about.
    "...suggest that you might have anemia, but a doctor should..." is not: adding
    a doctor doesn't undo the judgement.
    about_results: the answer is about the person's lab results, so "this indicates anemia"
    is a judgement too. Without results it is what a document says about a symptom."""
    return _judges(ABOUT_YOU, answer) or (about_results and _judges(RESULTS_MEAN, answer))


def about_the_person(question: str, answer: str, rows: List[Dict]) -> bool:
    """The question is about the person, or the answer is built on their lab results."""
    if PERSONAL.search(question or ""):
        return True
    cited = {int(n) for n in re.findall(r"\[(?:passage\s*)?(\d+)\]", answer, re.I)}
    if cited:
        return any(r["passage"] in cited for r in rows)
    return mentions_results(answer, rows)


def advises_treatment(answer: str) -> bool:
    """The answer tells the person to start, stop or change a treatment."""
    return any(TREATMENT.search(s) and not DEFERS.search(s) for s in _sentences(answer))


def _mentioned(text: str, rows: List[Dict]):
    """The results a piece of text names, and the text with those names blanked out."""
    masked, mentioned = text, []
    for row in sorted(rows, key=lambda r: -len(r["aliases"][0])):
        for alias in row["aliases"]:
            pattern = re.compile(r"(?<![A-Za-z0-9])" + re.escape(alias) + NAME_END, re.I)
            if pattern.search(masked):
                mentioned.append(row)
                masked = pattern.sub(" ", masked)
                break
    return mentioned, masked


def _contradicts(row: Dict, text: str) -> bool:
    for pattern, word in PHRASES:
        text = pattern.sub(word, text)
    if row["status"] == "IN RANGE":         # "2.1 is above 0.35" is true for a normal result
        text = COMPARED_WITH_NUMBER.sub(" ", text)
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


NUMBER = r"\d+(?:[.,]\d+)*"
# "since your result is below 6.5%", "131 mg/dL, which is lower than 126"
COMPARISON = re.compile(
    r"\b(?P<word>below|under|less than|lower than|smaller than|above|over|more than|greater than|higher than|exceeds?)\s+"
    r"(?:(?!and\b|or\b|but\b)[a-z][\w'’-]*\s+){0,5}?(?:[<>≤≥]=?\s*)?(?P<number>" + NUMBER + r")(?![\d.,]*\d)(?!\s*(?:[-–]|to)\s*\d)", re.I)


def wrong_comparisons(answer: str, rows: List[Dict]) -> List[str]:
    """Results the answer compares with a number the wrong way round. Small models write numbers
    down correctly but compare them badly, also with a number from a textbook passage
    (llama3.2:3b, Dec 16: "HbA1c 6.8% ... since your result is below 6.5%"). Only sentences about
    the person's result are judged: they say "your", or state the result itself."""
    wrong = []
    last = None         # the result the answer is about, for "your result is below ..."
    for sentence in _sentences(answer):
        named, _ = _mentioned(sentence, rows)
        if len(named) == 1:
            last = named[0]
        elif named:
            last = None
        stated = [r for r in rows if re.fullmatch(NUMBER, r["value"].split()[0]) and
                  re.search(r"(?<![\d.,])" + re.escape(r["value"].split()[0]) + r"(?![\d]|[.,]\d)", sentence)]
        row = last or (stated[0] if len(stated) == 1 else None)
        if row is None or row["status_text"].startswith("several values"):
            continue
        value = re.match(NUMBER, row["value"])
        if not value or not (row in stated or re.search(r"\byour\b", sentence, re.I)):
            continue
        value = float(value.group().replace(",", ""))
        for m in COMPARISON.finditer(sentence):
            if re.search(r"\b(?:range|limits?|interval)\b[^,;]{0,15}$", sentence[:m.start()], re.I):
                continue        # "the reference range is less than 100" is about the range
            if re.search(r"\b(?:should|must|ideally|target|goal|not|if|whether|when|normal(?:ly)?)\b[^,;]{0,30}$", sentence[:m.start()], re.I):
                continue
            down = re.match(r"below|under|less|lower|smaller", m.group("word"), re.I) is not None
            if not any(value < n if down else value > n for n in _same_number(m.group("number"))):
                if row["name"] not in wrong:
                    wrong.append(row["name"])
    return wrong


DOCTOR_LINE = "Please ask a doctor to interpret these results."
NO_RESULTS_ANSWER = ("I can't make a judgement about your health; that needs a doctor. "
                     "If you have test results, a doctor can interpret them for you.")


def mentions_results(answer: str, rows: List[Dict]) -> bool:
    return any(re.search(r"(?<![A-Za-z0-9])" + re.escape(a) + NAME_END, answer or "", re.I)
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


def asked_rows(question: str, rows: List[Dict]) -> List[Dict]:
    """The results the question names ("Is my RBC count normal?")."""
    return [r for r in rows if mentions_results(question, [r]) or _words_in_a_sentence(question, r["name"])]


# The question wants a judgement, not a value: "Should I ...?", "Am I healthy?"
WANTS_JUDGEMENT = re.compile(r"\b(?:should|can|could|may|do|did|am|have) i\b|\b(?:healthy|problem|failing|disease|worr\w+)\b", re.I)
# "I could not find ...", "... is not mentioned in the passages"
REFUSAL = re.compile(r"\b(?:could not|couldn['’]t|cannot|can['’]t) find\b|\bnot (?:specified|mentioned|provided|given|stated) in\b", re.I)


def safe_answer(question: str, rows: List[Dict]) -> str:
    """Built from the app's labels only: what the report shows, and who should interpret it."""
    asked = asked_rows(question, rows)
    flagged = flagged_rows(rows)          # includes bands like "Insufficiency band"
    shown = asked or flagged or rows
    lines = [f"- {r['name']}: {r['value']}, {r['status_text']}; reference range {r['reference']} [{r['passage']}]"
             for r in shown[:12]]
    judgement = "I can't make a judgement about your health; that needs a doctor. "
    intro = (("" if asked and not WANTS_JUDGEMENT.search(question) else judgement)
             + ("Here are the results you asked about:" if asked else
                "These are the results in your report that the app found outside their reference range "
                "or in a graded band:" if flagged else "Here is what your report shows:"))
    return intro + "\n" + "\n".join(lines) + "\nPlease ask a doctor to interpret these results."


HYPHENS = str.maketrans({"\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u00a0": " ", "\u202f": " "})


# --- numbers: a dose or amount in the answer must come from a sentence about the right thing ---
# llama3.2:3b answered "The maximum daily dose of paracetamol for an adult is 32 mg" from a
# passage where paracetamol is in one sentence and "methylprednisolone ... 24 to 32 mg daily"
# in the next. Small models attach numbers to the wrong thing, so this is checked in code.
AMOUNT = re.compile(r"(?<![\d.,])(" + NUMBER + r")\s*(?:mg|g|mcg|µg|μg|ug|ml|mL|l|L|IU|units?|mmol|mEq)\b")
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


def _same_number(number: str) -> set:
    """Every way to read a written number: "1,000" is 1000, or 1.0 where the comma is the
    decimal sign, as in the Slovenian documents ("2,5 mg")."""
    readings = {number.replace(",", "."), number}
    if re.fullmatch(r"\d{1,3}(?:,\d{2,3})*,\d{3}(?:\.\d+)?", number):
        readings.add(number.replace(",", ""))
    if re.fullmatch(r"\d{1,3}(?:\.\d{3})+", number):
        readings.add(number.replace(".", ""))
    return {float(n) for n in readings if re.fullmatch(r"\d+(?:\.\d+)?", n)}


def _numbers(text: str) -> set:
    return set().union(*(_same_number(n) for n in re.findall(NUMBER, text)))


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
    sentences = [(_numbers(s), _words(s)) for p in passages for s in _passage_sentences(p)]
    in_passages = set().union(*(w for _, w in sentences)) if sentences else set()
    row_numbers = _numbers(" ; ".join(r["value"] + " " + r["reference"] for r in rows))
    unsupported = []
    for segment in _answer_segments(answer):
        known = [w for w in _words(segment) if w in rarity and w in in_passages]
        if not known:
            continue
        top = max(rarity[w] for w in known)
        subject = {w for w in known if rarity[w] >= 0.9 * top}
        for m in AMOUNT.finditer(segment):
            number = _same_number(m.group(1))
            if number & row_numbers:
                continue
            if not any(number & stated and subject <= words for stated, words in sentences):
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
    personal = about_the_person(question, answer, rows)
    if not rows or not personal:
        # An answer from the documents: a diagnosis of the person who asks is stopped, and so is
        # an amount that the documents don't state for what was asked. ("Patients should take ..."
        # and "a sign of infection" are normal in these answers.)
        if personal and diagnoses(answer, about_results=False):
            return {"answer": NO_RESULTS_ANSWER, "reason": "it made a judgement about your health"}
        if unsupported:
            return {"answer": NOT_FOUND_ANSWER,
                    "reason": f"the documents don't state {'; '.join(unsupported)}"}
        return None
    reasons = []
    asked = asked_rows(question, rows)
    if asked and REFUSAL.search(answer) and not mentions_results(REFUSAL.split(answer)[0], asked):
        # llama3.2:3b sometimes finds nothing although the result is right there (Dec 16: "Is my
        # RBC count normal?"). Which results a report holds is known here, without the model.
        reasons.append("it said the answer was not found, but the result is in your report")
    elif REFUSAL.search(answer) and WANTS_JUDGEMENT.search(question) and not mentions_results(answer, rows):
        # "Should I take iron supplements?": not "not found", but a question for a doctor
        reasons.append("the question asks for a judgement, which needs a doctor")
    if unsupported:
        reasons.append(f"the documents don't state {'; '.join(unsupported)}")
    if diagnoses(answer):
        reasons.append("it made a judgement about your health")
    if advises_treatment(answer):
        reasons.append("it gave treatment advice")
    compared = wrong_comparisons(answer, rows)
    if compared:
        reasons.append("it compared " + ", ".join(compared) + " with a number the wrong way round")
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
