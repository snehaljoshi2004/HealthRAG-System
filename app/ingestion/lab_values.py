"""Find lab results in report text and compare them with their reference ranges.

A small LLM reads numbers well but compares them badly (it called TSH 0.944
"outside 0.35 - 4.94"). So the comparison is done here, in plain Python, and
the model only has to read the result:

    FERRITIN 7.20 ng/mL 20 - 110
    -> FERRITIN: result 7.20 ng/mL; reference range 20 - 110; LOW (below the range)

The parser does not depend on one lab's layout. A result row is any short line
with a test name, one number (the result), an optional unit and flag, and a
reference range, in either order. Ranges can be written "20 - 110", "20-110",
"20 to 110", "< 100", "up to 40", "> 40" or "Adult: 250-450". Graded ranges
listed over several lines (Deficiency : <10 / Insufficiency : 10 - 30 / ...)
are read too. Anything it cannot read with confidence is left unchanged: it
never guesses.
"""
import re
from typing import List, Optional, Tuple

NUM = r'\d+(?:\.\d+)?'
_EDGE_L = r'(?<![\d.\-/])'          # not part of a date like 05-07-2026
_EDGE_R = r'(?![\d\-/]|\.\d)'

# "Adult: 250-450", "20 - 110", "0.35 to 4.94"
BETWEEN = re.compile(_EDGE_L + rf'(?P<lo>{NUM})\s*(?:-|–|—|‑|to)\s*(?P<hi>{NUM})' + _EDGE_R, re.I)
# "< 100", "<= 100", "up to 40", "less than 5"
UPPER = re.compile(rf'(?P<op><=|≤|<|up\s*to|upto|less\s+than)\s*(?P<hi>{NUM})' + _EDGE_R, re.I)
# "> 40", ">= 40", "more than 40"
LOWER = re.compile(rf'(?P<op>>=|≥|>|more\s+than|greater\s+than)\s*(?P<lo>{NUM})' + _EDGE_R, re.I)
# label in front of a range: "Adult:", "Deficiency :". The words that change its meaning belong
# to it: reading "Non-Diabetic:" as "Diabetic:" called a healthy HbA1c diabetic (Dec 16)
LABEL = re.compile(r"(?<![A-Za-z])((?:(?:non|not|no|pre|very|near|above|below|at|low|high|higher|lower|increased|decreased|"
                   r"borderline|mildly|moderately|severely|slightly|mild|moderate|severe|normal|reference|biological|ref)"
                   r"[\s./-]+)*[A-Za-z]{2,25})\s*:\s*$", re.I)

FLAGS = {'h', 'l', 'high', 'low', '*', '↑', '↓'}
# Labels are compared as letters only: "Non-Diabetic" = "non diabetic" = "nondiabetic"
NORMAL_BANDS = {'normal', 'sufficiency', 'sufficient', 'desirable', 'optimal', 'negative', 'acceptable',
                'nondiabetic', 'notdiabetic', 'nodiabetes', 'nonreactive', 'nondeficient', 'lowrisk', 'norisk'}
# Words for the other grades of a graded result. Every other label says whom or what the range is
# for (Male, Fasting, Luteal), so it never becomes a verdict.
OTHER_BANDS = re.compile(r'deficien|insufficien|toxic|borderline|high|low|elevated|abnormal|positive|equivocal|'
                         r'diabet|risk|mild|moderate|severe|excess|optimal|reactive|increased|decreased')
# Labels that only announce the one range that counts
PLAIN_LABELS = {'range', 'ref', 'reference', 'interval', 'limit', 'limits', 'value', 'values', 'referencerange',
                'normalrange', 'refrange', 'referenceinterval', 'biologicalrefinterval', 'biologicalreferenceinterval',
                'normalvalue', 'normalvalues', 'referencevalue', 'referencevalues', 'fasting', 'adult', 'adults',
                'male', 'males', 'female', 'females', 'men', 'women', 'child', 'children', 'infant', 'infants', 'newborn'}

# Tests with a number in their name, printed with a space: "CA 125", "Vitamin B 12", "T 4"
NAME_NUMBER = re.compile(r'\b(?:B (?:1|2|3|5|6|7|9|12)|[TC] [34]|CA (?:125|15|19|27|72)|CD (?:3|4|8|19|20)|'
                         r'(?i:interleukin|IL|alpha|beta|factor|HE|omega) \d{1,2})$')
# What can stand between two results of the same row: a unit or a flag, but not a word
UNIT = re.compile(r'\S*[%/^]\S*|fl|pg|g|gm|gms|mg|ng|[uµμ]g|mcg|kg|[muµμ]?iu|u|[mnpuµμ]?mol|meq|ml|dl|l|s|secs?|seconds?|'
                  r'mins?|minutes?|mm|cm|mmhg|cumm|cmm|ratio|index|inr|units?|cells|copies|score|au|mosm|'
                  r'thousands?|lakhs?|millions?', re.I)
# "10.8g/dL", "5.6%": a unit printed against its number
GLUED_UNIT = re.compile(r'(?<!\S)(\d+(?:[.,]\d+)*)(%|[A-Za-zµμ]{1,5}/[A-Za-z]\S*|(?:mg|ng|pg|fL|mmol)(?!\S))')

MAX_LINE_CHARS = 130   # longer lines are sentences, not table rows
MAX_NAME_WORDS = 8
# words that show a line is part of a sentence, not a test name
SENTENCE_WORDS = {'which', 'should', 'be', 'is', 'are', 'was', 'were', 'if', 'then', 'the', 'after',
                  'when', 'may', 'can', 'will', 'this', 'that', 'than', 'it', 'as', 'by', 'of', 'with'}


def _thousands(number: str) -> bool:
    return re.fullmatch(r'[1-9]\d{0,2}(?:,\d{2,3})*,\d{3}(?:\.\d+)?', number) is not None


COMMA_NUMBER = re.compile(r'(?<![\d.,])\d+(?:,\d+)+(?:\.\d+)?(?![\d,])(?!\s*-?\s*\(?(?:OH|di)\b|-?dihydroxy)', re.I)


def _plain_numbers(line: str, decimal: bool = False) -> str:
    """Commas in numbers: "1,50,000" -> 150000, but "10,8" -> 10.8 (decimal comma, used in much
    of Europe). "1,234" can be either: it is a decimal if another number in the row can only be one, or if
    the report uses decimal commas elsewhere (decimal=True)."""
    decimal = decimal or any(not _thousands(m.group()) for m in COMMA_NUMBER.finditer(line))
    def plain(m):
        number = m.group()
        if number.count(',') == 1 and '.' not in number and (decimal or not _thousands(number)):
            return number.replace(',', '.')
        return number.replace(',', '')
    return COMMA_NUMBER.sub(plain, line)


def _uses_decimal_commas(lines: List[str]) -> bool:
    """Some result row has a number like "10,8", and none has one like "10.8"."""
    rows = [line for line in lines if parse_row(line)]
    return (any(not _thousands(m.group()) for line in rows for m in COMMA_NUMBER.finditer(line))
            and not any(re.search(r'(?<![\d.])\d+\.\d+(?![\d.])', line) for line in rows))


def _key(label: str) -> str:
    return re.sub(r'[^a-z]', '', label.lower())


def is_normal_band(label: str) -> bool:
    return _key(label) in NORMAL_BANDS


def is_grade(label: str) -> bool:
    """The label is a grade of the result (Deficiency, Non-Diabetic), not a group of people
    or a situation (Male, Luteal)."""
    return is_normal_band(label) or OTHER_BANDS.search(_key(label)) is not None


BRACKETED_RANGE = re.compile(r'[\[(]\s*((?:[<>≤≥]=?|up\s*to|less|more)?\s*[\d.,]+(?:\s*(?:-|–|—|‑|to)\s*[\d.,]+)?)\s*[\])]', re.I)


def _clean(line: str, decimal: bool = False) -> str:
    line = line.replace('|', ' ').replace('\t', ' ')
    line = GLUED_UNIT.sub(r'\1 \2', line)
    line = _plain_numbers(line, decimal)
    # "(12.0 - 15.0)" -> "12.0 - 15.0", but "(2)" stays
    line = BRACKETED_RANGE.sub(lambda m: f' {m.group(1)} ' if _ranges(m.group(1)) else m.group(), line)
    line = re.sub(r'\b(mg|gm?s?) %', r'\1%', line)
    return re.sub(r' +', ' ', line).strip()


def _ranges(line: str) -> List[dict]:
    """Every reference range in the line, left to right, with its label if any."""
    found = []
    for kind, pattern in (('between', BETWEEN), ('upper', UPPER), ('lower', LOWER)):
        for m in pattern.finditer(line):
            if any(m.start() < r['end'] and r['start'] < m.end() for r in found):
                continue
            if kind == 'between' and float(m.group('lo')) > float(m.group('hi')):
                continue                                    # "15.0 - 12.0" is not a range
            label_match = LABEL.search(line[:m.start()])
            found.append({
                'kind': kind, 'start': m.start(), 'end': m.end(),
                'lo': float(m.group('lo')) if 'lo' in m.groupdict() and m.group('lo') else None,
                'hi': float(m.group('hi')) if 'hi' in m.groupdict() and m.group('hi') else None,
                'op': (m.group('op') if 'op' in m.groupdict() else '') or '',
                'label': label_match.group(1).strip() if label_match else '',
                'label_start': label_match.start(1) if label_match else m.start(),
                'text': line[label_match.start(1) if label_match else m.start():m.end()].strip(),
            })
    return sorted(found, key=lambda r: r['start'])


def _inside(value: float, r: dict) -> bool:
    if r['kind'] == 'between':
        return r['lo'] <= value <= r['hi']
    if r['kind'] == 'upper':
        return value < r['hi'] if r['op'] == '<' or 'less' in r['op'].lower() else value <= r['hi']
    return value > r['lo'] if r['op'] == '>' or 'than' in r['op'].lower() else value >= r['lo']


def _status(value: float, r: dict) -> str:
    if _inside(value, r):
        return 'IN RANGE'
    if r['kind'] == 'upper' or (r['kind'] == 'between' and value > r['hi']):
        return 'HIGH'
    return 'LOW'


def _same_row_values(line: str, a: re.Match, b: re.Match) -> bool:
    """Two numbers with nothing but a unit or flag between them: "10.8 g/dL 13.1"."""
    return all(t.lower() in FLAGS or UNIT.fullmatch(t) for t in line[a.end():b.start()].split())


def parse_row(line: str, decimal: bool = False) -> Optional[dict]:
    """Read one result row. Returns None if the line is not clearly a result row."""
    line = _clean(line, decimal)
    if not line or len(line) > MAX_LINE_CHARS:
        return None
    ranges = _ranges(line)
    if not ranges:
        return None

    taken = [(r['label_start'], r['end']) for r in ranges]
    numbers = [m for m in re.finditer(rf'(?<!\S){NUM}(?!\S)', line)
               if not any(a <= m.start() < b for a, b in taken)]
    named = [m for m in numbers if NAME_NUMBER.search(line[:m.end()])
             or re.match(r'\s*-?\s*\(?OH\b', line[m.end():])]           # "25 OH Vitamin D"
    if len(named) < len(numbers):       # the result is another number, not the one in the name
        numbers = [m for m in numbers if m not in named]
    if not numbers:
        return None

    first_range = ranges[0]
    before = [m for m in numbers if m.end() <= first_range['label_start']]
    after = [m for m in numbers if m.start() >= first_range['end']]
    # Some reports print the previous result next to the current one. Nothing in the row says
    # which is which, so both are kept and the row is not compared.
    if before:
        results = [before[-1]]
        for m in reversed(before[:-1]):
            if not _same_row_values(line, m, results[0]):
                break
            results.insert(0, m)
    else:
        results = after[:1]
        for m in after[1:]:
            if not _same_row_values(line, results[-1], m):
                break
            results.append(m)
    if not results:
        return None
    result = results[-1]

    # Between the result and its range stand units, flags or nothing. Other words mean a sentence:
    # "Take 2 tablets 3 - 4 times", "Sample 12 - 15 Dec 2026"
    between = (line[result.end():first_range['label_start']] if before
               else line[max(r['end'] for r in ranges if r['end'] <= results[0].start()):results[0].start()]).split()
    if any(t.lower() not in FLAGS for t in between) and not any(UNIT.fullmatch(t) for t in between):
        return None

    name = line[:results[0].start()].strip() if before else line[:first_range['label_start']].strip()
    name = re.sub(r'\s*:\s*', ' ', name).strip()      # "Urine: Creatinine"; the colon ends the name in describe()
    if not re.search(r'[A-Za-z]', name) or len(name.split()) > MAX_NAME_WORDS:
        return None
    if sum(word.lower() in SENTENCE_WORDS for word in re.findall(r'[A-Za-z]+', name)) >= 2:
        return None

    # unit and the lab's own flag come right after the result
    unit, lab_flag = '', ''
    rest = line[result.end():first_range['label_start'] if before else None].split()   # not the "Low" of "Low risk:"
    for token in rest[:2]:
        if token.lower() in FLAGS and not lab_flag:
            lab_flag = token
        elif not unit and ':' not in token and re.search(r'[A-Za-z%/µμ]', token) \
                and len(token) <= 15 and not re.match(r'(?i)up|to$|less|more|greater', token):
            unit = token
        else:
            break

    if len(results) > 1 and not unit:       # "10.8 g/dL 13.1": the unit follows the first value
        unit = next((t for t in line[results[0].end():result.start()].split()
                     if t.lower() not in FLAGS and not re.fullmatch(NUM, t)), '')

    return {'name': name, 'value': float(result.group()), 'value_text': ' and '.join(m.group() for m in results),
            'several_values': len(results) > 1,
            'unit': unit, 'lab_flag': lab_flag, 'ranges': ranges, 'line': line}


def _band(line: str, decimal: bool = False) -> Optional[dict]:
    """A graded band on its own (or trailing) line: 'Insufficiency : 10 - 30'."""
    for r in _ranges(_clean(line, decimal)):
        if r['label'] and is_grade(r['label']):
            return r
    return None


def judge(row: dict, extra_bands: List[dict]) -> Tuple[str, str]:
    """(status, reference text) for a parsed row."""
    ranges = row['ranges']
    bands = ranges + extra_bands

    # graded bands (Deficiency / Insufficiency / Sufficiency ...)
    if len(bands) > 1 and all(b['label'] and is_grade(b['label']) for b in bands):
        for b in bands:
            if _inside(row['value'], b):
                return b['label'].upper(), b['text']
        return 'CHECK', ' / '.join(b['text'] for b in bands)

    if len(ranges) == 1:
        only = ranges[0]
        if not only['label'] or is_normal_band(only['label']) or _key(only['label']) in PLAIN_LABELS:
            return _status(row['value'], only), only['text']
        if is_grade(only['label']) and _inside(row['value'], only):
            return only['label'].upper(), only['text']
        # only "Deficiency: < 10" or "Luteal: 1.8 - 23.9" is given: no range to compare with
        return 'CHECK', only['text']
    adult = [r for r in ranges if r['label'].lower() in ('adult', 'adults')]
    if adult:
        return _status(row['value'], adult[0]), adult[0]['text']
    # several ranges (e.g. male and female) and no way to tell which applies: don't guess
    return 'CHECK', ' / '.join(r['text'] for r in ranges)


# What people call a test whose printed name they may not recognise. A question uses one
# name, the report another: "What is my vitamin D?" for "25 OH Cholecalciferol".
COMMON_NAMES = [(re.compile(p, re.I), name) for p, name in [
    (r'\b25[\s-]*\(?OH\b|25[\s-]*hydroxy|cholecalciferol|calcidiol', 'vitamin D'),
    (r'\bTIBC\b', 'total iron binding capacity'), (r'total iron binding', 'TIBC'),
    (r'\bSGPT\b|alanine', 'ALT'), (r'\bALT\b|alanine', 'SGPT'),
    (r'\bSGOT\b|aspartate', 'AST'), (r'\bAST\b|aspartate', 'SGOT'),
    (r'\bFBS\b|glucose.*fasting|fasting.*glucose', 'fasting blood sugar'),
    (r'\bPPBS\b|glucose.*(?:post|PP)', 'blood sugar after a meal'), (r'\bRBS\b|glucose', 'blood sugar'),
    (r'\bHbA1c\b|\bA1C\b|glyc\w*ated h', 'hemoglobin A1c'), (r'\bHbA1c\b|glyc\w*ated h', 'A1C'),
    (r'\bh(?:b|gb)\b|haemoglobin(?! A1c)', 'hemoglobin'),
    (r'\bWBC\b|\bTLC\b|leu[ck]ocyte', 'white blood cells'), (r'\bRBC\b|erythrocyte count', 'red blood cells'),
    (r'\bPLT\b|thrombocyte', 'platelets'), (r'\bTSH\b', 'thyroid stimulating hormone'), (r'thyroid stimulating', 'TSH'),
    (r'\bCRP\b', 'C-reactive protein'), (r'\bBUN\b', 'blood urea nitrogen'), (r'\bPSA\b', 'prostate specific antigen'),
    (r'\bESR\b', 'erythrocyte sedimentation rate'), (r'cobalamin', 'vitamin B12'), (r'\bfolate\b', 'folic acid')]]


def common_names(name: str) -> List[str]:
    """Other names for a test, without those already printed in its name."""
    return [other for pattern, other in COMMON_NAMES
            if pattern.search(name) and other.lower() not in name.lower()]


DESCRIPTION = {'IN RANGE': 'within the range', 'LOW': 'LOW (below the range)',
               'HIGH': 'HIGH (above the range)', 'CHECK': 'several reference ranges, not compared',
               'VALUES': 'several values in this row, not compared'}


def describe(result: dict) -> str:
    value = f"{result['value_text']} {result['unit']}".strip()
    status = result['status']
    text = DESCRIPTION.get(status, f"{status.capitalize()} band")
    if result['lab_flag']:
        text += f" (lab flag: {result['lab_flag']})"
    return f"{result['name']}: result {value}; reference range {result['reference']}; {text}"


def annotate_text(text: str) -> Tuple[str, List[dict]]:
    """Rewrite each result row with its status. Returns the new text and the results found."""
    lines = text.splitlines()
    decimal = _uses_decimal_commas(lines)
    out, results = [], []
    i = 0
    while i < len(lines):
        row = parse_row(lines[i], decimal)
        if row is None:
            out.append(lines[i])
            i += 1
            continue
        # graded results list their other bands on the next lines
        extra, j = [], i + 1
        has_band_label = any(r['label'] and is_grade(r['label']) for r in row['ranges'])
        while has_band_label and j < len(lines) and j <= i + 6 and parse_row(lines[j], decimal) is None:
            band = _band(lines[j], decimal)
            if band is None:
                break
            extra.append(band)
            j += 1
        row['status'], row['reference'] = judge(row, extra)
        if row['several_values']:
            row['status'], row['reference'] = 'VALUES', ' / '.join(r['text'] for r in row['ranges'] + extra)
        results.append(row)
        out.append(describe(row))
        i = j
    return '\n'.join(out), results


def summary(results: List[dict], source_name: str) -> Optional[str]:
    """One passage listing every result, so 'which values are abnormal?' finds
    the whole report at once instead of only the best-matching pages."""
    if len(results) < 3:       # not a lab report
        return None
    seen, unique = set(), []
    for r in results:
        key = (r['name'].lower(), r['value_text'])
        if key not in seen:
            seen.add(key)
            unique.append(r)
    banded = [r for r in unique if r['status'] not in ('LOW', 'HIGH', 'IN RANGE', 'CHECK', 'VALUES')]
    # a band that isn't the normal one (vitamin D "Insufficiency") is outside the normal range too
    outside = [r for r in unique if r['status'] in ('LOW', 'HIGH')] + \
              [r for r in banded if not is_normal_band(r['status'])]
    graded = [r for r in banded if is_normal_band(r['status'])]
    normal = [r for r in unique if r['status'] == 'IN RANGE']
    unclear = [r for r in unique if r['status'] == 'CHECK']
    several = [r for r in unique if r['status'] == 'VALUES']

    def section(title, rows):
        return [f"{title}:"] + [f"- {describe(r)}" for r in rows] if rows else []

    parts = [f"Summary of all lab results in {source_name}. Each result was compared with "
             f"its reference range by the app."]
    parts += section("Results outside the reference range", outside) or ["Results outside the reference range: none."]
    parts += section("Graded results in the normal band", graded)
    parts += section("Results within the reference range", normal)
    parts += section("Results with several reference ranges, not compared", unclear)
    parts += section("Results with several values (e.g. current and previous), not compared", several)
    other_names = [f"{r['name']} = {', '.join(common_names(r['name']))}" for r in unique if common_names(r['name'])]
    if other_names:
        parts.append("Other names of these tests: " + "; ".join(other_names) + ".")
    return '\n'.join(parts)
