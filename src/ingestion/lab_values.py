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
from typing import Dict, List, Optional, Tuple

NUM = r'\d+(?:\.\d+)?'
_EDGE_L = r'(?<![\d.\-/])'          # not part of a date like 05-07-2026
_EDGE_R = r'(?![\d\-/]|\.\d)'

# "Adult: 250-450", "20 - 110", "0.35 to 4.94"
BETWEEN = re.compile(_EDGE_L + rf'(?P<lo>{NUM})\s*(?:-|–|to)\s*(?P<hi>{NUM})' + _EDGE_R, re.I)
# "< 100", "<= 100", "up to 40", "less than 5"
UPPER = re.compile(rf'(?P<op><=|≤|<|up\s*to|upto|less\s+than)\s*(?P<hi>{NUM})' + _EDGE_R, re.I)
# "> 40", ">= 40", "more than 40"
LOWER = re.compile(rf'(?P<op>>=|≥|>|more\s+than|greater\s+than)\s*(?P<lo>{NUM})' + _EDGE_R, re.I)
# label in front of a range: "Adult:", "Deficiency :"
LABEL = re.compile(r'([A-Za-z]{2,25})\s*:\s*$')

FLAGS = {'h', 'l', 'high', 'low', '*', '↑', '↓'}
POPULATION_LABELS = {'adult', 'adults', 'male', 'males', 'female', 'females', 'men', 'women',
                     'child', 'children', 'infant', 'infants', 'newborn', 'normal'}
NORMAL_BANDS = {'normal', 'sufficiency', 'sufficient', 'desirable', 'optimal', 'negative'}

MAX_LINE_CHARS = 130   # longer lines are sentences, not table rows
MAX_NAME_WORDS = 8
# words that show a line is part of a sentence, not a test name
SENTENCE_WORDS = {'which', 'should', 'be', 'is', 'are', 'was', 'were', 'if', 'then', 'the', 'after',
                  'when', 'may', 'can', 'will', 'this', 'that', 'than', 'it', 'as', 'by', 'of', 'with'}


def _clean(line: str) -> str:
    line = line.replace('|', ' ').replace('\t', ' ')
    line = re.sub(r'(?<=\d),(?=\d)', '', line)     # 1,50,000 -> 150000
    return re.sub(r' +', ' ', line).strip()


def _ranges(line: str) -> List[dict]:
    """Every reference range in the line, left to right, with its label if any."""
    found = []
    for kind, pattern in (('between', BETWEEN), ('upper', UPPER), ('lower', LOWER)):
        for m in pattern.finditer(line):
            if any(m.start() < r['end'] and r['start'] < m.end() for r in found):
                continue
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


def parse_row(line: str) -> Optional[dict]:
    """Read one result row. Returns None if the line is not clearly a result row."""
    line = _clean(line)
    if not line or len(line) > MAX_LINE_CHARS:
        return None
    ranges = _ranges(line)
    if not ranges:
        return None

    taken = [(r['label_start'], r['end']) for r in ranges]
    numbers = [m for m in re.finditer(rf'(?<!\S){NUM}(?!\S)', line)
               if not any(a <= m.start() < b for a, b in taken)]
    if not numbers:
        return None

    first_range = ranges[0]
    before = [m for m in numbers if m.end() <= first_range['label_start']]
    after = [m for m in numbers if m.start() >= first_range['end']]
    result = before[-1] if before else (after[0] if after else None)
    if result is None:
        return None

    name = line[:result.start()].strip() if before else line[:first_range['label_start']].strip()
    name = name.rstrip(':').strip()
    if not re.search(r'[A-Za-z]', name) or len(name.split()) > MAX_NAME_WORDS:
        return None
    if sum(word.lower() in SENTENCE_WORDS for word in re.findall(r'[A-Za-z]+', name)) >= 2:
        return None

    # unit and the lab's own flag come right after the result
    unit, lab_flag = '', ''
    rest = line[result.end():].split()
    for token in rest[:2]:
        if token.lower() in FLAGS and not lab_flag:
            lab_flag = token
        elif not unit and ':' not in token and re.search(r'[A-Za-z%/µμ]', token) \
                and len(token) <= 15 and not re.match(r'(?i)up|to$|less|more|greater', token):
            unit = token
        else:
            break

    return {'name': name, 'value': float(result.group()), 'value_text': result.group(),
            'unit': unit, 'lab_flag': lab_flag, 'ranges': ranges, 'line': line}


def _band(line: str) -> Optional[dict]:
    """A graded band on its own (or trailing) line: 'Insufficiency : 10 - 30'."""
    for r in _ranges(_clean(line)):
        if r['label'] and r['label'].lower() not in POPULATION_LABELS:
            return r
    return None


def judge(row: dict, extra_bands: List[dict]) -> Tuple[str, str]:
    """(status, reference text) for a parsed row."""
    ranges = row['ranges']
    labels = {r['label'].lower() for r in ranges if r['label']}

    # graded bands (Deficiency / Insufficiency / Sufficiency ...)
    if labels and not labels & POPULATION_LABELS:
        bands = ranges + extra_bands
        for b in bands:
            if _inside(row['value'], b):
                return b['label'].upper(), b['text'] if b['label'] in b['text'] else f"{b['label']}: {b['text']}"
        return 'CHECK', '; '.join(b['text'] for b in bands)

    if len(ranges) == 1:
        return _status(row['value'], ranges[0]), ranges[0]['text']
    adult = [r for r in ranges if r['label'].lower() in ('adult', 'adults')]
    if adult:
        return _status(row['value'], adult[0]), adult[0]['text']
    # several ranges (e.g. male and female) and no way to tell which applies: don't guess
    return 'CHECK', '; '.join(r['text'] for r in ranges)


DESCRIPTION = {'IN RANGE': 'within the range', 'LOW': 'LOW (below the range)',
               'HIGH': 'HIGH (above the range)', 'CHECK': 'several reference ranges, not compared'}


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
    out, results = [], []
    i = 0
    while i < len(lines):
        row = parse_row(lines[i])
        if row is None:
            out.append(lines[i])
            i += 1
            continue
        # graded results list their other bands on the next lines
        extra, j = [], i + 1
        has_band_label = any(r['label'] and r['label'].lower() not in POPULATION_LABELS for r in row['ranges'])
        while has_band_label and j < len(lines) and j <= i + 6 and parse_row(lines[j]) is None:
            band = _band(lines[j])
            if band is None:
                break
            extra.append(band)
            j += 1
        row['status'], row['reference'] = judge(row, extra)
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
    outside = [r for r in unique if r['status'] in ('LOW', 'HIGH')]
    graded = [r for r in unique if r['status'] not in ('LOW', 'HIGH', 'IN RANGE', 'CHECK')]
    normal = [r for r in unique if r['status'] == 'IN RANGE']
    unclear = [r for r in unique if r['status'] == 'CHECK']

    def value(r):
        return f"{r['value_text']} {r['unit']}".strip()

    parts = [f"Summary of all lab results in {source_name}. Each result was compared with "
             f"its reference range by the app."]
    parts.append("Results outside the reference range: " + (
        '; '.join(f"{r['name']} {value(r)} is {r['status']} (reference {r['reference']})" for r in outside)
        if outside else 'none') + '.')
    if graded:
        parts.append("Graded results: " + '; '.join(
            f"{r['name']} {value(r)} is in the {r['status'].capitalize()} band ({r['reference']})" for r in graded) + '.')
    if normal:
        parts.append("Results within the reference range: " + '; '.join(
            f"{r['name']} {value(r)} (reference {r['reference']})" for r in normal) + '.')
    if unclear:
        parts.append("Results with several reference ranges, not compared: " + '; '.join(
            f"{r['name']} {value(r)} ({r['reference']})" for r in unclear) + '.')
    return '\n'.join(parts)
