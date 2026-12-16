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

# Tests with a number in their name, printed with a space: "CA 125", "Vitamin B 12", "T 4"
NAME_NUMBER = re.compile(r'\b(?:B (?:1|2|3|5|6|7|9|12)|[TC] [34]|CA (?:125|15|19|27|72)|CD (?:3|4|8|19|20))$')
# What can stand between two results of the same row: a unit or a flag, but not a word
UNIT = re.compile(r'\S*[%/]\S*|fl|pg|g|mg|ng|iu|sec|seconds|mm|cumm|ratio', re.I)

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


def _same_row_values(line: str, a: re.Match, b: re.Match) -> bool:
    """Two numbers with nothing but a unit or flag between them: "10.8 g/dL 13.1"."""
    return all(t.lower() in FLAGS or UNIT.fullmatch(t) for t in line[a.end():b.start()].split())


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
    named = [m for m in numbers if NAME_NUMBER.search(line[:m.end()])]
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

    name = line[:results[0].start()].strip() if before else line[:first_range['label_start']].strip()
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

    if len(results) > 1 and not unit:       # "10.8 g/dL 13.1": the unit follows the first value
        unit = next((t for t in line[results[0].end():result.start()].split()
                     if t.lower() not in FLAGS and not re.fullmatch(NUM, t)), '')

    return {'name': name, 'value': float(result.group()), 'value_text': ' and '.join(m.group() for m in results),
            'several_values': len(results) > 1,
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
        return 'CHECK', ' / '.join(b['text'] for b in bands)

    if len(ranges) == 1:
        return _status(row['value'], ranges[0]), ranges[0]['text']
    adult = [r for r in ranges if r['label'].lower() in ('adult', 'adults')]
    if adult:
        return _status(row['value'], adult[0]), adult[0]['text']
    # several ranges (e.g. male and female) and no way to tell which applies: don't guess
    return 'CHECK', ' / '.join(r['text'] for r in ranges)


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
              [r for r in banded if r['status'].lower() not in NORMAL_BANDS]
    graded = [r for r in banded if r['status'].lower() in NORMAL_BANDS]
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
    return '\n'.join(parts)
