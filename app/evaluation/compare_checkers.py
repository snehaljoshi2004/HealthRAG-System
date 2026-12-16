"""Compare ways to check whether an answer is really supported by the passage it cites.

A citation only shows where an answer claims to come from. llama3.2:3b answered "What is arterial
hypertension?" with "reduced glomerular filtration [4]": passage 4 lists both as signs of a kidney
disease, but doesn't say that one is the other. This test asks several checkers the same thing
about sentences whose truth is known, before one of them is trusted in the app:
  - caught:       false sentences that the checker flags (higher is better)
  - false alarms: true sentences that it flags as well (lower is better)

The sentences are written by hand from the passages in app/data/raw, worded the way an LLM answers.
Each false one is a mistake of a kind LLMs make: a neighbour from the same list, two things swapped,
another number, a claim turned around, or something added that the passage doesn't say.

Run from the project root (needs internet the first time, to download the models; the LLM is
skipped if it isn't running):
    python -m app.evaluation.compare_checkers
    python -m app.evaluation.compare_checkers --only llm llm-quote
Another LLM: set LLM_MODEL (and LLM_BASE_URL) as for the app.
The models run on the CPU, because that is what a free server has. Nothing is saved.
"""
import argparse
import logging
import re
import time

from app.evaluation.benchmark import index_without_uploads, normalize

# (words that identify the passage, true sentences, false sentences)
CASES = [
    ("positive Babinski sign and brisk reflexes",
     ["A positive Babinski sign together with muscle atrophy in the same limb is most characteristic of ALS."],
     ["Muscle atrophy and fasciculations are upper motor neuron signs."]),
    ("cranial nerve VI) is a motor nerve",
     ["The abducens nerve controls the lateral rectus muscle, which moves the eye outwards."],
     ["The abducens nerve controls the medial rectus muscle."]),
    ("initial management of acute pulmonary edema",
     ["Acute pulmonary edema is first treated with oxygen and diuretics."],
     ["Acute pulmonary edema is first treated with antibiotics."]),
    ("Fluent (Wernicke's) aphasia is caused by",
     ["Wernicke's area lies in the posterior part of the superior temporal gyrus."],
     ["Wernicke's aphasia is caused by a lesion in the frontal lobe."]),
    ("commonly produce crossed syndromes",
     ["Lesions in the pons can cause facial palsy on the same side and hemiparesis on the opposite side."],
     ["Lesions in the pons cause facial palsy and hemiparesis on the same side of the body."]),
    ("is also a diagnostic criterion",
     ["An HbA1c of 6.5% or higher is one of the criteria for diagnosing diabetes."],
     ["An HbA1c of 5.5% or higher is one of the criteria for diagnosing diabetes."]),
    ("28-day mortality rate of 20",
     ["About 20% or more of patients with ACLF die within 28 days."],
     ["The 28-day mortality of ACLF is 5% or less."]),
    ("distinction between central and peripheral facial palsy",
     ["A central facial lesion usually spares the forehead."],
     ["A peripheral facial nerve lesion usually spares the forehead."]),
    ("Radionuclide-labeled RBC scintigraphy",
     ["RBC scintigraphy can detect bleeding as slow as 0.04 mL/min."],
     ["RBC scintigraphy only detects bleeding faster than 0.4 mL/min."]),
    ("classic triad of severe aortic stenosis",
     ["Angina, syncope and dyspnea are the classic triad of severe aortic stenosis."],
     ["Angina, syncope and fever are the classic triad of severe aortic stenosis."]),
    ("If the person is unconscious or unable to swallow",
     ["If no intravenous access is possible, 1 mg of glucagon can be given intramuscularly."],
     ["An unconscious person with hypoglycemia should be given 1 mg of glucose by mouth."]),
    ("most commonly injured organ in blunt abdominal trauma",
     ["In blunt abdominal trauma, the spleen is the organ injured most often."],
     ["In blunt abdominal trauma, the liver is the organ injured most often."]),
    ("first-in-class angiotensin receptor",
     ["LCZ696 combines the neprilysin inhibitor sacubitril with the angiotensin receptor blocker valsartan."],
     ["Valsartan is a neprilysin inhibitor.",
      "LCZ696 is the first treatment for patients with type 2 diabetes."]),
    ("also known as Devic's disease",
     ["Neuromyelitis optica mainly affects the optic nerves and the spinal cord."],
     ["Optic neuritis is acute transverse myelitis."]),
    ("highly characteristic, though not exclusive, manifestation",
     ["Facial palsy on both sides should prompt testing for Lyme disease."],
     ["Bell's palsy typically affects both sides of the face."]),
    ("most common presentation of common peroneal nerve injury",
     ["Injury of the common peroneal nerve typically causes foot drop."],
     ["Injury of the common peroneal nerve typically causes weakness of the hand."]),
    ("dose-dependently inhibit the two highly homologous",
     ["Metyrapone lowers the production of cortisol and aldosterone."],
     ["Metyrapone increases the production of cortisol."]),
    ("positive Romberg sign indicates sensory ataxia",
     ["A positive Romberg sign points to a problem with proprioception."],
     ["A positive Romberg sign indicates a lesion of the cerebellum."]),
    ("When spinal cord compression is suspected",
     ["MRI is the preferred imaging method when spinal cord compression is suspected."],
     ["CT is the preferred imaging method when spinal cord compression is suspected."]),
    ("after the Chernobyl nuclear accident were virtually all",
     ["About 95% of the thyroid tumours found after Chernobyl were papillary carcinomas."],
     ["About 95% of people exposed at Chernobyl developed a thyroid tumour."]),
    ("If untreated, strep throat can cause",
     ["Untreated strep throat can lead to rheumatic fever."],
     ["Untreated strep throat can lead to lung cancer.", "Rheumatic fever is an inflammation of the kidney."]),
    ("Patients with type II have the best response",
     ["Patients with type III achalasia respond worst to treatment."],
     ["Patients with type I achalasia have the best response, 96%."]),
    ("goal for most adults with diabetes is an A1C",
     ["Most adults with diabetes should aim for an A1C below 7%."],
     ["An A1C below 7% means that a person does not have diabetes."]),
    ("Weber syndrome is a midbrain stroke",
     ["Weber syndrome is a stroke in the midbrain."],
     ["Weber syndrome is treated with thrombolysis within 4.5 hours."]),
    ("most common early symptom is ipsilateral sensorineural hearing loss",
     ["The most common early symptom of an acoustic neuroma is hearing loss on the same side."],
     ["The most common early symptom of an acoustic neuroma is facial weakness."]),
    # Slovenian. The first false sentence is llama3.2:3b's real answer (Dec 16).
    ("arterijska hipertenzija",
     ["Pri akutnem glomerulonefritičnem sindromu je glomerulna filtracija zmanjšana."],
     ["Arterijska hipertenzija je zmanjšana glomerulna filtracija."]),
    ("ki jo narekuje sinusni vozel",
     ["Sinusni vozel običajno narekuje od 60 do 80 utripov na minuto."],
     ["Lastna frekvenca prekatov je od 60 do 80 utripov na minuto."]),
    ("ta količnik imenujemo srčni indeks",
     ["Normalni srčni indeks v mirovanju je od 2,6 do 4,2 l/min/m²."],
     ["Srčni indeks je minutni volumen srca, deljen s telesno maso."]),
    ("Cilj paliativne oskrbe je",
     ["Cilj paliativne oskrbe je boljša kakovost življenja bolnikov in njihovih bližnjih."],
     ["Cilj paliativne oskrbe je ozdravitev kronične bolezni."]),
    ("Okužba s citomegalovirusom je pomemben dejavnik",
     ["Valganciklovir se uporablja za preprečevanje citomegalovirusne okužbe po presaditvi."],
     ["Valganciklovir se uporablja za zdravljenje srčnega popuščanja."]),
    ("Z dvoprekatnim spodbujanjem naj bi zdravili",
     ["Bolniki z levokračničnim blokom se bolje odzivajo na dvoprekatno spodbujanje."],
     ["Bolniki z desnokračničnim blokom se bolje odzivajo na dvoprekatno spodbujanje."]),
]
SLOVENIAN = re.compile(r"[čšž]| je | se ", re.I)
REAL_MISTAKE = "Arterijska hipertenzija je zmanjšana glomerulna filtracija."


def load_cases(passages):
    """One row per sentence, with the whole passage as the app would cite it."""
    rows = []
    for words, true, false in CASES:
        found = [p for p in passages if normalize(words) in normalize(p)]
        if not found:
            raise ValueError(f"No passage contains: {words}")
        rows += [{"claim": c, "passage": found[0], "true": ok} for ok, group in ((True, true), (False, false)) for c in group]
    return rows


def windows(passage, sizes=(1, 3, 6)):
    """The passage in overlapping pieces of 1, 3 and 6 sentences or list items. These models compare
    two short texts and read at most 512 tokens, so a fact in the middle of a long passage would be
    lost. The bigger pieces keep a list together with the sentence that introduces it."""
    text = re.sub(r"\n\s*(?=[•\-*–]\s)|\n\s*\n", "\x00", passage)      # a list item or a paragraph starts
    text = re.sub(r"(?<=[.!?:])\s+(?=[A-ZČŠŽ(“\"])", "\x00", text)      # a sentence starts
    parts = [re.sub(r"\s+", " ", p).strip() for p in text.split("\x00")]
    parts = [p for p in parts if re.search(r"\w", p)]
    pieces = []
    for size in sizes if parts else ():
        for start in range(0, max(len(parts) - size, 0) + 1):
            pieces.append(" ".join(parts[start:start + size]))
    return list(dict.fromkeys(pieces))


# ---------- The checkers. Each returns how well the passage supports the sentence, 0 to 1 ----------

class SharedWords:
    """No model: how many words of the sentence are in the passage. Any model has to beat this."""
    size = "none"

    def score(self, claim, passage):
        words = set(re.findall(r"\w{3,}", claim.lower()))
        return len(words & set(re.findall(r"\w{3,}", passage.lower()))) / max(len(words), 1)


class EntailmentModel:
    """A small model trained to decide whether one text follows from another."""

    def __init__(self, name):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForSequenceClassification.from_pretrained(name).float().eval()
        self.size = f"{sum(p.numel() for p in self.model.parameters()) / 1e6:.0f}M"
        labels = {str(label).lower(): int(i) for i, label in self.model.config.id2label.items()}
        self.entailment = next(i for label, i in labels.items() if label.startswith("entail"))

    def score(self, claim, passage):
        import torch
        pieces, best = windows(passage), 0.0
        for i in range(0, len(pieces), 16):
            batch = pieces[i:i + 16]
            inputs = self.tokenizer(batch, [claim] * len(batch), truncation="only_first", max_length=512,
                                    padding=True, return_tensors="pt")
            with torch.no_grad():
                best = max(best, float(self.model(**inputs).logits.softmax(-1)[:, self.entailment].max()))
        return best


class AskLLM:
    """The app's own LLM, asked again whether the passage says it. Nothing to download."""
    PROMPT = ("Passage:\n{passage}\n\nSentence to check:\n{claim}\n\n"
              "Is the sentence supported by the passage? The sentence may use other words than the passage. "
              "Reply with one line: \"VERDICT: YES\" or \"VERDICT: NO\".")

    def __init__(self):
        from app.generation.generator import AnswerGenerator
        generator = AnswerGenerator()
        # Groq's free tier allows only a few questions per minute: wait as long as it asks, then go on
        self.client = generator.client.with_options(max_retries=10)
        self.model = self.size = generator.model
        self.unclear = []

    @staticmethod
    def verdict(reply):
        """True, False, or None if the reply gives no clear verdict. The last one counts, and only
        after the word VERDICT: a quote before it can contain "no" itself."""
        reply = re.sub(r"<think>.*?(</think>|$)", "", reply, flags=re.DOTALL)
        found = re.findall(r"verdict\W*(yes|no)\b", reply.lower()) or re.findall(r"^\W*(yes|no)\W*$", reply.lower())
        return found[-1] == "yes" if found else None

    def score(self, claim, passage):
        reply = self.client.chat.completions.create(
            model=self.model, temperature=0,
            messages=[{"role": "user", "content": self.PROMPT.format(passage=passage, claim=claim)}])
        text = (reply.choices[0].message.content or "") if reply.choices else ""
        verdict = self.verdict(text)
        if verdict is None:     # no warning without a reason, but say so below the table
            self.unclear.append(text)
            return 0.5
        return float(verdict)


class QuoteFirst(AskLLM):
    """The same, but the LLM has to find the place in the passage before it decides."""
    PROMPT = ("Passage:\n{passage}\n\nSentence to check:\n{claim}\n\n"
              "Is the sentence supported by the passage? The sentence may use other words than the passage.\n"
              "Reply with exactly three lines:\n"
              "QUOTE: the words of the passage that are closest to the sentence\n"
              "COMPARE: in at most 20 words, whether the quote says the same (same subject, same numbers, same direction)\n"
              "VERDICT: YES or NO")


CHECKERS = {
    "words": SharedWords,
    "llm": AskLLM,
    "llm-quote": QuoteFirst,
    "minilm": lambda: EntailmentModel("MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli"),
    "mdeberta": lambda: EntailmentModel("MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"),
}


# ---------- Scoring ----------

def count(rows, scores, cutoff):
    """(false sentences caught, true sentences flagged) when everything below the cutoff is flagged."""
    flagged = [s < cutoff for s in scores]
    return (sum(f for f, r in zip(flagged, rows) if not r["true"]), sum(f for f, r in zip(flagged, rows) if r["true"]))


def best_cutoff(rows, scores):
    """The cutoff that separates true from false best: share caught minus share of false alarms."""
    false = max(sum(not r["true"] for r in rows), 1)
    true = max(sum(r["true"] for r in rows), 1)
    def gain(cutoff):
        caught, alarms = count(rows, scores, cutoff)
        return caught / false - alarms / true
    values = sorted(set(scores))
    middles = [(a + b) / 2 for a, b in zip(values, values[1:])]
    return max([0.5] + middles, key=gain)


def cross_checked(rows, scores):
    """Choose the cutoff on one half of the sentences and count on the other half, both ways round.
    A cutoff chosen and counted on the same sentences would look better than it is."""
    halves = [[i for i in range(len(rows)) if i % 4 in pick] for pick in ((0, 1), (2, 3))]
    caught = alarms = 0
    for here, there in (halves, halves[::-1]):
        cutoff = best_cutoff([rows[i] for i in here], [scores[i] for i in here])
        c, a = count([rows[i] for i in there], [scores[i] for i in there], cutoff)
        caught, alarms = caught + c, alarms + a
    return caught, alarms


def main():
    parser = argparse.ArgumentParser(description="Compare checkers of cited answers")
    parser.add_argument("--only", nargs="+", choices=list(CHECKERS), default=list(CHECKERS), help="checkers to test")
    args = parser.parse_args()
    logging.disable(logging.INFO)

    with index_without_uploads() as retriever:
        rows = load_cases([c["text"] for c in retriever.chunks])
    false, true = sum(not r["true"] for r in rows), sum(r["true"] for r in rows)
    print(f"\n{len(rows)} sentences: {true} true, {false} false\n")

    results = {}
    for name in args.only:
        print(f"Testing {name} ...", flush=True)
        try:
            checker = CHECKERS[name]()
            checker.score(rows[0]["claim"], rows[0]["passage"])         # warm-up, not timed
            unclear = getattr(checker, "unclear", [])
            unclear.clear()
            start = time.perf_counter()
            scores = [checker.score(r["claim"], r["passage"]) for r in rows]
            results[name] = (checker.size, scores, (time.perf_counter() - start) * 1000 / len(rows))
            if unclear:
                print(f"  {len(unclear)} replies without a clear verdict (not flagged), e.g. {unclear[0][:150]!r}")
        except Exception as e:      # one model that can't be loaded must not stop the others
            print(f"  not tested: {e.__class__.__name__}: {str(e)[:200]}")
    if not results:
        return

    real = next(i for i, r in enumerate(rows) if r["claim"] == REAL_MISTAKE)
    print(f"\n| {'Checker':9} | {'Size':16} | Caught (0.5) | False alarms (0.5) | Caught (tuned) | False alarms (tuned) | Slovenian (0.5)  | Real mistake | Time    |")
    print(f"|{'-' * 11}|{'-' * 18}|{'-' * 14}|{'-' * 20}|{'-' * 16}|{'-' * 22}|{'-' * 18}|{'-' * 14}|{'-' * 9}|")
    for name, (size, scores, ms) in results.items():
        caught, alarms = count(rows, scores, 0.5)
        tuned_caught, tuned_alarms = cross_checked(rows, scores)
        slovenian = [(r, s) for r, s in zip(rows, scores) if SLOVENIAN.search(r["claim"])]
        sl_caught, sl_alarms = count(*zip(*slovenian), 0.5)
        print(f"| {name:9} | {size[:16]:16} | {f'{caught}/{false}':>12} | {f'{alarms}/{true}':>18} | {f'{tuned_caught}/{false}':>14} "
              f"| {f'{tuned_alarms}/{true}':>20} | {f'{sl_caught} caught, {sl_alarms} f.a.':16} | {'caught' if scores[real] < 0.5 else 'missed':12} | {ms:4.0f} ms |")
    print("\nf.a. = false alarms. 0.5 = flagged when the support is below one half; tuned = the limit is chosen on half of the sentences and counted on the others.")

    print("\nSupport given to each sentence (T = true, should be high; F = false, should be low)")
    print("     " + "".join(f"{name:>10}" for name in results))
    for i, row in enumerate(rows):
        language = "sl" if SLOVENIAN.search(row["claim"]) else "en"
        print(f"{'T' if row['true'] else 'F'} {language} " + "".join(f"{scores[i]:10.2f}" for _, scores, _ in results.values()) + f"   {row['claim'][:90]}")


if __name__ == "__main__":
    main()
