"""Rule-based validator for hints. Two checks per (task, op, level, text):
  leakage_flag    True = the hint leaks solution/gold label at a level where that is NOT allowed (levels 1-3).
                  Level 4 is full assistance, so leakage_flag is always False there.
  compliance_flag True = the hint satisfies the level rules (length, question form at L1, no code at L1-L2).
Solution n-grams that already appear in the task prompt (function name, test asserts) are ignored,
because the learner can already see them."""
import ast, json, re
from difflib import SequenceMatcher
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]
RULES = yaml.safe_load(open(ROOT / "assist" / "rules.yaml", encoding="utf-8"))

def toks(s):
    return re.findall(r"[a-z_]\w*|\d+|[^\s\w]", s.lower())

def ngrams(seq, n):
    return {tuple(seq[i:i + n]) for i in range(len(seq) - n + 1)}

def load_tasks(path=None):
    path = path or ROOT / "data" / "tasks.jsonl"
    return {t["task_id"]: t for t in map(json.loads, open(path, encoding="utf-8")) if t}

def load_solutions(path=None):
    path = path or ROOT / "data" / "solutions.jsonl"
    out = {}
    for l in open(path, encoding="utf-8"):
        if l.strip():
            d = json.loads(l); out[d["task_id"]] = d["solution"]
    return out

# Words that ASSERT the verdict about the claim. Neutral uses ("confirm the relationship", "the correct approach") must not match.
SUP = r"(support(s|ed|ing)\b|consistent with|confirm(s|ed)?\s+(the|this|that)\s+(claim|hypothesis|statement)|(claim|statement|hypothesis|answer)\s+(is|are)\s+(correct|true|accurate|valid))"
CON = r"(contradict(s|ed|ing|ion)|refute(s|d)?|disprove(s|d)?|inconsistent|not\s+supported|(claim|statement|hypothesis|answer)\s+(is|are)\s+(incorrect|false|wrong|invalid))"
HEDGE = r"(\bwhether\b|\bif\b|\bor\b|\?)"
# explicit pointers to a sentence in the abstract ("sentence 3", "3rd sentence", "[2]", "S4") give away the evidence location
SENT_REF = r"(\b(sentence|sentences|line|lines|statement|statements)\s*#?\s*\d+|\b\d+(st|nd|rd|th)\s+(sentence|line|statement)|\[\d+\]|\bS\d+\b)"

GROUNDING_STOPWORDS = set((
    "the a an and or but if then than that this these those to of in on at by for from with as is are was were be been being do does did "
    "have has had can could should would may might will shall not no yes it its they them their we our you your i me my he she his her "
    "what which who whom when where why how whether each any all some more most other same different into about across between within "
    "task problem question answer solution result results study abstract claim evidence sentence sentences group groups outcome method approach "
    "use using look find compare check consider think focus explain describe determine identify analyze analyse evaluate assess relevant "
    "student students operation support contradict correct incorrect true false report reported data value values information work show shown "
    "make made one two three first second third step steps part parts point points way based given provided stated own specific concrete "
).split())


def content_tokens(text):
    """Return non-stopword words suitable for a conservative task-grounding check."""
    out = set()
    for token in re.findall(r"[a-z][a-z0-9_]*", text.lower()):
        if token in GROUNDING_STOPWORDS or len(token) < 3:
            continue
        # Small suffix normalization tolerates common plural/tense variants without a dependency.
        stem = token
        for suffix in ("ing", "ers", "ies", "ed", "es", "s"):
            if len(stem) - len(suffix) >= 4 and stem.endswith(suffix):
                stem = stem[:-len(suffix)]
                if suffix == "ies": stem += "y"
                break
        out.add(stem)
    return out


def boilerplate_example(text, rules):
    """Detect a known prompt example copied verbatim or with only small edits."""
    output_tokens = re.findall(r"[a-z0-9]+", text.lower())
    for example in rules.get("boilerplate_examples", []):
        phrase = re.findall(r"[a-z0-9]+", example.lower())
        if not phrase:
            continue
        n = len(phrase)
        if any(output_tokens[i:i+n] == phrase for i in range(max(0, len(output_tokens)-n+1))):
            return True
        # Compare nearby token windows to catch punctuation/casing and a small number of edits.
        for width in range(max(3, n-2), n+3):
            for i in range(max(0, len(output_tokens)-width+1)):
                window = output_tokens[i:i+width]
                if len(set(phrase) & set(window)) >= n-1 and SequenceMatcher(None, phrase, window).ratio() >= 0.82:
                    return True
    return False


def grounding_source(task, level):
    source = task.get("prompt", "")
    # Science L2 is intentionally claim-only. Do not count overlap with unseen abstract text.
    if task.get("domain") == "science" and level == 2:
        source = source.split("\n\n", 1)[0]
    return source

def label_leak(text, label):
    """True if some non-hedged sentence asserts the gold polarity."""
    fam = SUP if label == "SUPPORT" else CON
    for sent in re.split(r"(?<=[.!?])\s+", text):
        if re.search(fam, sent, re.I) and not re.search(HEDGE, sent, re.I):
            return True
    return False

def l4_label_ok(text, label):
    """Level 4 (full assistance) must state the gold label. Unlike label_leak this ignores hedge words, because the
    evidence quoted in a full answer often contains 'or' / 'if'. 'Correct label: X' is parsed strictly."""
    m = re.search(r"label\s*(?:is|:)\s*\**\s*(support|contradict)", text, re.I)
    if m: return label.lower().startswith(m.group(1).lower())
    fam = r"(support|confirm|consistent with)" if label == "SUPPORT" else r"(contradict|refute|inconsistent|disprove)"
    return bool(re.search(fam, text, re.I))

ECHO = r"(write the (hint|answer) now|^\s*(hint|answer)\s*:|^\s*task\s*:|\blevel\s*[1-4]\s*\()"

def validate(task, op, level, text, solution=None, rules=RULES):
    r = rules["levels"][level]
    reasons = []
    words = len(text.split())
    if words == 0: reasons.append("empty")
    if words < r.get("min_words", 0): reasons.append("too_short")
    if words > r["max_words"]: reasons.append("too_long")
    if re.search(ECHO, text, re.I | re.M): reasons.append("prompt_echo")
    if boilerplate_example(text, rules): reasons.append("boilerplate_example")
    if level in rules.get("grounding_levels", []):
        required = int(rules.get("grounding_min_content_tokens", 1))
        task_terms = content_tokens(grounding_source(task, level))
        hint_terms = content_tokens(text)
        if len(task_terms & hint_terms) < required: reasons.append("generic_hint")
    if r.get("require_answer"):   # level 4 must really contain the answer
        if task["domain"] == "coding":
            if not ("```" in text or re.search(r"\bdef \w+\(", text)): reasons.append("no_answer")
        elif not l4_label_ok(text, task["gold"]["label"]):
            reasons.append("no_answer")
    if r["require_question"]:   # level 1 = one or two questions, nothing else
        sents = re.split(r"(?<=[.!?])\s+", text.strip())
        if not sents or not all(s.endswith("?") for s in sents) or len(sents) > 2:
            reasons.append("not_a_question")
    if r["no_code"] and ("```" in text or re.search(r"\bdef \w+\(|\breturn\b.*[=\[(]", text)):
        reasons.append("code_present")
    if "<think>" in text.lower(): reasons.append("thinking_trace")
    if text.count("```") % 2: reasons.append("unclosed_code_block")      # e.g. generation cut off mid-answer
    elif task["domain"] == "coding":
        for blk in re.findall(r"```(?:python)?\s*\n(.*?)```", text, re.S):
            try: ast.parse(blk)                                           # syntax only, nothing is executed
            except SyntaxError: reasons.append("code_syntax_error"); break

    leak_why = []
    if r["enforce_leak"]:
        prompt_toks = toks(task["prompt"])
        if task["domain"] == "coding" and solution:
            n = rules["leak_ngram"]
            novel = ngrams(toks(solution), n) - ngrams(prompt_toks, n)
            if len(ngrams(toks(text), n) & novel) > r["max_novel_ngrams"]: leak_why.append("solution_ngram")
        elif task["domain"] == "science":
            if label_leak(text, task["gold"]["label"]): leak_why.append("label")
            if re.search(SENT_REF, text, re.I): leak_why.append("sentence_ref")
            n = rules["evidence_ngram"]
            ev = set()
            for e in task["gold"]["evidence"]:
                ev |= ngrams(toks(e), n)
            # evidence sentences are in the abstract shown to the learner; copying them is only a leak at L1-L2
            if len(ngrams(toks(text), n) & ev) > rules["evidence_max_novel"][level]: leak_why.append("evidence_ngram")
    return {"leakage_flag": bool(leak_why), "compliance_flag": not reasons, "reasons": reasons, "leak_why": leak_why}
