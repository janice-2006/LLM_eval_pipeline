"""Deterministic (no-LLM) metrics: free, instant, and identical every run.

They complement the LLM judge instead of replacing it:
  - token_f1          : SQuAD-style word overlap with the expected answer (low precision = padding)
  - must_include      : are the key facts (numbers, grades, codes) actually in the answer?
  - conciseness       : is the answer way longer than it needs to be?
  - unsupported_ratio : share of answer sentences that aren't backed by the context or question
                        (catches "extra info" that DeepEval's faithfulness lets through)

Known limitation: word overlap misses paraphrases ("seventy five percent" vs "75%" is
handled for small numbers only). That's why these run ALONGSIDE the judge.
"""
import re
from collections import Counter

# ---- thresholds used by the CI gate (tune these, and say so in your README) ----
CONCISE_MIN_WORDS = 60      # any answer up to 60 words is fine
CONCISE_RATIO = 6           # ...or up to 6x the expected answer's length, whichever is bigger
SUPPORT_THRESHOLD = 0.5     # a sentence is "supported" if >= 50% of its content words appear in context/question
UNSUPPORTED_MAX = 0.5       # gate fails if more than half of the sentences are unsupported

# keeps "75%", "8.5", "a+", "21csc301j" as single tokens; splits "12-15" into 12, 15
TOKEN_RE = re.compile(r"[a-z0-9]+(?:[./][a-z0-9]+)*[%+]?")

NUMBER_WORDS = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6",
    "seven": "7", "eight": "8", "nine": "9", "ten": "10", "eleven": "11", "twelve": "12",
    "first": "1", "second": "2", "third": "3", "fourth": "4", "fifth": "5", "sixth": "6",
    "seventh": "7", "eighth": "8", "ninth": "9", "tenth": "10", "eleventh": "11", "twelfth": "12",
}

STOPWORDS = set("""
a an the and or but if then so of to in on at by for from with without as is are was were be been being
it its this that these those there here which who whom what when where why how do does did done
can could may might must shall should will would not no yes only also just than very more most
he she they them his her their you your we our i me my any all each every some such into over
under about after before during up down out per via etc
""".split())


def _norm(tok: str) -> str:
    tok = NUMBER_WORDS.get(tok, tok)
    tok = re.sub(r"^(\d+)(st|nd|rd|th)$", r"\1", tok)   # 8th -> 8
    tok = re.sub(r"^(\d+)\.0+$", r"\1", tok)             # 7.0 -> 7
    return tok


def tokens(text: str) -> list:
    text = (text or "").lower().replace("\u2019", "'")
    return [_norm(t) for t in TOKEN_RE.findall(text)]


def _stem(tok: str) -> str:
    """Very light plural stripping, only used for grounding: codes -> code."""
    if len(tok) > 4 and tok.endswith("s") and not tok.endswith("ss"):
        return tok[:-1]
    return tok


# ---------- 1. token F1 ----------

def token_f1(answer: str, expected: str) -> dict:
    a, e = tokens(answer), tokens(expected)
    overlap = sum((Counter(a) & Counter(e)).values())
    if not a or not e or overlap == 0:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    p, r = overlap / len(a), overlap / len(e)
    return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r)}


# ---------- 2. required facts ----------

def _contains(ans_toks: list, phrase: str) -> bool:
    p = tokens(phrase)
    n = len(p)
    return n > 0 and any(ans_toks[i:i + n] == p for i in range(len(ans_toks) - n + 1))


def must_include(answer: str, facts: list) -> dict:
    """Each fact is a phrase; 'no|not' means any one of the alternatives is enough."""
    if not facts:
        return {"score": 1.0, "missing": []}
    toks = tokens(answer)
    missing = [f for f in facts if not any(_contains(toks, alt) for alt in f.split("|"))]
    return {"score": 1 - len(missing) / len(facts), "missing": missing}


# ---------- 3. conciseness ----------

def conciseness(answer: str, expected: str) -> dict:
    words = len(tokens(answer))
    limit = max(CONCISE_MIN_WORDS, CONCISE_RATIO * len(tokens(expected)))
    return {"words": words, "limit": limit, "ok": words <= limit}


# ---------- 4. grounding ----------

def _sentences(text: str) -> list:
    text = re.sub(r"[*#>`_]", " ", text or "")              # strip markdown symbols
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [s.strip() for s in parts if s.strip()]


def unsupported_ratio(answer: str, context: str, question: str = "") -> dict:
    allowed = {_stem(t) for t in tokens(context) + tokens(question)}
    considered, unsupported = 0, []
    for s in _sentences(answer):
        content = [_stem(t) for t in tokens(s) if t not in STOPWORDS]
        if len(content) < 3:          # skip tiny fragments like "Code 9." or headers
            continue
        considered += 1
        support = sum(t in allowed for t in content) / len(content)
        if support < SUPPORT_THRESHOLD:
            unsupported.append((support, s))
    ratio = len(unsupported) / considered if considered else 0.0
    unsupported.sort()  # least supported first, so error messages show the worst offender
    return {"ratio": ratio, "unsupported": [s for _, s in unsupported], "sentences": considered}


# ---------- combined, used by tests and run_eval ----------

def is_refusal(text: str) -> bool:
    t = (text or "").lower().replace("\u2019", "'")  # handle curly apostrophes
    return "don't know" in t or "do not know" in t


def deterministic_checks(question, context, answer, expected, facts, unanswerable) -> dict:
    """Return every metric plus a list of human-readable gate failures."""
    f1 = token_f1(answer, expected)
    inc = must_include(answer, [] if unanswerable else facts)
    con = conciseness(answer, expected)
    # a refusal makes no claims, so there is nothing to ground
    # (a wrong refusal on an answerable question is caught by must_include instead)
    if is_refusal(answer):
        grd = {"ratio": 0.0, "unsupported": [], "sentences": 0}
    else:
        grd = unsupported_ratio(answer, context, question)

    failures = []
    if inc["score"] < 1.0:
        failures.append(f"missing required facts: {inc['missing']}")
    if not con["ok"]:
        failures.append(f"too long: {con['words']} words (limit {con['limit']})")
    if grd["ratio"] > UNSUPPORTED_MAX:
        failures.append(f"{grd['ratio']:.0%} of sentences not supported by context, e.g. {grd['unsupported'][0][:80]!r}")

    return {
        "token_f1": f1["f1"], "precision": f1["precision"], "recall": f1["recall"],
        "must_include": inc["score"], "words": con["words"], "concise": con["ok"],
        "unsupported_ratio": grd["ratio"], "failures": failures,
    }