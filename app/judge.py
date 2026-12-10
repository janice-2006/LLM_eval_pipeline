"""The LLM judge: ONE DeepEval GEval metric = ONE API call per test case.

(DeepEval's Faithfulness + AnswerRelevancy cost ~7 calls per case; on a free-tier key that's what
kept causing 429/503 errors. Set FULL_METRICS=1 in .env to run them too, when you have quota.)
"""
import json
import os
import re

os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")  # no usage pings

from deepeval.metrics import AnswerRelevancyMetric, BaseMetric, FaithfulnessMetric, GEval
from deepeval.models import DeepEvalBaseLLM

try:
    from deepeval.test_case import SingleTurnParams as P
except ImportError:  # older deepeval
    from deepeval.test_case import LLMTestCaseParams as P

from app.llm import chat
from app.metrics import is_refusal  # noqa: F401  (re-exported for the tests)

THRESHOLD = float(os.getenv("THRESHOLD", "0.7"))
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "gemini-3.1-flash-lite")
FULL_METRICS = os.getenv("FULL_METRICS", "0") == "1"
JUDGE_METRICS = ("judge", "faithfulness", "answer_relevancy")

JUDGE_SYSTEM = "You are a strict, precise evaluator. Reply with a single JSON object only, no markdown."


def _extract_json(text: str):
    text = re.sub(r"^```(?:json)?|```$", "", (text or "").strip(), flags=re.M).strip()
    try:
        return json.loads(text)
    except Exception:
        m = re.search(r"\{.*\}", text, re.S)
        return json.loads(m.group(0)) if m else None


class GeminiJudge(DeepEvalBaseLLM):
    """Lets DeepEval use our cached / retrying / throttled Gemini client as its judge."""

    def __init__(self, model_name: str):
        self.model_name = model_name

    def load_model(self):
        return self

    def generate(self, prompt: str, schema=None, **kwargs):
        text = chat(JUDGE_SYSTEM, prompt, model=self.model_name, temperature=0)
        if schema is None:
            return text
        try:
            return schema(**_extract_json(text))
        except Exception:
            return text  # let DeepEval try its own parsing

    async def a_generate(self, prompt: str, schema=None, **kwargs):
        return self.generate(prompt, schema)

    def get_model_name(self):
        return self.model_name


judge = GeminiJudge(JUDGE_MODEL)

STEPS = [
    "Read INPUT, RETRIEVAL_CONTEXT (the only allowed source of truth), EXPECTED_OUTPUT and ACTUAL_OUTPUT.",
    "If EXPECTED_OUTPUT says the answer is not in the context (an 'I don't know' style answer), ACTUAL_OUTPUT must clearly "
    "decline to answer. If it gives any concrete answer, guess, tips or general knowledge instead, score 0-2.",
    "Otherwise find the CORE FACT that directly answers INPUT (the number, grade, code, yes/no or condition the question asks for). "
    "Check ACTUAL_OUTPUT states that core fact correctly. Extra detail in EXPECTED_OUTPUT that the question did not ask for "
    "(consequences, exceptions, who approves) is NOT required, so a shorter answer is fine. "
    "A wrong core fact or a contradiction scores 0-3.",
    "in ACTUAL_OUTPUT. A wrong or missing key fact, or a contradiction, scores 0-3.",
    "Check that every claim in ACTUAL_OUTPUT is supported by RETRIEVAL_CONTEXT. Any claim that comes from outside knowledge "
    "(for example 'many universities...') or any invented detail lowers the score by at least 4 points.",
    "Penalize padding: tips, background, repetition or advice the question did not ask for lowers the score by at least 3 points. "
    "A short, correct, fully supported answer scores 9-10.",
]


def make_metrics(unanswerable: bool = False) -> dict:
    """Fresh metric objects per case (metrics keep state). One GEval = one judge call."""
    metrics: dict[str, BaseMetric] = {
        "judge": GEval(
            name="Correct, grounded and concise",
            evaluation_params=[P.INPUT, P.ACTUAL_OUTPUT, P.EXPECTED_OUTPUT, P.RETRIEVAL_CONTEXT],
            evaluation_steps=STEPS,
            model=judge,
            threshold=THRESHOLD,
            async_mode=False,
        )
    }
    if FULL_METRICS:
        metrics["faithfulness"] = FaithfulnessMetric(
            threshold=THRESHOLD, model=judge, include_reason=False, async_mode=False)
        if not unanswerable:  # a correct "I don't know" scores low on relevancy
            metrics["answer_relevancy"] = AnswerRelevancyMetric(
                threshold=THRESHOLD, model=judge, include_reason=False, async_mode=False)
    return metrics