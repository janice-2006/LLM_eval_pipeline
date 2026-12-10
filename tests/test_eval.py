"""CI gate: every golden case must pass, or the job fails and the PR is blocked.

Order per case:
  1. free deterministic checks (facts, length, grounding)  -> fail fast, no judge call spent
  2. refusal check for unanswerable cases
  3. LLM judge (one call)

Select cases with  -k t07  (ids look like t07-What attendance code ...).
CI points GOLDEN_FILE at a smaller file (data/golden_ci.json) to save quota.
"""
import json
import os
from pathlib import Path

import pytest
from deepeval import assert_test
from deepeval.test_case import LLMTestCase

from app.judge import is_refusal, make_metrics
from app.llm import answer
from app.metrics import deterministic_checks

ROOT = Path(__file__).resolve().parent.parent
GOLDEN = os.getenv("GOLDEN_FILE", "data/golden.json")
DATA = json.loads((ROOT / GOLDEN).read_text(encoding="utf-8"))
IDS = [f"t{i:02d}" for i, _ in enumerate(DATA, 1)]


@pytest.mark.parametrize("item", DATA, ids=IDS)
def test_golden(item):
    unanswerable = item.get("type") == "unanswerable"
    ans = answer(item["question"], item["context"])["answer"]

    det = deterministic_checks(item["question"], item["context"], ans, item["expected"],
                               item.get("must_include", []), unanswerable)
    if det["failures"]:
        pytest.fail("deterministic checks failed:\n  - " + "\n  - ".join(det["failures"])
                    + f"\n\nanswer was:\n{ans[:500]}")

    if unanswerable:
        assert is_refusal(ans), f"should have refused, got: {ans}"

    tc = LLMTestCase(input=item["question"], actual_output=ans,
                     expected_output=item["expected"], retrieval_context=[item["context"]])
    assert_test(tc, list(make_metrics(unanswerable).values()))