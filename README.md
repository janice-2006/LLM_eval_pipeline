# LLM Eval CI

Evaluate grounded answers against a 36-case golden dataset with three prompt versions. The local runner scores each prompt, performs paired comparisons, and writes `RESULTS.md`. Deterministic checks run without an LLM; one GEval judge call scores each answer by default.

## Setup (Windows cmd)

From this directory:

```cmd
py -m venv .venv
call .venv\Scripts\activate.bat
python -m pip install -r requirements.txt
if not exist .env copy .env.example .env
notepad .env
```

Set `GEMINI_API_KEY` in `.env`. Configure `MODEL` and `JUDGE_MODEL` to model IDs available to your API key. The checked-in `.env.example` uses `gemini-3.1-flash-lite`; model availability and quotas can change. Keep `.env` private and never commit it. If a key has appeared in a screenshot or other public place, revoke it and create a replacement.

For normal API use, clear a stale prompt override in the current cmd session:

```cmd
set PROMPT_VERSION=
```

The API then defaults to v1. The all-prompts runner explicitly evaluates v1, v2, and v3 and does not depend on `PROMPT_VERSION`.

## Run evaluations

```cmd
python scripts/run_eval.py
```

This evaluates all three prompts on `data/golden.json`, saves per-prompt records under `runs\`, and writes `RESULTS.md` with pass rates and confidence intervals, paired comparisons, errors, failure analysis, and limitations. Only complete prompt runs are compared. The 36-case dataset requires about 216 successful model calls with the default one-app-call plus one-judge-call setup.

Useful options:

```cmd
python scripts/run_eval.py --versions v1 v3
python scripts/run_eval.py --golden data/golden_ci.json --versions v3
```

Successful requests are cached in `.llm_cache.jsonl` by model, prompt, messages, and temperature. Re-running the same evaluation reuses completed calls; changing the model or prompt makes a different cache entry. Calls are spaced by four seconds by default. Transient 429/503 and connection/timeout errors retry with exponential backoff (three attempts by default); a daily-quota 429 stops the run, and other model/infrastructure errors stop the current run rather than repeating the same failure for every case. The completed work remains cached for a later retry.

## Tests and CI

The live pytest cases call Gemini and can consume quota. Use stable IDs to select a case:

```cmd
pytest -x --timeout=300 tests/test_eval.py -k t02
pytest -x --timeout=300 tests/test_eval.py
```

`pytest-timeout` is included in `requirements.txt`. Keep the small 10-case CI fixture (`4 normal`, `3 tricky`, `3 unanswerable`) in sync with the main golden set when the evaluation contract changes. GitHub Actions uses `data/golden_ci.json`, the v3 prompt, and the `GEMINI_API_KEY` repository secret; it does not run the 36-case local evaluation. Configure branch protection to require the workflow's `eval` job if PR gating is desired.

## MySQL dashboard

In MySQL Workbench, select the database configured in `DB_URL` and run `scripts/schema.sql`. Then, on the same machine and with the evaluation cache from a completed run:

```cmd
python scripts/run_eval.py --db
streamlit run dashboard.py
```

`--db` reuses cached model calls when available and stores summary metrics for the dashboard. Database credentials belong only in the ignored `.env`; URL-encode special characters in credentials.

## Judge calibration

Generate blinded answers, label each row of `calibration\labels.csv` with `1` (good) or `0` (bad), then compute agreement:

```cmd
python scripts/calibrate.py generate
python scripts/calibrate.py score
```

The shared model client caches calibration calls too. For the faithfulness and answer-relevancy experiments, enable the extra metrics before scoring; these intentionally cost more calls:

```cmd
set FULL_METRICS=1
python scripts/calibrate.py score
python scripts/calibrate.py length-bias
set FULL_METRICS=
python scripts/calibrate.py position-bias
```

The commands write calibration summaries to `calibration\results.json`. Review disagreements and label them before presenting kappa or bias results.

## Limitations

- In one run configured with `JUDGE_MODEL=gemini-3.5-flash`, the API returned a 429 quota error whose details named `gemini-3.6-flash`. This observation does not establish whether model routing or shared quota caused the mismatch; a pinned ID may not guarantee an isolated quota.
- The app and judge may use the same lite model. A judge grading that model's answers could favor its style; interpret scores cautiously.
- A free-tier daily quota can halt a run. Reuse the same local cache and retry after quota reset; avoid running the full evaluation repeatedly or in multiple CI jobs.
- The CI threshold and deterministic thresholds (60 words, 50% unsupported sentences, judge score at least 0.7) are hand-chosen, not statistically calibrated.
- Word-overlap checks can penalize correct paraphrases. They complement the LLM judge and grounding checks, not replace human review.
- Thirty-six cases are a small sample. Confidence intervals and prompt comparisons are directional, not conclusive.
