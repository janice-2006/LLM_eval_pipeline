# Evaluation results

- **App model:** `gemini-3.1-flash-lite`  |  **Judge:** `gemini-3.5-flash-lite` (single DeepEval GEval call per case, threshold 0.7)
- **Dataset:** `data/golden_ci.json`, 10 cases  |  **Commit:** `3746096`  |  **Run:** 2026-12-10T16:29:39
- **Free checks (no LLM):** required facts, length limit, grounding in context. **LLM check:** the judge. A case passes only if both pass (and, for unanswerable cases, the model refused).

## Prompt versions

| Prompt | Pass rate (95% CI) | Judge avg | Token F1 | Avg words | Latency (ms) | Scored / errors |
|---|---|---|---|---|---|---|
| v1 (incomplete) | 80% (40%-100%) | 1.00 | 0.39 | 23 | 3196 | 5 / 1 |

## Pass rate by case type

| Prompt | normal | tricky | unanswerable |
|---|---|---|---|
| v1 | 4/4 | 0/1 | - |

## Failure analysis (first 5 failures per prompt)

**v1** - 1 failing case(s)
- *Can a student with 70% attendance in a course write the end semester exam?* - missing required facts: ['10%']
  - answer: `A student with 70% attendance can only write the end semester exam if they are granted condonation of attendance by the Dean CET, following `

## Infrastructure and model errors

**v1** - 1 case error(s)
- *A student finishes B.Tech in 8 semesters with CGPA 8.3 but had an F grade in sem* - `app: InfraError: gemini-3.1-flash-lite still failing after 8 tries: InternalServerError`

## Known limitations

- Small dataset (drafted with an LLM from the regulations PDF, then verified by a human); results are indicative, not conclusive.
- The judge is a small LLM from the same family as the app model, so it can share blind spots and favour its own style.
- Free-tier infrastructure errors (429/503) are excluded from scores, not counted as quality failures.
- Word-overlap checks can penalise correct paraphrases; they run alongside the judge, not instead of it.
- Thresholds (60 words, 50% unsupported sentences, judge >= 0.7) are hand-chosen.
