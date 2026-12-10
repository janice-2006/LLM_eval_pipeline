"""THE one command: run every prompt version, compare them, and write the final report.

    python scripts/run_eval.py                      # v1, v2, v3 on data/golden.json -> runs/*.json + RESULTS.md
    python scripts/run_eval.py --versions v1 v3     # only some versions
    python scripts/run_eval.py --db                 # also log summaries to MySQL (for the dashboard)
    python scripts/run_eval.py --golden data/golden_ci.json

Safe to re-run any time: every API call is cached, so a rerun after a crash / quota error only
spends quota on the work that is still missing. No need to set PROMPT_VERSION - it loops itself.
"""
import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from deepeval.test_case import LLMTestCase

import compare as cmp
from app import llm
from app.judge import JUDGE_METRICS, JUDGE_MODEL, THRESHOLD, make_metrics
from app.metrics import deterministic_checks, is_refusal

RUNS = ROOT / "runs"


class QuotaStop(Exception):
    pass


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "no-commit"


def evaluate_case(item: dict, version: str) -> dict:
    unanswerable = item.get("type") == "unanswerable"
    rec = {"question": item["question"], "type": item.get("type", "normal")}
    try:
        out = llm.answer(item["question"], item["context"], version)
    except Exception as e:
        if llm.quota_exhausted():
            raise QuotaStop() from e
        return {**rec, "error": f"app: {type(e).__name__}: {str(e)[:150]}"}

    ans = out["answer"]
    det = deterministic_checks(item["question"], item["context"], ans, item["expected"],
                               item.get("must_include", []), unanswerable)
    refused = is_refusal(ans) if unanswerable else None
    rec.update({"answer": ans, "latency_ms": out["latency_ms"], "tokens": out["tokens"],
                **{k: v for k, v in det.items() if k != "failures"},
                "det_failures": det["failures"], "refused": refused})

    if det["failures"] or refused is False:
        rec["passed"] = False
        return rec

    tc = LLMTestCase(input=item["question"], actual_output=ans,
                     expected_output=item["expected"], retrieval_context=[item["context"]])
    for name, metric in make_metrics(unanswerable).items():
        try:
            metric.measure(tc)
        except Exception as e:
            if llm.quota_exhausted():
                raise QuotaStop() from e
            return {**rec, "error": f"judge/{name}: {type(e).__name__}: {str(e)[:150]}"}
        if metric.score is None:
            return {**rec, "error": f"judge/{name}: no score returned"}
        rec[name] = metric.score

    judge_ok = all(rec[n] >= THRESHOLD for n in JUDGE_METRICS if n in rec)
    rec["passed"] = (not det["failures"]) and judge_ok and (refused is not False)
    return rec


def run_version(version: str, data: list, commit: str) -> dict:
    print(f"\n=== prompt {version} | model {llm.MODEL} | judge {JUDGE_MODEL} ===")
    cases, quota_hit, stop_reason = [], False, None
    for i, item in enumerate(data, 1):
        try:
            rec = evaluate_case(item, version)
        except QuotaStop as e:
            quota_hit = True
            cause = e.__cause__
            stop_reason = f"{type(cause).__name__}: {cause}" if cause else "daily quota exhausted"
            print("\n!! daily quota used up - stopping. Progress is cached; rerun the same command after it resets.")
            break
        cases.append(rec)
        status = "ERROR" if "error" in rec else ("pass " if rec["passed"] else "FAIL ")
        print(f"  [{i}/{len(data)}] {status} {item['question'][:60]}")
        if "error" in rec:
            print(f"           {rec['error'][:110]}")
            print("           stopping this run; rerun after fixing the error (successful calls are cached)")
            break
    run = {"prompt_version": version, "model": llm.MODEL, "judge_model": JUDGE_MODEL, "git_commit": commit,
           "run_at": datetime.now().isoformat(timespec="seconds"), "threshold": THRESHOLD,
           "n_expected": len(data), "complete": (not quota_hit) and len(cases) == len(data)
           and all("error" not in c for c in cases), "stop_reason": stop_reason, "cases": cases}
    RUNS.mkdir(exist_ok=True)
    (RUNS / f"{version}.json").write_text(json.dumps(run, indent=2, ensure_ascii=False), encoding="utf-8")
    return run


def summarize(cases: list) -> list:
    """Rows of (metric, avg_score, pass_rate) for MySQL / the console."""
    ok = [c for c in cases if "error" not in c]
    rows = []

    def add(name, vals, passes):
        if vals:
            rows.append((name, mean(vals), sum(passes) / len(passes)))

    for m in JUDGE_METRICS:
        vals = [c[m] for c in ok if c.get(m) is not None]
        add(m, vals, [v >= THRESHOLD for v in vals])
    ref = [c["refused"] for c in ok if c.get("refused") is not None]
    add("refusal_rate", [float(r) for r in ref], ref)
    add("token_f1", [c["token_f1"] for c in ok], [c["token_f1"] >= 0.5 for c in ok])
    ans = [c for c in ok if c["type"] != "unanswerable"]
    add("must_include", [c["must_include"] for c in ans], [c["must_include"] == 1 for c in ans])
    add("concise", [float(c["concise"]) for c in ok], [c["concise"] for c in ok])
    add("overall_pass", [float(c["passed"]) for c in ok], [c["passed"] for c in ok])
    return rows


def log_to_mysql(run: dict):
    from sqlalchemy import create_engine, text
    ok = [c for c in run["cases"] if "error" not in c]
    if not ok:
        return
    base = {"run_at": datetime.fromisoformat(run["run_at"]).strftime("%Y-%m-%d %H:%M:%S"),
            "git_commit": run["git_commit"], "prompt_version": run["prompt_version"], "model": run["model"],
            "avg_latency_ms": mean(c["latency_ms"] for c in ok), "total_tokens": sum(c["tokens"] for c in ok)}
    rows = [{**base, "metric": n, "avg_score": a, "pass_rate": p} for n, a, p in summarize(run["cases"])]
    with create_engine(os.environ["DB_URL"]).begin() as conn:
        conn.execute(text("""INSERT INTO eval_runs (run_at, git_commit, prompt_version, model, metric, avg_score,
                             pass_rate, avg_latency_ms, total_tokens) VALUES (:run_at, :git_commit, :prompt_version,
                             :model, :metric, :avg_score, :pass_rate, :avg_latency_ms, :total_tokens)"""), rows)
    print(f"  logged {len(rows)} rows to MySQL for {run['prompt_version']}")


# ---------------- final report ----------------

def write_report(runs: list, comparisons: list, golden: str, path: Path):
    rng_ci = __import__("random").Random(cmp.SEED)
    L = ["# Evaluation results", "",
         f"- **App model:** `{runs[0]['model']}`  |  **Judge:** `{runs[0]['judge_model']}` (single DeepEval GEval call per case, threshold {THRESHOLD})",
         f"- **Dataset:** `{golden}`, {runs[0]['n_expected']} cases  |  **Commit:** `{runs[0]['git_commit'][:7]}`  |  **Run:** {runs[0]['run_at']}",
         f"- **Free checks (no LLM):** required facts, length limit, grounding in context. **LLM check:** the judge. "
         "A case passes only if both pass (and, for unanswerable cases, the model refused).", "",
         "## Prompt versions", "",
         "| Prompt | Pass rate (95% CI) | Judge avg | Token F1 | Avg words | Latency (ms) | Scored / errors |",
         "|---|---|---|---|---|---|---|"]
    for r in runs:
        ok = [c for c in r["cases"] if "error" not in c]
        if not ok:
            L.append(f"| {r['prompt_version']} | no scored cases | | | | | 0 / {len(r['cases'])} |")
            continue
        p = [int(c["passed"]) for c in ok]
        lo, hi = cmp.bootstrap_ci(p, rng_ci)
        jm = [c["judge"] for c in ok if c.get("judge") is not None]
        flag = "" if r["complete"] and len(ok) == r["n_expected"] else " (incomplete)"
        L.append(f"| {r['prompt_version']}{flag} | {mean(p):.0%} ({lo:.0%}-{hi:.0%}) | "
                 f"{mean(jm):.2f} | {mean(c['token_f1'] for c in ok):.2f} | {mean(c['words'] for c in ok):.0f} | "
                 f"{mean(c['latency_ms'] for c in ok):.0f} | {len(ok)} / {len(r['cases']) - len(ok)} |"
                 if jm else f"| {r['prompt_version']}{flag} | {mean(p):.0%} | n/a | | | | {len(ok)} |")

    L += ["", "## Pass rate by case type", "", "| Prompt | normal | tricky | unanswerable |", "|---|---|---|---|"]
    for r in runs:
        cells = []
        for t in ("normal", "tricky", "unanswerable"):
            c = [x for x in r["cases"] if "error" not in x and x["type"] == t]
            cells.append(f"{sum(x['passed'] for x in c)}/{len(c)}" if c else "-")
        L.append(f"| {r['prompt_version']} | " + " | ".join(cells) + " |")

    if comparisons:
        L += ["", "## Paired comparisons (same questions, McNemar exact test)", "",
              "| A -> B | Pass rate | Difference (95% CI) | Fixed / broke | p-value |", "|---|---|---|---|---|"]
        for c in comparisons:
            sig = "significant" if c["p"] < 0.05 else "not significant"
            L.append(f"| {c['a']} -> {c['b']} | {c['pass_rate_a']:.0%} -> {c['pass_rate_b']:.0%} | "
                     f"{c['diff']:+.0%} ({c['diff_ci'][0]:+.0%} to {c['diff_ci'][1]:+.0%}) | "
                     f"{c['fixed']} / {c['broke']} | {c['p']:.4f} ({sig}) |")
        L += ["", "Small sample warning: with ~36 cases only large differences reach significance."]

    L += ["", "## Failure analysis (first 5 failures per prompt)", ""]
    for r in runs:
        bad = [c for c in r["cases"] if "error" not in c and not c["passed"]]
        L.append(f"**{r['prompt_version']}** - {len(bad)} failing case(s)")
        for c in bad[:5]:
            why = c["det_failures"] or ([f"judge score {c['judge']:.2f} < {THRESHOLD}"] if c.get("judge") is not None else [])
            if c.get("refused") is False:
                why = ["should have refused but answered"] + why
            L.append(f"- *{c['question'][:80]}* - {'; '.join(why)[:160]}")
            L.append(f"  - answer: `{c['answer'][:140].replace(chr(10), ' ')}`")
        L.append("")

    L += ["## Infrastructure and model errors", ""]
    for r in runs:
        errors = [c for c in r["cases"] if "error" in c]
        L.append(f"**{r['prompt_version']}** - {len(errors)} case error(s)")
        if r.get("stop_reason"):
            L.append(f"- Stopped early: `{r['stop_reason']}`")
        for c in errors:
            L.append(f"- *{c['question'][:80]}* - `{c['error']}`")
        if not errors and not r.get("stop_reason"):
            L.append("- None.")
        L.append("")

    L += ["## Known limitations", "",
          "- Small dataset (drafted with an LLM from the regulations PDF, then verified by a human); results are indicative, not conclusive.",
          "- The judge is a small LLM from the same family as the app model, so it can share blind spots and favour its own style.",
          "- Free-tier infrastructure errors (429/503) are excluded from scores, not counted as quality failures.",
          "- Word-overlap checks can penalise correct paraphrases; they run alongside the judge, not instead of it.",
          "- Thresholds (60 words, 50% unsupported sentences, judge >= 0.7) are hand-chosen.", ""]
    path.write_text("\n".join(L), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--versions", nargs="+", default=["v1", "v2", "v3"])
    ap.add_argument("--golden", default=os.getenv("GOLDEN_FILE", "data/golden.json"))
    ap.add_argument("--db", action="store_true", help="also log summaries to MySQL")
    args = ap.parse_args()

    data = json.loads((ROOT / args.golden).read_text(encoding="utf-8"))
    commit = git_commit()
    runs = []
    for v in args.versions:
        runs.append(run_version(v, data, commit))
        if not runs[-1]["complete"]:
            break

    print("\n=== summary ===")
    for r in runs:
        for name, avg, pr in summarize(r["cases"]):
            if name in ("overall_pass", "judge", "refusal_rate"):
                print(f"  {r['prompt_version']:<4} {name:<13} avg={avg:.3f} pass_rate={pr:.0%}")
        errs = sum("error" in c for c in r["cases"])
        if errs:
            print(f"  {r['prompt_version']:<4} {errs} infra error(s) excluded - just rerun to fill them in (cached)")
        if r.get("stop_reason"):
            print(f"  {r['prompt_version']:<4} stopped: {r['stop_reason']}")
    print(f"  api calls this run: {llm.STATS['api_calls']}   served from cache: {llm.STATS['cache_hits']}")

    comparisons = []
    if len(runs) > 1 and all(r["complete"] for r in runs):
        _, base = cmp.load(runs[0]["prompt_version"])
        for r in runs[1:]:
            _, other = cmp.load(r["prompt_version"])
            res = cmp.analyze(runs[0], base, r, other)
            cmp.save(res)
            comparisons.append(res)

    if runs:
        write_report(runs, comparisons, args.golden, ROOT / "RESULTS.md")
        print("\nreport written to RESULTS.md")
    if args.db:
        for r in runs:
            if r["complete"]:
                log_to_mysql(r)
            else:
                print(f"  skipped incomplete {r['prompt_version']} run for MySQL")
    if not all(r["complete"] for r in runs):
        sys.exit(2)


if __name__ == "__main__":
    main()