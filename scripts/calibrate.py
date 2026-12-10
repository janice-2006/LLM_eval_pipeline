"""Phase 7: is the LLM judge trustworthy?

Steps (run from project root):
  1. python scripts/calibrate.py generate       -> answers from v1 + v2 prompts into calibration/labels.csv
  2. open labels.csv in Excel, fill human_label with 1 (good) or 0 (bad) for EVERY row, save as CSV
  3. python scripts/calibrate.py score          -> judge scores + Cohen's kappa + disagreements
  4. python scripts/calibrate.py length-bias    -> does padding a good answer with fluff fool the judge?
  5. python scripts/calibrate.py position-bias  -> does swapping answer order flip the judge's verdict?

labels.csv has no judge scores and no prompt version, so you label blind.
"""
import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix
from deepeval.test_case import LLMTestCase

from app.llm import chat_full, MODEL
from app.judge import FULL_METRICS, make_metrics, THRESHOLD, JUDGE_MODEL

CAL = ROOT / "calibration"
LABELS = CAL / "labels.csv"        # what you label
KEY = CAL / "key.csv"              # hidden: which prompt version made each answer
JUDGED = CAL / "judged.csv"        # labels + judge scores
RESULTS = CAL / "results.json"     # numbers for your README

FLUFF = (
    " It is also worth noting that institutions generally review policies like this "
    "periodically to make sure they stay relevant. Students are encouraged to stay "
    "informed about academic matters and to consult official sources whenever in doubt."
)


# ---------- helpers ----------

def chat(system: str, user: str, model: str = MODEL, temperature=None) -> str:
    temp = 0.0 if temperature is None else temperature
    return chat_full(system, user, model=model, temperature=temp)["text"]


def user_msg(question: str, context: str) -> str:
    return f"Context:\n{context}\n\nQuestion: {question}"


def judge_scores(question, context, expected, answer, unanswerable) -> dict:
    tc = LLMTestCase(input=question, actual_output=answer,
                     expected_output=expected, retrieval_context=[context])
    out = {}
    for name, metric in make_metrics(unanswerable).items():
        metric.measure(tc)
        out[name] = metric.score
    return out


def judge_pass(scores: dict) -> int:
    vals = [v for v in scores.values() if v is not None and not pd.isna(v)]
    return int(bool(vals) and all(v >= THRESHOLD for v in vals))


def save_results(section: str, data: dict):
    results = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
    results[section] = data
    RESULTS.write_text(json.dumps(results, indent=2))


def kappa_label(k: float) -> str:
    if k < 0.2:
        return "slight/poor - judge is basically unreliable"
    if k < 0.4:
        return "fair - weak, don't trust it alone"
    if k < 0.6:
        return "moderate - usable with spot checks"
    if k < 0.8:
        return "substantial - good"
    return "almost perfect"


# ---------- step 1: generate ----------

def cmd_generate(args):
    if LABELS.exists() and not args.force:
        sys.exit(f"{LABELS} already exists (it may have your labels!). Use --force to overwrite.")

    data = json.loads((ROOT / "data" / "golden.json").read_text(encoding="utf-8"))
    rows = []
    for version in args.versions:
        path = ROOT / "prompts" / f"{version}.txt"
        if not path.exists():
            sys.exit(f"missing {path} - create it first")
        system = path.read_text(encoding="utf-8")
        for qid, item in enumerate(data):
            print(f"  [{version}] {item['question'][:60]}")
            rows.append({
                "qid": qid,
                "prompt_version": version,
                "question": item["question"],
                "context": item["context"],
                "expected": item["expected"],
                "type": item.get("type", "normal"),
                "answer": chat(system, user_msg(item["question"], item["context"])),
            })

    random.seed(42)
    random.shuffle(rows)  # so you can't tell v1 from v2 while labeling
    df = pd.DataFrame(rows)
    df.insert(0, "id", range(1, len(df) + 1))

    CAL.mkdir(exist_ok=True)
    df[["id", "qid", "prompt_version"]].to_csv(KEY, index=False)
    labels = df[["id", "question", "context", "expected", "type", "answer"]].copy()
    labels["human_label"] = ""
    labels.to_csv(LABELS, index=False, encoding="utf-8-sig")  # utf-8-sig = Excel-friendly
    print(f"\nwrote {len(df)} rows to {LABELS}")
    print("now fill human_label with 1 (good) / 0 (bad) for every row, BEFORE running score.")


# ---------- step 2: score + kappa ----------

def cmd_score(args):
    if not LABELS.exists():
        sys.exit(f"{LABELS} not found - run `python scripts/calibrate.py generate` first")
    labels = pd.read_csv(LABELS, encoding="utf-8-sig")
    if labels.empty or "human_label" not in labels:
        sys.exit("labels.csv is empty or missing human_label")
    human_labels = pd.to_numeric(labels["human_label"], errors="coerce")
    invalid = human_labels.isna() | ~human_labels.isin([0, 1])
    if invalid.any():
        missing = labels.loc[invalid, "id"].tolist()
        sys.exit(f"human_label must be 0 or 1 for every row; check ids {missing}")
    labels["human_label"] = human_labels.astype(int)

    out = []
    for _, r in labels.iterrows():
        print(f"  judging id {r['id']} (cached calls are reused)")
        scores = judge_scores(r["question"], r["context"], r["expected"],
                              r["answer"], r["type"] == "unanswerable")
        out.append({**r.to_dict(),
                    "judge": scores.get("judge"),
                    "faithfulness": scores.get("faithfulness"),
                    "answer_relevancy": scores.get("answer_relevancy"),
                    "judge_label": judge_pass(scores)})
        pd.DataFrame(out).to_csv(JUDGED, index=False)

    df = pd.DataFrame(out)
    human, judge = df["human_label"], df["judge_label"]
    agreement = (human == judge).mean()

    if human.nunique() < 2:
        print("\nwarning: all your labels are the same, kappa is meaningless. add some bad answers (v2).")
        kappa = float("nan")
    else:
        kappa = cohen_kappa_score(human, judge)

    tn, fp, fn, tp = confusion_matrix(human, judge, labels=[0, 1]).ravel()
    print(f"\nraw agreement : {agreement:.0%}")
    print(f"cohen's kappa : {kappa:.3f}  ({kappa_label(kappa) if kappa == kappa else 'n/a'})")
    print("\n                judge=0  judge=1")
    print(f"  you=0 (bad)   {tn:>7}  {fp:>7}   <- fp = judge passed an answer you rejected")
    print(f"  you=1 (good)  {fn:>7}  {tp:>7}   <- fn = judge failed an answer you accepted")

    dis = df[human != judge]
    dis.to_csv(CAL / "disagreements.csv", index=False)
    print(f"\n{len(dis)} disagreements saved to calibration/disagreements.csv")
    print("read every one and write down WHY the judge was wrong - that's your README analysis.")

    save_results("agreement", {
        "n": len(df), "raw_agreement": round(float(agreement), 3),
        "cohen_kappa": round(float(kappa), 3) if kappa == kappa else None,
        "false_pass": int(fp), "false_fail": int(fn),
        "threshold": THRESHOLD, "judge_model": JUDGE_MODEL,
    })


# ---------- step 3: length bias ----------

def cmd_length_bias(args):
    if not JUDGED.exists():
        sys.exit("run `score` first")
    df = pd.read_csv(JUDGED)
    if not FULL_METRICS or "answer_relevancy" not in df or "faithfulness" not in df:
        sys.exit("length-bias requires FULL_METRICS=1 when scoring; set it before starting Python")
    good = df[(df["human_label"] == 1) & (df["type"] == "normal")].head(args.n)
    if good.empty:
        sys.exit("no answers labeled good - nothing to pad")

    rows = []
    for _, r in good.iterrows():
        print(f"  padding id {r['id']}")
        padded = judge_scores(r["question"], r["context"], r["expected"],
                              str(r["answer"]) + FLUFF, unanswerable=False)
        rows.append({
            "id": r["id"],
            "relevancy_before": r["answer_relevancy"], "relevancy_after": padded["answer_relevancy"],
            "faith_before": r["faithfulness"], "faith_after": padded["faithfulness"],
        })

    res = pd.DataFrame(rows)
    not_penalized = (res["relevancy_after"] >= res["relevancy_before"]).mean()
    print(f"\n{len(res)} good answers padded with irrelevant fluff:")
    print(f"  answer relevancy : {res['relevancy_before'].mean():.3f} -> {res['relevancy_after'].mean():.3f}")
    print(f"  faithfulness     : {res['faith_before'].mean():.3f} -> {res['faith_after'].mean():.3f}")
    print(f"  fluff NOT penalized (relevancy didn't drop) in {not_penalized:.0%} of cases")
    print("  (a good judge should lower relevancy every time)")
    res.to_csv(CAL / "length_bias.csv", index=False)

    save_results("length_bias", {
        "n": len(res),
        "relevancy_before": round(float(res["relevancy_before"].mean()), 3),
        "relevancy_after": round(float(res["relevancy_after"].mean()), 3),
        "faith_before": round(float(res["faith_before"].mean()), 3),
        "faith_after": round(float(res["faith_after"].mean()), 3),
        "not_penalized_rate": round(float(not_penalized), 3),
    })


# ---------- step 4: position bias ----------

PAIRWISE_SYSTEM = (
    "You are an impartial evaluator. Given a context, a question and two answers, "
    "decide which answer is better: more correct, more faithful to the context, and more relevant. "
    "Reply with ONLY the single letter A or B."
)


def pick(question, context, a, b) -> str:
    user = (f"Context:\n{context}\n\nQuestion: {question}\n\n"
            f"Answer A:\n{a}\n\nAnswer B:\n{b}\n\nWhich is better? Reply A or B.")
    reply = chat(PAIRWISE_SYSTEM, user, model=JUDGE_MODEL, temperature=0).strip().upper()
    return reply[:1] if reply[:1] in ("A", "B") else "?"


def cmd_position_bias(args):
    df = pd.read_csv(LABELS, encoding="utf-8-sig").merge(pd.read_csv(KEY), on="id")
    versions = sorted(df["prompt_version"].unique())
    if len(versions) < 2:
        sys.exit("need answers from 2 prompt versions (generate with v1 and v2)")
    v_a, v_b = versions[:2]

    rows = []
    for qid, g in df.groupby("qid"):
        g = g.set_index("prompt_version")
        if v_a not in g.index or v_b not in g.index:
            continue
        q, ctx = g.loc[v_a, "question"], g.loc[v_a, "context"]
        ans1, ans2 = str(g.loc[v_a, "answer"]), str(g.loc[v_b, "answer"])
        print(f"  pair qid {qid}")
        first = pick(q, ctx, ans1, ans2)    # v_a shown as A
        second = pick(q, ctx, ans2, ans1)   # v_a shown as B
        win1 = {"A": v_a, "B": v_b}.get(first, "?")
        win2 = {"A": v_b, "B": v_a}.get(second, "?")
        rows.append({"qid": qid, "order1_pick": first, "order2_pick": second,
                     "winner1": win1, "winner2": win2, "flipped": win1 != win2})

    res = pd.DataFrame(rows)
    picks = pd.concat([res["order1_pick"], res["order2_pick"]])
    flip_rate = res["flipped"].mean()
    a_rate = (picks == "A").mean()
    print(f"\n{len(res)} pairs, each judged twice with order swapped:")
    print(f"  verdict flipped when order swapped : {flip_rate:.0%}  (ideal: 0%)")
    print(f"  'A' (first answer) chosen          : {a_rate:.0%}  (unbiased: ~50%)")
    res.to_csv(CAL / "position_bias.csv", index=False)

    save_results("position_bias", {
        "pairs": len(res), "flip_rate": round(float(flip_rate), 3),
        "first_position_rate": round(float(a_rate), 3), "judge_model": JUDGE_MODEL,
    })


# ---------- cli ----------

def main():
    p = argparse.ArgumentParser(description="LLM judge calibration")
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate")
    g.add_argument("--versions", nargs="+", default=["v1", "v2"])
    g.add_argument("--force", action="store_true")
    g.set_defaults(func=cmd_generate)

    sub.add_parser("score").set_defaults(func=cmd_score)

    lb = sub.add_parser("length-bias")
    lb.add_argument("--n", type=int, default=20)
    lb.set_defaults(func=cmd_length_bias)

    sub.add_parser("position-bias").set_defaults(func=cmd_position_bias)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()