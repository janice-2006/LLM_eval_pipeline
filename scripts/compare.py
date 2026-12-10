"""Is prompt B really better than prompt A, or is it noise?

Usage (run_eval.py already calls this for you; use it directly to compare any two saved runs):
    python scripts/compare.py v1 v3

Both runs answered the SAME questions, so we compare them PAIRED:
  - pass rate of each, with a 95% bootstrap confidence interval
  - paired bootstrap CI for the difference (B - A)
  - McNemar's exact test: did B fix more cases than it broke, beyond chance?
  - paired mean difference for each continuous metric
"""
import json
import random
import sys
from math import comb
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
N_BOOT = 10_000
SEED = 42
METRICS = ["judge", "faithfulness", "answer_relevancy", "token_f1", "must_include", "unsupported_ratio"]


def load(version: str) -> tuple:
    path = RUNS / f"{version}.json"
    if not path.exists():
        sys.exit(f"{path} not found - run: python scripts/run_eval.py --versions {version}")
    run = json.loads(path.read_text(encoding="utf-8"))
    return run, {c["question"]: c for c in run["cases"] if "error" not in c}


def bootstrap_ci(values: list, rng) -> tuple:
    """95% percentile bootstrap CI of the mean."""
    n = len(values)
    means = sorted(mean(rng.choices(values, k=n)) for _ in range(N_BOOT))
    return means[int(0.025 * N_BOOT)], means[int(0.975 * N_BOOT) - 1]


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value. b = A pass/B fail, c = A fail/B pass."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def analyze(run_a: dict, a: dict, run_b: dict, b: dict) -> dict:
    """a, b map question -> scored case. Returns every number we report."""
    rng = random.Random(SEED)
    common = sorted(set(a) & set(b))
    if len(common) < 5:
        sys.exit(f"only {len(common)} questions scored in both runs - not enough to compare")
    pa = [int(a[q]["passed"]) for q in common]
    pb = [int(b[q]["passed"]) for q in common]
    diffs = [y - x for x, y in zip(pa, pb)]
    broke = sum(x == 1 and y == 0 for x, y in zip(pa, pb))
    fixed = sum(x == 0 and y == 1 for x, y in zip(pa, pb))

    res = {
        "a": run_a["prompt_version"], "b": run_b["prompt_version"], "n": len(common),
        "pass_rate_a": mean(pa), "pass_rate_b": mean(pb),
        "ci_a": bootstrap_ci(pa, rng), "ci_b": bootstrap_ci(pb, rng),
        "diff": mean(diffs), "diff_ci": bootstrap_ci(diffs, rng),
        "fixed": fixed, "broke": broke, "p": mcnemar_exact(broke, fixed),
        "model_mismatch": (run_a["model"], run_a["judge_model"]) != (run_b["model"], run_b["judge_model"]),
        "model": run_b["model"], "judge_model": run_b["judge_model"],
        "changed": [(q, "fixed") for q, x, y in zip(common, pa, pb) if x < y]
                   + [(q, "broke") for q, x, y in zip(common, pa, pb) if x > y],
        "metrics": {},
    }
    for m in METRICS:
        pairs = [(a[q][m], b[q][m]) for q in common if a[q].get(m) is not None and b[q].get(m) is not None]
        if len(pairs) < 5:
            continue
        d = [y - x for x, y in pairs]
        lo, hi = bootstrap_ci(d, rng)
        res["metrics"][m] = {"a": mean(x for x, _ in pairs), "b": mean(y for _, y in pairs),
                             "diff": mean(d), "ci": (lo, hi), "n": len(pairs)}
    return res


def save(res: dict) -> Path:
    out = RUNS / f"compare_{res['a']}_vs_{res['b']}.json"
    out.write_text(json.dumps(res, indent=2, default=list), encoding="utf-8")
    return out


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: python scripts/compare.py <version_A> <version_B>   e.g. v1 v3")
    va, vb = sys.argv[1], sys.argv[2]
    run_a, a = load(va)
    run_b, b = load(vb)
    r = analyze(run_a, a, run_b, b)
    if r["model_mismatch"]:
        print("WARNING: runs used different models/judges - differences may not be the prompt's doing\n")
    print(f"paired comparison on {r['n']} questions scored in both runs\n")
    print(f"  pass rate {va:<4}: {r['pass_rate_a']:6.1%}   95% CI [{r['ci_a'][0]:.1%}, {r['ci_a'][1]:.1%}]")
    print(f"  pass rate {vb:<4}: {r['pass_rate_b']:6.1%}   95% CI [{r['ci_b'][0]:.1%}, {r['ci_b'][1]:.1%}]")
    print(f"  difference    : {r['diff']:+6.1%}   95% CI [{r['diff_ci'][0]:+.1%}, {r['diff_ci'][1]:+.1%}]")
    print(f"\n  {vb} fixed {r['fixed']} case(s), broke {r['broke']} case(s)")
    print(f"  McNemar exact p = {r['p']:.4f}  ->  "
          + ("significant at 0.05" if r["p"] < 0.05 else "NOT significant (could be noise; more cases needed)"))
    print("\n  metric              " + f"{va:>8} {vb:>8}   diff   95% CI")
    for m, v in r["metrics"].items():
        note = "  (lower is better)" if m == "unsupported_ratio" else ""
        print(f"  {m:<18} {v['a']:8.3f} {v['b']:8.3f}  {v['diff']:+.3f}  [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}]{note}")
    if r["changed"]:
        print("\n  cases that changed:")
        for q, what in r["changed"]:
            print(f"    {what:5}  {q[:70]}")
    print(f"\nsaved to {save(r).relative_to(ROOT)}")


if __name__ == "__main__":
    main()