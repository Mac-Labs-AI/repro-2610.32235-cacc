#!/usr/bin/env python3
"""Paired-bootstrap statistics from results/perq_*.csv (CPU, numpy only; no authors' code, no GPU).
  python scripts/stats.py          -> results/metrics.json and a printed table
Question-level paired bootstrap, 10,000 resamples, seed 14251 (the seed the paper reports for its own bootstraps)."""
import csv, json, math, sys
from pathlib import Path
import numpy as np

R = Path("results")
PAPER = {"gsm8k": dict(base=0.2873, cacc=0.3632, base_oracle=0.4882, cacc_oracle=0.6391, n=1319),
         "compmath": dict(base=0.1519, cacc=0.2579, base_oracle=0.3210, cacc_oracle=0.4436, n=3199),
         "gpqa": dict(base=11 / 198, cacc=38 / 198, base_oracle=38 / 198, cacc_oracle=90 / 198, n=198)}
BOOT, BSEED = 10000, 14251


def load(ds):
    rows = list(csv.DictReader(open(R / f"perq_{ds}.csv")))
    cols = [c for c in rows[0] if c != "example_id" and not c.startswith("tok_")]
    return {c: np.array([float(r[c]) if r[c] != "" else np.nan for r in rows]) for c in cols}, \
           {c: np.array([float(r[c]) for r in rows]) for c in rows[0] if c.startswith("tok_")}


def wilson(k, n, z=1.96):
    p = k / n; den = 1 + z * z / n; c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def boot(a, b):
    d = a - b
    rng = np.random.default_rng(BSEED)
    bs = d[rng.integers(0, len(d), size=(BOOT, len(d)))].mean(1)
    return {"diff": float(d.mean()), "lo": float(np.percentile(bs, 2.5)), "hi": float(np.percentile(bs, 97.5)), "p_le_0": float((bs <= 0).mean())}


def main():
    out = {}
    for ds in ("gsm8k", "compmath", "gpqa"):
        if not (R / f"perq_{ds}.csv").exists():
            continue
        F, T = load(ds)
        n = len(next(iter(F.values())))
        o = out[ds] = {"n": n, "paper": PAPER[ds], "tokens_per_question": {k: float(v.mean()) for k, v in T.items()}}
        acc = lambda c: {"acc": float(np.nanmean(F[c])), "k": int(np.nansum(F[c])), "ci95": wilson(int(np.nansum(F[c])), n)}
        for c in ("mv128", "mv256", "mv512", "pass16_128", "pass16_256", "pass16_512"):
            if c in F:
                o[c] = acc(c)
        for pol in ("hyb6", "ded"):
            for v in ("vcand", "vzero", "vrel"):
                arms = [a for a in ("base128", "cacc", "resample4", "base256", "base512", "cacc_bare") if f"{pol}.{a}.{v}" in F]
                if "base128" not in arms or "cacc" not in arms:
                    continue
                q = o.setdefault(pol, {}).setdefault(v, {"arms": {}, "delta": {}})
                for a in arms:
                    q["arms"][a] = {**acc(f"{pol}.{a}.{v}"), "oracle": acc(f"{pol}.{a}.oracle")["acc"], "first": acc(f"{pol}.{a}.first")["acc"]}
                g = lambda a: F[f"{pol}.{a}.{v}"]
                q["delta"]["cacc-base128"] = boot(g("cacc"), g("base128"))
                for a in arms:
                    if a not in ("base128", "cacc"):
                        q["delta"][f"{a}-cacc"] = boot(g(a), g("cacc"))
                q["delta"]["cacc_bare-base128"] = boot(g("cacc_bare"), g("base128")) if "cacc_bare" in arms else None
                for m in ("mv128", "mv256", "mv512"):
                    if m in F:
                        q["delta"][f"{m}-cacc"] = boot(F[m], g("cacc"))
                q["delta"]["cacc.oracle-base128.oracle"] = boot(F[f"{pol}.cacc.oracle"], F[f"{pol}.base128.oracle"])
    (R / "metrics.json").write_text(json.dumps(out, indent=1))
    pr = lambda x: f"{100 * x:.1f}"
    for ds, o in out.items():
        print(f"\n== {ds} (N={o['n']}); paper Base {pr(o['paper']['base'])} -> CACC {pr(o['paper']['cacc'])}")
        for pol in ("hyb6", "ded"):
            for v, q in o.get(pol, {}).items():
                print(f" [{pol} / {v}] " + "  ".join(f"{a}={pr(r['acc'])}" for a, r in q["arms"].items()) +
                      "  | " + "  ".join(f"{m}={pr(o[m]['acc'])}" for m in ("mv128", "mv256", "mv512") if m in o))
                for k, d in q["delta"].items():
                    if d:
                        print(f"     {k:28s} {100 * d['diff']:+6.2f} pp  [{100 * d['lo']:+.2f}, {100 * d['hi']:+.2f}]")


if __name__ == "__main__":
    main()
