#!/usr/bin/env python3
"""Shows the problem in one screen, from the per-question flags only (numpy + stdlib; no GPU, no authors' code, no network).
    python scripts/falsify.py [pol=hyb6] [verifier=vcand]
Applies the verdict rule in PREREGISTRATION.md to results/perq_*.csv."""
import math, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from stats import load, boot  # noqa: E402

POL = sys.argv[1] if len(sys.argv) > 1 else "hyb6"
VER = sys.argv[2] if len(sys.argv) > 2 else "vcand"
THRESH = {"gsm8k": 0.03, "compmath": 0.04}
PAPER = {"gsm8k": (0.2873, 0.3632), "compmath": (0.1519, 0.2579)}
pp = lambda d: f"{100 * d['diff']:+6.2f} pp [{100 * d['lo']:+.2f}, {100 * d['hi']:+.2f}]"


def binom_sf(k, n, p):   # P(X >= k)
    return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1))


def main():
    c1, c2 = {}, {}
    for ds in ("gsm8k", "compmath"):
        F, T = load(ds)
        g = lambda a: F[f"{POL}.{a}.{VER}"]
        n = len(g("cacc"))
        print(f"\n=== {ds}  N={n}  ({POL} retention, {VER} verifier)")
        print(f" paper  Base {100 * PAPER[ds][0]:.2f} -> CACC {100 * PAPER[ds][1]:.2f}")
        print(f" ours   Base {100 * g('base128').mean():.2f} -> CACC {100 * g('cacc').mean():.2f}")
        d = boot(g("cacc"), g("base128")); print(f" C1  CACC - Base(128 tok)            {pp(d)}")
        c1[ds] = d["lo"] > 0 and d["diff"] >= THRESH[ds]
        tok_cacc = T["tok_base128_16"].mean() + 0   # CACC adds 4 completions of <=160 tokens + a long prompt on top of this
        rows = []
        for name, col in (("Base, 256-token budget", g("base256")), ("Base, 512-token budget", g("base512")),
                          ("Base + 4 plain resamples (same machinery)", g("resample4")),
                          ("majority vote, same 16 samples @128 tok", F["mv128"]), ("majority vote, same 16 samples @256 tok", F["mv256"]),
                          ("majority vote, same 16 samples @512 tok", F["mv512"])):
            d = boot(col, g("cacc")); rows.append((name, d))
            print(f" C2  {name:42s} - CACC  {pp(d)}")
        d = boot(g("cacc_bare"), g("base128")); print(f"     CACC with bare-answer candidates - Base     {pp(d)}")
        beaten_by = [n_ for n_, d in rows if d["lo"] > 0]
        c2[ds] = not beaten_by and all(d["hi"] < 0 or d["lo"] <= 0 for _, d in rows) and all(d["diff"] <= 0 for _, d in rows)
        print(f" tokens/question: Base-128 pool {T['tok_base128_16'].mean():.0f}; +CACC adds up to 4x160; Base-512 pool {T['tok_base512_16'].mean():.0f}")
        print(f" -> equal-effort baselines that significantly beat CACC: {beaten_by or 'none'}")
    F, _ = load("gpqa")
    n = len(F[f"{POL}.cacc.{VER}"])
    print(f"\n=== gpqa  N={n}; chance (4 options) = 25%")
    for name, col in (("Base(128)", F[f"{POL}.base128.{VER}"]), ("CACC", F[f"{POL}.cacc.{VER}"]), ("Base(512)", F[f"{POL}.base512.{VER}"]), ("MV@512", F["mv512"])):
        k = int(col.sum()); print(f" {name:10s} {k}/{n} = {100 * k / n:5.1f}%   P(>= this | pure guessing) = {binom_sf(k, n, 0.25):.3f}")
    print("\nVERDICT INPUTS: C1 reproduced:", c1, "| C2 (CACC not beaten at equal effort):", c2)


if __name__ == "__main__":
    main()
