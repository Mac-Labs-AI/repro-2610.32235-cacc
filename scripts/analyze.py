#!/usr/bin/env python3
"""CPU analysis for the CACC falsification run: per-question flags, paired bootstrap CIs, truncation/parse audit, GPQA chance check.

  python scripts/analyze.py            (reads ./work, writes ./results/{perq_*.csv,metrics.json,truncation.json,gpqa_chance.json})
Uses the authors' answer extraction/matching (imported from the pinned checkout) so correctness is exactly theirs.
"""
import csv, collections, json, math, os, re, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np
import cf

W = Path(os.environ.get("WORK", "work"))
R = Path(os.environ.get("RESULTS", "results")); R.mkdir(exist_ok=True)
cf.CACC_DIR = Path(os.environ.get("CACC_DIR", str(HERE.parents[2] / "cacc-pinned")))
cf.setup_cacc()
from src.eval.evaluate_predictions import answers_match, extract_numeric_answer, extract_choice_answer, canonicalize_numeric_token  # noqa: E402
from src.inference.peft_generation import _extract_prediction  # noqa: E402

PAPER = {"gsm8k": dict(base=0.2873, cacc=0.3632, base_oracle=0.4882, cacc_oracle=0.6391, n=1319),
         "compmath": dict(base=0.1519, cacc=0.2579, base_oracle=0.3210, cacc_oracle=0.4436, n=3199),
         "gpqa": dict(base=11 / 198, cacc=38 / 198, base_oracle=38 / 198, cacc_oracle=90 / 198, n=198)}
BOOT, BSEED = 10000, 14251
VER = ("vcand", "vzero", "vrel")


def pool(ds, pol, arm):
    p = W / "pools" / f"{ds}.{pol}.{arm}.jsonl"
    return {r["example_id"]: r for r in cf.jl_read(p)} if p.exists() else None


def margins(v):
    out = {}
    for f in (W / "score").glob(f"pairs_{v}.*.out.jsonl"):
        for r in cf.jl_read(f):
            out[r["k"]] = r["yes"] - r["no"]
    return out


def select(row, M):
    c = row["candidates"]
    if len(c) == 1 or not M:
        return c[0]
    sc = [M.get(cf.key_of(row["example_id"], x)) for x in c]
    best = max(range(len(c)), key=lambda i: (sc[i] if sc[i] is not None else -1e9, -i))   # stable: first among ties
    return c[best]


def paired_boot(a, b, n=BOOT, seed=BSEED):
    """a, b: 0/1 arrays over the same questions. Returns (mean diff, lo, hi, P(diff<=0))."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n, len(d)))
    bs = d[idx].mean(1)
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), float((bs <= 0).mean())


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def main():
    raw = {}
    for r in cf.jl_read(W / "raw_samples.jsonl.gz"):
        ds, eid = r["id"].split("|", 1)
        raw.setdefault(ds, {})[eid] = r["samples"]
    gold = {}
    for ds in cf.DATASETS:
        gold[ds] = {e["example_id"]: e for e in cf.jl_read(W / "data" / f"{ds}.jsonl") if e["example_id"] in raw[ds]}
    Ms = {v: margins(v) for v in VER}
    flags = {ds: {} for ds in cf.DATASETS}      # ds -> column -> {eid: (correct, oracle)}
    ntok = {ds: {} for ds in cf.DATASETS}
    for ds in cf.DATASETS:
        G = gold[ds]
        for pol in cf.POLICIES:
            for arm in ("base128", "cacc", "resample4", "base256", "base512", "cacc_bare"):
                P = pool(ds, pol, arm)
                if P is None:
                    continue
                orc = {eid: any(answers_match(c, G[eid]["gold_answer"], G[eid]["answer_mode"]) for c in r["candidates"]) for eid, r in P.items()}
                flags[ds][f"{pol}.{arm}.oracle"] = {e: (int(o), 0) for e, o in orc.items()}
                flags[ds][f"{pol}.{arm}.first"] = {e: (int(answers_match(r["candidates"][0], G[e]["gold_answer"], G[e]["answer_mode"])), 0) for e, r in P.items()}
                for v in VER:
                    if not Ms[v]:
                        continue
                    try:
                        sel = {e: select(r, Ms[v]) for e, r in P.items()}
                    except Exception:
                        continue
                    flags[ds][f"{pol}.{arm}.{v}"] = {e: (int(answers_match(sel[e], G[e]["gold_answer"], G[e]["answer_mode"])), 0) for e in P}
        # verifier-free majority vote over the same 16 samples (and over all 20 for the 128-token pool)
        for cap in (128, 256, 512):
            col = {}
            for eid, s in raw[ds].items():
                k = cf.vote_answer(s, cap, G[eid]["answer_mode"]); gk = cf.gold_key(G[eid]["gold_answer"], G[eid]["answer_mode"])
                col[eid] = (int(k is not None and k == gk), 0)
            flags[ds][f"mv{cap}"] = col
        # sample-level oracle (pass@16) at each cap, independent of retention
        for cap in (128, 256, 512):
            col = {}
            for eid, s in raw[ds].items():
                col[eid] = (int(any(answers_match(_extract_prediction(cf.sample_text(x, cap)).strip(), G[eid]["gold_answer"], G[eid]["answer_mode"]) for x in s[:16])), 0)
            flags[ds][f"pass16_{cap}"] = col
        # per-question token cost of generation (tokens actually generated), by arm
        for eid, s in raw[ds].items():
            ntok[ds][eid] = {"base128_16": sum(min(x["n"], 128) for x in s[:16]), "base256_16": sum(min(x["n"], 256) for x in s[:16]), "base512_16": sum(min(x["n"], 512) for x in s[:16]), "extra4_160": sum(min(x["n"], 160) for x in s[16:20])}
        eids = sorted(raw[ds])
        cols = sorted(flags[ds])
        with open(R / f"perq_{ds}.csv", "w", newline="") as f:
            w = csv.writer(f); w.writerow(["example_id"] + cols + ["tok_base128_16", "tok_base256_16", "tok_base512_16", "tok_extra4_160"])
            for e in eids:
                w.writerow([e] + [flags[ds][c][e][0] if e in flags[ds][c] else "" for c in cols] +
                           [ntok[ds][e][k] for k in ("base128_16", "base256_16", "base512_16", "extra4_160")])
    print("wrote perq csvs")


if __name__ == "__main__":
    main()
