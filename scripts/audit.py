#!/usr/bin/env python3
"""Truncation / parsing audit of the Base pool and the GPQA chance-level check (needs ./work raw samples + the authors' code).
  python scripts/audit.py   -> results/truncation.json, results/gpqa_chance.json
No conversation text is written; GPQA question text never leaves ./work."""
import collections, csv, json, math, os, re, sys
from fractions import Fraction
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np
import cf

W = Path(os.environ.get("WORK", "work")); R = Path("results"); R.mkdir(exist_ok=True)
cf.CACC_DIR = Path(os.environ.get("CACC_DIR", str(HERE.parents[2] / "cacc-pinned")))
cf.setup_cacc()
from src.eval.evaluate_predictions import answers_match, extract_numeric_answer, extract_choice_answer  # noqa: E402
from src.inference.peft_generation import _extract_prediction  # noqa: E402
from stats import wilson  # noqa: E402


def lenient_value(pred):
    """A deliberately forgiving numeric reading of an extracted answer: strips $, units, \\text{}, commas, %, 'x =', reads \\frac and a/b."""
    t = pred.lower()
    t = re.sub(r"\\text\{[^}]*\}|\\(?:,|!|;|quad)|\\\$|[$%]", " ", t)
    t = t.replace("\\dfrac", "\\frac").replace("\\left", "").replace("\\right", "")
    m = re.findall(r"\\frac\{(-?\d+(?:\.\d+)?)\}\{(-?\d+(?:\.\d+)?)\}", t)
    if m:
        a, b = m[-1]
        return float(Fraction(a) / Fraction(b)) if float(b) != 0 else None
    m = re.findall(r"(-?\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)", t)
    if m and float(m[-1][1]) != 0:
        return float(Fraction(m[-1][0]) / Fraction(m[-1][1]))
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", t)
    return float(nums[-1].replace(",", "")) if nums else None


def main():
    raw = {}
    for r in cf.jl_read(W / "raw_samples.jsonl.gz"):
        ds, eid = r["id"].split("|", 1)
        if eid.endswith("|x"):
            continue
        raw.setdefault(ds, {})[eid] = r["samples"]
    out, chance = {}, {}
    for ds in cf.DATASETS:
        G = {e["example_id"]: e for e in cf.jl_read(W / "data" / f"{ds}.jsonl") if e["example_id"] in raw[ds]}
        mode = "choice_letter" if ds == "gpqa" else "numeric"
        cats = collections.Counter(); cat_ok = collections.Counter(); lenient_extra = 0; strict_ok = 0; nsamp = 0
        trunc = fin_marker = 0; spur_ok = 0; letters = collections.Counter(); parsed = marker_parsed = 0
        toklens = []
        for eid, S in raw[ds].items():
            g = G[eid]["gold_answer"]
            for s in S[:16]:
                nsamp += 1
                t = cf.sample_text(s, 128); full = s["full"]
                is_tr = s["n"] > 128; trunc += is_tr; toklens.append(min(s["n"], 512))
                has_marker = "final answer:" in t.lower()
                fin_marker += has_marker
                pred = _extract_prediction(t).strip()
                ok = bool(pred) and answers_match(pred, g, mode)
                strict_ok += ok
                c = ("truncated" if is_tr else "ended") + "/" + ("marker" if has_marker else "no-marker")
                cats[c] += 1; cat_ok[c] += ok
                if mode == "numeric" and not ok and has_marker and pred:
                    lv = lenient_value(pred); gv = extract_numeric_answer(g)
                    if lv is not None and gv is not None and abs(lv - float(gv)) < 1e-6:
                        lenient_extra += 1
                if mode == "choice_letter":
                    L = extract_choice_answer(pred) if pred else None
                    parsed += L is not None; marker_parsed += (L is not None and has_marker)
                    if L is not None:
                        letters[L] += 1
                        if not has_marker:
                            letters["_nomarker_" + L] += 1
        q = {"samples": nsamp, "mean_tokens_to_cap512": float(np.mean(toklens)),
             "truncated_at_128": trunc / nsamp, "has_final_answer_marker_at_128": fin_marker / nsamp,
             "strict_sample_accuracy_128": strict_ok / nsamp,
             "classes": {c: {"share": cats[c] / nsamp, "n": cats[c], "acc": (cat_ok[c] / cats[c]) if cats[c] else None} for c in sorted(cats)},
             "marker_but_strict_wrong_lenient_right": lenient_extra}
        tsum = W / "tags" / f"{ds}.hyb6.summary.json"
        if tsum.exists():
            qc = json.loads(tsum.read_text())["quality_counts"]; tot = sum(qc.values())
            q["base_pool_quality_share"] = {k: v / tot for k, v in qc.items()}
        # question-level attribution of Base (128 tokens, primary retention and verifier) errors
        pq = R / f"perq_{ds}.csv"
        if pq.exists():
            rows = list(csv.DictReader(open(pq)))
            col = lambda c: np.array([float(r[c]) if r.get(c, "") != "" else np.nan for r in rows])
            fin = col("hyb6.base128.vcand"); orc128 = col("hyb6.base128.oracle"); p512 = col("pass16_512"); mv512 = col("mv512")
            if not np.isnan(fin).all():
                wrong = fin == 0; nw = int(wrong.sum())
                q["base128_errors"] = {"wrong_questions": nw, "share_of_all": nw / len(fin),
                                       "coverage_lost_but_recoverable_at_512 (oracle128=0, pass@16 at 512=1)": int((wrong & (orc128 == 0) & (p512 == 1)).sum()),
                                       "selector_miss (oracle128=1)": int((wrong & (orc128 == 1)).sum()),
                                       "no_correct_sample_even_at_512": int((wrong & (p512 == 0)).sum()),
                                       "majority_vote_512_correct": int((wrong & (mv512 == 1)).sum())}
        out[ds] = q
        if ds == "gpqa":
            n = len(G); gl = collections.Counter(e["gold_answer"] for e in G.values())
            q["letter_parse"] = {"parsed_any_letter": parsed / nsamp, "parsed_letter_with_marker": marker_parsed / nsamp,
                                 "parsed_letter_without_marker (fallback)": (parsed - marker_parsed) / nsamp,
                                 "letter_share_among_parsed": {k: v / parsed for k, v in sorted(letters.items()) if not k.startswith("_")},
                                 "fallback_letter_counts": {k[10:]: v for k, v in sorted(letters.items()) if k.startswith("_nomarker_")}}
            chance = {"n": n, "gold_letter_counts": dict(sorted(gl.items())), "random_guess_expected": 0.25,
                      "best_constant_letter_acc": max(gl.values()) / n}
            from scipy.stats import binomtest
            if pq.exists():
                for name, c in (("paper_base", None), ("paper_cacc", None)):
                    pass
                for name, k in (("paper_base_11of198", 11), ("paper_cacc_38of198", 38)):
                    N = 198   # the paper's GPQA Diamond N
                    t = binomtest(k, N, 0.25)
                    chance[name] = {"acc": k / N, "wilson95": wilson(k, N), "p_two_sided_vs_chance_25pct": t.pvalue,
                                    "p_greater_than_chance": binomtest(k, N, 0.25, alternative="greater").pvalue}
                for c in ("hyb6.base128.vcand", "hyb6.cacc.vcand", "hyb6.base512.vcand", "mv128", "mv512"):
                    if c in rows[0]:
                        v = col(c); k = int(np.nansum(v))
                        chance["ours_" + c] = {"acc": k / n, "k": k, "wilson95": wilson(k, n),
                                               "p_greater_than_chance": binomtest(k, n, 0.25, alternative="greater").pvalue}
    (R / "truncation.json").write_text(json.dumps(out, indent=1))
    (R / "gpqa_chance.json").write_text(json.dumps(chance, indent=1))
    print(json.dumps(out, indent=1)[:6000]); print(json.dumps(chance, indent=1)[:3000])


if __name__ == "__main__":
    main()
