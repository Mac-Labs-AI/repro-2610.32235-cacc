"""Shared helpers for the CACC (arXiv 2610.32235) falsification run.

The authors' released code (github.com/drongzzz0/CACC-nips, commit CACC_SHA) is imported unmodified for prompts,
answer extraction, scoring, motif tags, completion post-processing and the slot-replacement merge. Only the generation
backend (vLLM instead of per-example HF generate) and the verifier (reconstructed, see DEVIATIONS.md) are ours.
"""
import json, os, sys, gzip, random, subprocess, collections
from pathlib import Path

CACC_SHA = "8fdf207705958fdeaaebaaad153cd045dc4d7e34"
CACC_DIR = Path(os.environ.get("CACC_DIR", "/opt/cacc"))
GEN_MODEL = "Qwen/Qwen3-1.7B"
GEN_REV = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
SEED = 7
CAPS = (128, 160, 256, 512)
POLICIES = ("hyb6", "ded")          # retention: text_prefix_numeric_fill with 6 text-unique prefix | dedupe_only (numeric_or_text)
DATASETS = ("gsm8k", "compmath", "gpqa")
EXPECTED_N = {"gsm8k": 1319, "compmath": 3199, "gpqa": 198}


def setup_cacc():
    for p in (CACC_DIR, CACC_DIR / "scripts"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))


def jl_read(path):
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rt", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def jl_write(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=True) + "\n")


# ---------------------------------------------------------------- prompts (authors' code)
def base_prompt(example):
    """Exactly what generate_candidate_sets.py sends: Problem + 'filtered_cot' instruction, raw text (no chat template)."""
    setup_cacc()
    from src.generation.prompts import build_inference_prompt
    p = f"Problem: {example['problem']}\nAnswer with the requested format."
    return build_inference_prompt(p, "filtered_cot", answer_mode=str(example.get("answer_mode", "numeric")))


# ---------------------------------------------------------------- pools from raw samples
def sample_text(s, cap):
    """Text of a raw sample cut at `cap` new tokens (stored cut texts exist only when the sample was longer than the cap)."""
    if s["n"] > cap and s.get(f"t{cap}") is not None:
        return s[f"t{cap}"]
    return s["full"]


def retain(preds, policy, cap=8):
    setup_cacc()
    from generate_candidate_sets import _dedupe_candidates, _text_prefix_numeric_fill_candidates
    if policy == "ded":
        out = _dedupe_candidates(preds, dedupe_mode="numeric_or_text", max_candidates=cap)
    elif policy == "hyb6":
        out = _text_prefix_numeric_fill_candidates(preds, max_candidates=cap, text_prefix_candidates=6)
    else:
        raise ValueError(policy)
    return out or [""]


def preds_from_samples(samples, cap, n=16):
    setup_cacc()
    from src.inference.peft_generation import _extract_prediction
    out = []
    for s in samples[:n]:
        p = _extract_prediction(sample_text(s, cap)).strip()
        if p:
            out.append(p)
    return out


def is_correct(pred, gold, mode):
    setup_cacc()
    from src.eval.evaluate_predictions import answers_match
    return answers_match(pred, gold, answer_mode=mode)


def vote_answer(samples, cap, mode, n=16):
    """Majority vote over parsed answers of the first n samples (ties -> earliest sample). Returns canonical answer or None."""
    setup_cacc()
    from src.inference.peft_generation import _extract_prediction
    from src.eval.evaluate_predictions import extract_numeric_answer, extract_choice_answer
    keys = []
    for s in samples[:n]:
        e = _extract_prediction(sample_text(s, cap)).strip()
        k = (extract_choice_answer(e) if mode == "choice_letter" else extract_numeric_answer(e)) if e else None
        keys.append(k)
    cnt = collections.Counter(k for k in keys if k is not None)
    if not cnt:
        return None
    best = max(cnt.values())
    for k in keys:
        if k is not None and cnt[k] == best:
            return k


def gold_key(gold, mode):
    setup_cacc()
    from src.eval.evaluate_predictions import extract_numeric_answer, extract_choice_answer, normalize_answer
    return (extract_choice_answer(gold) or normalize_answer(gold).upper()) if mode == "choice_letter" else extract_numeric_answer(gold)


def key_of(eid, cand):
    import hashlib
    return f"{eid}\t{hashlib.md5(cand.encode()).hexdigest()}"


def load_raw(W):
    """work/raw_samples.jsonl.gz -> {dataset: {example_id: 16 main samples + 4 extra plain samples}}."""
    by = collections.defaultdict(dict)
    for r in jl_read(Path(W) / "raw_samples.jsonl.gz"):
        ds, eid = r["id"].split("|", 1)
        if eid.endswith("|x"):
            ex = by[ds].get(eid[:-2], [])
            by[ds][eid[:-2]] = ex[:16] + r["samples"]
        else:
            ex = by[ds].get(eid, [])
            by[ds][eid] = r["samples"] + ex[16:]
    return by
