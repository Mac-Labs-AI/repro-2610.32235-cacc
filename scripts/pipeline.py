#!/usr/bin/env python3
"""Local CPU stages of the CACC falsification run. Reads/writes under ./work (git-ignored). Needs only the stdlib and a
checkout of the authors' repo at CACC_SHA (CACC_DIR, default ../../cacc-pinned relative to this file's repo, see run.sh).

  python scripts/pipeline.py reqs [--limit N]      -> work/raw_requests.jsonl (base samples) and work/raw_train_requests.jsonl
  python scripts/pipeline.py trainsets             -> work/train/vcand.jsonl, work/train/vrel.jsonl (after raw_train samples exist)
  python scripts/pipeline.py pools                 -> base pools, motif tags, completion prompts -> work/completion_requests.jsonl
  python scripts/pipeline.py finalize              -> all arms' pools + work/score/pairs_{vcand,vzero,vrel}.jsonl
"""
import argparse, collections, hashlib, json, os, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cf  # noqa: E402

W = Path(os.environ.get("WORK", "work"))
cf.CACC_DIR = Path(os.environ.get("CACC_DIR", str(HERE.parents[2] / "cacc-pinned")))
cf.setup_cacc()


def seed_for(i, off=0):
    return cf.SEED * 1_000_003 + off + i


def load_data(ds):
    return cf.jl_read(W / "data" / f"{ds}.jsonl")


def mk_row(ex, cands):
    from src.data.schema import VerifierCandidateSet
    return VerifierCandidateSet(example_id=ex["example_id"], dataset=ex["dataset"], problem=ex["problem"], gold_answer=ex["gold_answer"],
                                candidates=cands, answer_mode=ex["answer_mode"], choices=ex.get("choices", []), metadata=ex.get("metadata", {})).to_dict()


def cmd_reqs(limit):
    for ds in cf.DATASETS:
        exs = load_data(ds)[: limit or None]
        reqs = []
        for i, e in enumerate(exs):
            pr = cf.base_prompt(e)
            reqs.append({"id": e["example_id"], "prompt": pr, "n": 16, "max_tokens": 512, "seed": seed_for(i)})
            reqs.append({"id": e["example_id"] + "|x", "prompt": pr, "n": 4, "max_tokens": 160, "seed": seed_for(i, 300_000)})  # 4 extra plain samples (resample arm)
        cf.jl_write(W / f"raw_requests_{ds}.jsonl", reqs)
    exs = load_data("gsm8k_train512")[: limit or None]
    cf.jl_write(W / "raw_requests_train.jsonl", [{"id": e["example_id"], "prompt": cf.base_prompt(e), "n": 16, "max_tokens": 128,
                                                   "seed": seed_for(i, 900_000)} for i, e in enumerate(exs)])
    # one combined file for a single GPU call (model load once)
    allr = []
    for ds in list(cf.DATASETS) + ["train"]:
        for r in cf.jl_read(W / f"raw_requests_{ds}.jsonl"):
            allr.append({**r, "id": f"{ds}|{r['id']}"})
    cf.jl_write(W / "raw_requests.jsonl", allr)
    print("requests:", len(allr))


def load_raw():
    by = collections.defaultdict(dict)
    for r in cf.jl_read(W / "raw_samples.jsonl.gz"):
        ds, eid = r["id"].split("|", 1)
        if eid.endswith("|x"):
            by[ds].setdefault(eid[:-2], [None] * 16)
            by[ds][eid[:-2]] = by[ds][eid[:-2]][:16] + r["samples"]
        else:
            ex = by[ds].get(eid)
            by[ds][eid] = r["samples"] + (ex[16:] if ex else [])
    return by


def cmd_trainsets():
    from src.generation.prompts import build_verifier_prompt
    raw = load_raw()["train"]
    exs = [e for e in load_data("gsm8k_train512") if e["example_id"] in raw]
    rows, seen = [], set()
    for e in exs:
        for c in cf.retain(cf.preds_from_samples(raw[e["example_id"]], 128), "hyb6"):
            if not c or (e["example_id"], c) in seen:
                continue
            seen.add((e["example_id"], c))
            rows.append({"prompt": build_verifier_prompt(e["problem"], c), "label": bool(cf.is_correct(c, e["gold_answer"], "numeric"))})
    cf.jl_write(W / "train" / "vcand.jsonl", rows)
    pos = sum(r["label"] for r in rows)
    print(f"vcand: {len(rows)} candidates from {len(exs)} train questions, {pos} correct ({pos / len(rows):.1%})")
    cf.jl_write(W / "train" / "train_in.jsonl", exs)
    subprocess.run([sys.executable, str(cf.CACC_DIR / "scripts" / "build_verifier_datasets.py"), "--train-input", str(W / "train" / "train_in.jsonl"),
                    "--eval-input", str(W / "train" / "train_in.jsonl"), "--answer-pool", str(W / "train" / "train_in.jsonl"),
                    "--train-output", str(W / "train" / "vrel.jsonl"), "--eval-output", str(W / "train" / "vrel_eval_unused.jsonl"),
                    "--seed", str(cf.SEED)], check=True)
    print("vrel:", len(cf.jl_read(W / "train" / "vrel.jsonl")), "released-recipe examples")


def pool_path(ds, pol, arm):
    return W / "pools" / f"{ds}.{pol}.{arm}.jsonl"


def cmd_pools():
    raw = load_raw()
    reqs = []
    for ds in cf.DATASETS:
        exs = [e for e in load_data(ds) if e["example_id"] in raw[ds]]
        for pol in cf.POLICIES:
            rows = [mk_row(e, cf.retain(cf.preds_from_samples(raw[ds][e["example_id"]], 128), pol)) for e in exs]
            cf.jl_write(pool_path(ds, pol, "base128"), rows)
            tags, summ = W / "tags" / f"{ds}.{pol}.jsonl", W / "tags" / f"{ds}.{pol}.summary.json"
            tags.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run([sys.executable, str(cf.CACC_DIR / "scripts" / "tag_candidate_motifs.py"), "--candidates", str(pool_path(ds, pol, "base128")),
                            "--output", str(tags), "--summary-output", str(summ)], check=True)
            prev = W / "prompts" / f"{ds}.{pol}.jsonl"
            prev.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run([sys.executable, str(cf.CACC_DIR / "scripts" / "generate_motif_completion_candidates.py"), "--base-candidates", str(pool_path(ds, pol, "base128")),
                            "--motif-tags", str(tags), "--output", str(W / "prompts" / "_dry_out.jsonl"), "--prompt-preview-output", str(prev),
                            "--samples-per-example", "4", "--max-candidates", "8", "--max-context-candidates", "3", "--protect-prefix-candidates", "1",
                            "--max-new-tokens", "160", "--merge-policy", "replace_fragments_first", "--dry-run"], check=True)
            for i, p in enumerate(cf.jl_read(prev)):
                reqs.append({"id": f"{ds}|{pol}|{p['example_id']}", "prompt": p["prompt"], "n": p["num_return_sequences"], "max_tokens": 160,
                             "seed": seed_for(len(reqs), 500_000)})
    cf.jl_write(W / "completion_requests.jsonl", reqs)
    print("completion prompt requests:", len(reqs))


def postgen(gcm, existing, tag_rows, texts, mode):
    """Authors' post-generation path from generate_motif_completion_candidates.main(), applied to already-sampled texts."""
    ed = {gcm._candidate_dedupe_key(c, "numeric_or_text", mode) for c in existing}
    seen, new, st = set(), [], collections.Counter()
    for t in texts:
        f = gcm._format_completion_candidate(t, mode)
        if not f:
            st["empty"] += 1; continue
        if gcm._contains_instruction_or_prompt_leak(f):
            st["leak"] += 1; continue
        k = gcm._candidate_dedupe_key(f, "numeric_or_text", mode)
        if k in ed or k in seen:
            st["dup"] += 1; continue
        seen.add(k); new.append(f)
    merged, ms = gcm._merge_completion_candidates(existing_candidates=existing, tag_rows=tag_rows, new_candidates=new, max_candidates=8,
                                                  protect_prefix_candidates=1, merge_policy="replace_fragments_first", answer_mode=mode,
                                                  verifier_scores_by_index={})
    st.update(ms); st["new"] = len(new)
    return merged, st


def cmd_finalize():
    import generate_motif_completion_candidates as gcm
    from src.inference.peft_generation import _extract_prediction
    raw = load_raw()
    comp = {}
    for r in cf.jl_read(W / "completion_samples.jsonl.gz"):
        ds, pol, eid = r["id"].split("|", 2)
        comp[(ds, pol, eid)] = [cf.sample_text(s, 160) for s in r["samples"]]
    gstats = {}
    for ds in cf.DATASETS:
        exs = [e for e in load_data(ds) if e["example_id"] in raw[ds]]
        for pol in cf.POLICIES:
            tagrows = collections.defaultdict(list)
            for t in cf.jl_read(W / "tags" / f"{ds}.{pol}.jsonl"):
                tagrows[t["example_id"]].append(t)
            for v in tagrows.values():
                v.sort(key=lambda r: r["candidate_index"])
            base = {r["example_id"]: r for r in cf.jl_read(pool_path(ds, pol, "base128"))}
            arms = collections.defaultdict(list)
            st_c, st_r = collections.Counter(), collections.Counter()
            for e in exs:
                eid, mode, s = e["example_id"], e["answer_mode"], raw[ds][e["example_id"]]
                existing = base[eid]["candidates"]
                cacc, a = postgen(gcm, existing, tagrows[eid], comp[(ds, pol, eid)], mode); st_c.update(a)
                extras = [cf.sample_text(x, 160) for x in s[16:20]]
                res, b = postgen(gcm, existing, tagrows[eid], extras, mode); st_r.update(b)
                bare = []
                for c in cacc:
                    x = _extract_prediction(c).strip() or c
                    bare.append(x)
                arms["cacc"].append(mk_row(e, cacc)); arms["resample4"].append(mk_row(e, res)); arms["cacc_bare"].append(mk_row(e, bare))
                for L in (256, 512):
                    arms[f"base{L}"].append(mk_row(e, cf.retain(cf.preds_from_samples(s, L), pol)))
            for arm, rows in arms.items():
                cf.jl_write(pool_path(ds, pol, arm), rows)
            gstats[f"{ds}.{pol}"] = {"cacc": dict(st_c), "resample4": dict(st_r)}
    (W / "postgen_stats.json").write_text(json.dumps(gstats, indent=1))
    # ---- scoring pair files
    need = {"vcand": {"hyb6": ["base128", "cacc", "resample4", "base256", "base512", "cacc_bare"], "ded": ["base128", "cacc", "resample4", "base512"]},
            "vzero": {"hyb6": ["base128", "cacc", "resample4", "base512", "cacc_bare"], "ded": ["base128", "cacc"]},
            "vrel": {"hyb6": ["base128", "cacc", "resample4", "base512", "cacc_bare"], "ded": ["base128", "cacc"]}}
    for v, spec in need.items():
        seen, out = set(), []
        for ds in cf.DATASETS:
            for pol, arms_ in spec.items():
                for arm in arms_:
                    p = pool_path(ds, pol, arm)
                    if not p.exists():
                        continue
                    for r in cf.jl_read(p):
                        for c in r["candidates"]:
                            k = cf.key_of(r["example_id"], c)
                            if k not in seen:
                                seen.add(k); out.append({"k": k, "problem": r["problem"], "cand": c, "mode": r["answer_mode"]})
        cf.jl_write(W / "score" / f"pairs_{v}.jsonl", out)
        print(v, "unique pairs:", len(out))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["reqs", "trainsets", "pools", "finalize"])
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    {"reqs": lambda: cmd_reqs(a.limit), "trainsets": cmd_trainsets, "pools": cmd_pools, "finalize": cmd_finalize}[a.cmd]()
