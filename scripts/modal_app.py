#!/usr/bin/env python3
"""Modal GPU/CPU stages for the CACC falsification run (arXiv 2610.32235). One preemptible A100-40GB Function at a time
(max_containers=1). Intermediate artifacts live on a Modal Volume; the local pipeline (pipeline.py) builds pools and
analysis on CPU between stages. See README.md for the stage order.

  modal run scripts/modal_app.py --stage prep
  modal run scripts/modal_app.py --stage gen --req raw_requests.jsonl --out raw_samples.jsonl.gz
  modal run scripts/modal_app.py --stage train
  modal run scripts/modal_app.py --stage score --name pairs_vcand --adapter vcand
"""
import json, os, sys, time
from pathlib import Path
import modal

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), "/opt/repro/scripts"]   # local run | inside the container
from cf import CACC_SHA, GEN_MODEL, GEN_REV, SEED  # noqa: E402

ART = "/art"
app = modal.App("cacc-falsify-2610-32235")
vol = modal.Volume.from_name("cacc-falsify-art", create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.12")
         .apt_install("git")
         .pip_install("vllm==0.34.0", "peft==0.22.0", "datasets", "pyarrow", "pandas", "numpy", "huggingface_hub")
         .run_commands(f"git clone -q https://github.com/drongzzz0/CACC-nips /opt/cacc && cd /opt/cacc && git checkout -q {CACC_SHA}")
         .add_local_dir(str(HERE), "/opt/repro/scripts"))
GPU = "A100-40GB"


# ----------------------------------------------------------------------------- CPU: datasets
@app.function(image=image, volumes={ART: vol}, timeout=1800, max_containers=1)
def prep():
    """Builds the four JSONL inputs with the authors' own preparation scripts / URLs; records dataset revisions."""
    import subprocess, random, urllib.request
    sys.path.insert(0, "/opt/repro/scripts")
    from cf import jl_write
    d = Path(ART) / "data"; d.mkdir(parents=True, exist_ok=True)
    base = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/"
    load = lambda name: [json.loads(l) for l in urllib.request.urlopen(base + name, timeout=60).read().decode().splitlines() if l.strip()]
    train, test = load("train.jsonl"), load("test.jsonl")
    gold = lambda a: a.split("####")[-1].strip()
    rec = lambda split, i, r: {"example_id": f"gsm8k-{split}-{i:05d}", "dataset": "gsm8k", "problem": r["question"],
                               "gold_answer": gold(r["answer"]), "answer_mode": "numeric", "choices": [], "metadata": {}}
    jl_write(d / "gsm8k.jsonl", [rec("test", i, r) for i, r in enumerate(test)])
    idx = random.Random(SEED).sample(range(len(train)), k=512)
    jl_write(d / "gsm8k_train512.jsonl", [rec("train", i, train[i]) for i in idx])
    for bench, out in (("competition_math_numeric", "compmath"), ("gpqa_diamond", "gpqa")):
        subprocess.run([sys.executable, "/opt/cacc/scripts/prepare_reasoning_benchmark.py", "--benchmark", bench,
                        "--output", str(d / f"{out}.jsonl")], check=True)
    meta = {}
    for n in ("gsm8k", "gsm8k_train512", "compmath", "gpqa"):
        rows = [json.loads(l) for l in open(d / f"{n}.jsonl")]
        meta[n] = {"n": len(rows), "revision": (rows[0].get("metadata") or {}).get("dataset_revision")}
    (d / "meta.json").write_text(json.dumps(meta, indent=1))
    vol.commit()
    return meta


# ----------------------------------------------------------------------------- GPU: sampling (vLLM)
@app.function(image=image, gpu=GPU, volumes={ART: vol}, timeout=6 * 3600, max_containers=1)
def gen(req_file: str, out_file: str, caps: list, limit: int = 0):
    """Samples from Qwen3-1.7B with the authors' decoding settings (T=0.7, top-p 0.95, top-k 20 from the model's
    generation_config, raw prompt, EOS = <|im_end|>). Stores each sample's full text (<= max_tokens), its token count, finish
    reason, and the text cut at each cap in `caps` when the sample is longer (identical in distribution to generating with that cap)."""
    sys.path.insert(0, "/opt/repro/scripts")
    from cf import jl_read, jl_write
    from vllm import LLM, SamplingParams
    vol.reload()
    reqs = jl_read(f"{ART}/{req_file}")
    if limit:
        reqs = reqs[:limit]
    t0 = time.time()
    llm = LLM(GEN_MODEL, revision=GEN_REV, dtype="bfloat16", seed=SEED, max_model_len=4096, gpu_memory_utilization=0.92,
              enable_prefix_caching=True, generation_config="vllm", max_num_seqs=1024)
    tok = llm.get_tokenizer()
    eos = tok.eos_token_id
    assert eos == 151645, eos
    sps = [SamplingParams(n=r["n"], temperature=0.7, top_p=0.95, top_k=20, max_tokens=r["max_tokens"], seed=r["seed"],
                          stop_token_ids=[eos]) for r in reqs]
    t_load = time.time() - t0
    outs = llm.generate([r["prompt"] for r in reqs], sps, use_tqdm=False)
    rows, tot_tok = [], 0
    for r, o in zip(reqs, outs):
        samples = []
        for c in o.outputs:
            ids = list(c.token_ids)
            n = len(ids); tot_tok += n
            full = tok.decode(ids, skip_special_tokens=True).strip()
            s = {"n": n, "fin": c.finish_reason, "full": full}
            for cap in caps:
                s[f"t{cap}"] = tok.decode(ids[:cap], skip_special_tokens=True).strip() if n > cap else None
            samples.append(s)
        rows.append({"id": r["id"], "samples": samples})
    jl_write(f"{ART}/{out_file}", rows)
    vol.commit()
    return {"requests": len(reqs), "samples": sum(len(x["samples"]) for x in rows), "tokens": tot_tok,
            "seconds_total": round(time.time() - t0, 1), "seconds_load": round(t_load, 1)}


# ----------------------------------------------------------------------------- GPU: verifier training
@app.function(image=image, gpu=GPU, volumes={ART: vol}, timeout=2 * 3600, max_containers=1)
def train(which: str = "both", epochs: int = 2):
    """vcand: yes/no verifier on real sampled candidates of 512 GSM8K train questions (response-only loss at the ' yes'/' no'
    position, matching how scoring reads it). vrel: the released recipe, run through the authors' own trainer unmodified."""
    sys.path.insert(0, "/opt/repro/scripts"); sys.path.insert(0, "/opt/cacc")
    import random, torch
    from cf import jl_read
    vol.reload()
    res = {}
    t0 = time.time()
    if which in ("both", "vcand"):
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(GEN_MODEL, revision=GEN_REV)
        yes, no = tok.encode(" yes", add_special_tokens=False), tok.encode(" no", add_special_tokens=False)
        assert len(yes) == 1 and len(no) == 1
        rows = jl_read(f"{ART}/train/vcand.jsonl")
        data = []
        for r in rows:
            ids = tok(r["prompt"], add_special_tokens=True).input_ids[-640:]
            data.append((ids, yes[0] if r["label"] else no[0]))
        model = AutoModelForCausalLM.from_pretrained(GEN_MODEL, revision=GEN_REV, dtype=torch.bfloat16).cuda()
        cfg = LoraConfig(task_type="CAUSAL_LM", r=8, lora_alpha=16, lora_dropout=0.05, bias="none",
                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
        model = get_peft_model(model, cfg)
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=2e-4, weight_decay=0.0)
        bs, rng = 16, random.Random(SEED)
        steps = epochs * ((len(data) + bs - 1) // bs)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 15) * max(0.05, 1 - s / steps))
        model.train(); step = 0; log = []
        for ep in range(epochs):
            order = list(range(len(data))); rng.shuffle(order)
            for b in range(0, len(order), bs):
                batch = [data[i] for i in order[b:b + bs]]
                L = max(len(x[0]) for x in batch)
                inp = torch.full((len(batch), L), tok.pad_token_id, dtype=torch.long)
                att = torch.zeros((len(batch), L), dtype=torch.long)
                for i, (ids, _) in enumerate(batch):
                    inp[i, :len(ids)] = torch.tensor(ids); att[i, :len(ids)] = 1
                lens = att.sum(1) - 1
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    hid = model.base_model.model.model(input_ids=inp.cuda(), attention_mask=att.cuda()).last_hidden_state
                    logits = model.base_model.model.lm_head(hid[torch.arange(len(batch)), lens.cuda()])
                loss = torch.nn.functional.cross_entropy(logits.float(), torch.tensor([x[1] for x in batch]).cuda())
                loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step(); opt.zero_grad(); step += 1
                if step % 25 == 0:
                    log.append((step, round(loss.item(), 4)))
        model.save_pretrained(f"{ART}/adapters/vcand")
        res["vcand"] = {"examples": len(data), "epochs": epochs, "steps": step, "loss_log": log,
                        "positives": sum(1 for r in rows if r["label"])}
        del model, opt; torch.cuda.empty_cache()
    if which in ("both", "vrel"):
        from src.training.peft_backend import PeftTrainingConfig, run_peft_training
        out = run_peft_training(PeftTrainingConfig(dataset_path=Path(f"{ART}/train/vrel.jsonl"), output_dir=Path(f"{ART}/adapters/vrel"),
                                                   run_name="vrel", student_model=GEN_MODEL, learning_rate=2e-4, num_train_epochs=1,
                                                   per_device_train_batch_size=1, gradient_accumulation_steps=1, max_length=512))
        res["vrel"] = {k: out[k] for k in ("num_examples", "training_backend", "status")} | {"metrics": out.get("metrics")}
    res["seconds"] = round(time.time() - t0, 1)
    vol.commit()
    return res


# ----------------------------------------------------------------------------- GPU: verifier scoring
@app.function(image=image, gpu=GPU, volumes={ART: vol}, timeout=4 * 3600, max_containers=1)
def score(name: str, adapter: str = "", check: int = 0):
    """Yes/no margins for (problem, candidate) pairs: log P(' yes' | prompt) and log P(' no' | prompt), prompt built by the
    authors' build_verifier_prompt. adapter = '' (zero-shot base model), 'vcand' or 'vrel'. `check` > 0 also cross-checks that many
    pairs against the authors' own _score_continuations_batched."""
    sys.path.insert(0, "/opt/repro/scripts"); sys.path.insert(0, "/opt/cacc"); sys.path.insert(0, "/opt/cacc/scripts")
    import torch
    from cf import jl_read, jl_write
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from src.generation.prompts import build_verifier_prompt
    vol.reload()
    t0 = time.time()
    pairs = jl_read(f"{ART}/score/{name}.jsonl")
    tok = AutoTokenizer.from_pretrained(GEN_MODEL, revision=GEN_REV)
    yes, no = tok.encode(" yes", add_special_tokens=False), tok.encode(" no", add_special_tokens=False)
    assert len(yes) == 1 and len(no) == 1
    model = AutoModelForCausalLM.from_pretrained(GEN_MODEL, revision=GEN_REV, dtype=torch.bfloat16).cuda().eval()
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, f"{ART}/adapters/{adapter}").merge_and_unload().eval()
    prompts = [build_verifier_prompt(p["problem"], p["cand"], answer_mode=p["mode"]) for p in pairs]
    ids = [tok(p, add_special_tokens=True).input_ids for p in prompts]
    ids = [x if len(x) <= 1024 else x[:512] + x[-512:] for x in ids]   # only the longest few CACC multi-line candidates are affected
    order = sorted(range(len(ids)), key=lambda i: -len(ids[i]))
    out = [None] * len(ids)
    BUDGET = 40000
    i = 0
    with torch.inference_mode():
        while i < len(order):
            L = len(ids[order[i]]); b = max(1, min(256, BUDGET // L)); idx = order[i:i + b]; i += b
            inp = torch.full((len(idx), L), tok.pad_token_id, dtype=torch.long)
            att = torch.zeros((len(idx), L), dtype=torch.long)
            for r, j in enumerate(idx):
                inp[r, :len(ids[j])] = torch.tensor(ids[j]); att[r, :len(ids[j])] = 1
            lens = att.sum(1) - 1
            hid = model.model(input_ids=inp.cuda(), attention_mask=att.cuda()).last_hidden_state
            lp = torch.log_softmax(model.lm_head(hid[torch.arange(len(idx)), lens.cuda()]).float(), -1)
            for r, j in enumerate(idx):
                out[j] = (lp[r, yes[0]].item(), lp[r, no[0]].item())
    rows = [{"k": p["k"], "yes": y, "no": n_} for p, (y, n_) in zip(pairs, out)]
    jl_write(f"{ART}/score/{name}.{adapter or 'zero'}.out.jsonl", rows)
    info = {"pairs": len(rows), "seconds": round(time.time() - t0, 1), "adapter": adapter or "zero-shot"}
    if check:
        from score_verifier_candidates import _score_continuations_batched
        dev = torch.device("cuda"); sel = list(range(0, len(pairs), max(1, len(pairs) // check)))[:check]
        ref_y = _score_continuations_batched(model, tok, dev, [prompts[i] for i in sel], [" yes"] * len(sel))
        ref_n = _score_continuations_batched(model, tok, dev, [prompts[i] for i in sel], [" no"] * len(sel))
        info["max_abs_diff_vs_authors_scorer"] = max(max(abs(ref_y[r] - out[i][0]), abs(ref_n[r] - out[i][1])) for r, i in enumerate(sel))
    vol.commit()
    return info


# ----------------------------------------------------------------------------- local entrypoints (volume I/O)
def _put(local, remote):
    with vol.batch_upload(force=True) as b:
        b.put_file(str(local), remote)


def _get(remote, local):
    Path(local).parent.mkdir(parents=True, exist_ok=True)
    with open(local, "wb") as f:
        for chunk in vol.read_file(remote):
            f.write(chunk)


@app.local_entrypoint()
def main(stage: str, req: str = "", out: str = "", name: str = "", adapter: str = "", limit: int = 0, check: int = 0,
         which: str = "both", epochs: int = 2, work: str = "work"):
    W = Path(work); W.mkdir(exist_ok=True)
    t0 = time.time()
    if stage == "prep":
        meta = prep.remote(); print(json.dumps(meta))
        for n in ("gsm8k", "gsm8k_train512", "compmath", "gpqa", "meta"):
            _get(f"data/{n}.jsonl" if n != "meta" else "data/meta.json", W / "data" / (f"{n}.jsonl" if n != "meta" else "meta.json"))
    elif stage == "gen":
        _put(W / req, req)
        info = gen.remote(req, out, [128, 160, 256, 512], limit); print(json.dumps(info))
        _get(out, W / out)
    elif stage == "train":
        for f in ("vcand", "vrel"):
            if which in ("both", f):
                _put(W / "train" / f"{f}.jsonl", f"train/{f}.jsonl")
        print(json.dumps(train.remote(which, epochs)))
    elif stage == "score":
        _put(W / "score" / f"{name}.jsonl", f"score/{name}.jsonl")
        info = score.remote(name, adapter, check); print(json.dumps(info))
        _get(f"score/{name}.{adapter or 'zero'}.out.jsonl", W / "score" / f"{name}.{adapter or 'zero'}.out.jsonl")
    else:
        raise SystemExit("stage: prep|gen|train|score")
    print(f"[{stage}] wall seconds {time.time() - t0:.0f}")
