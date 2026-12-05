# Falsification attempt: Correct but Unselectable (CACC), arXiv 2610.32235

**Author:** Mackenzie Arevalo, Mac Labs AI

Paper: [arXiv:2610.32235](https://arxiv.org/abs/2610.32235). Authors' code: [drongzzz0/CACC-nips](https://github.com/drongzzz0/CACC-nips), pinned at `8fdf207`.

Private, extra reproduction. It is not one of the five NeurIPS 2026 ML-Intern Repro submissions.

## Status: incomplete, no verdict

The full-scale run was **not executed**. The pipeline was built and validated end to end on 24-question slices, then the shared Modal
budget stop was reached before the first full generation call completed (that call failed request validation on one overlong
prompt, a context-length setting fixed in this commit, and produced no samples). Nothing below is a result for the claims.
Every number in this repo that is not labeled "validation slice" is a paper number.

| Claim | Paper | Ours |
|---|---|---|
| GSM8K final accuracy, Base to CACC (N = 1,319) | 0.2873 to 0.3632 | not run |
| competition_math numeric (N = 3,199) | 0.1519 to 0.2579 | not run |
| GPQA Diamond (N = 198) | 11/198 (5.6%) to 38/198 (19.2%) | not run |

Modal spend: about $0.77 actual (Modal billing report), all on smoke and validation runs. See the shared ledger rows tagged `cacc-2610.32235`.

## What is ready

- `PREREGISTRATION.md`: claims, fixed design choices, equal-effort arms, bootstrap setup and the verdict rule, written before any full run.
- `scripts/modal_app.py`: Modal stages (dataset prep, vLLM sampling, verifier training, verifier scoring). One preemptible A100, `max_containers=1`.
- `scripts/pipeline.py`: builds base pools, motif tags, completion prompts, every arm's pool and the scoring pair files, using the authors' functions unmodified.
- `scripts/analyze.py`, `stats.py`, `audit.py`, `falsify.py`: per-question flags, paired bootstrap, truncation/parsing audit, GPQA chance check, and a one-screen verdict script that needs only `results/perq_*.csv`.
- `run.sh`: stage order. Resuming costs roughly $4 to $6 of A100 time (about 39M sampled tokens, then about 250k verifier scorings).

## Validation slice (24 questions per dataset, 384 samples each; descriptive only)

These facts come from running the real pipeline on a tiny slice and are not evidence about the claims.

- With the authors' raw prompt (no chat template), Qwen3-1.7B almost never emits its end token; 99.7% to 100% of samples were still running at 128 tokens, and 95% to 100% hit a 1,024-token cap in an earlier smoke run.
- A `Final answer:` marker was present inside the first 128 tokens in 33% of GSM8K samples, 15% of competition_math samples and 9% of GPQA samples.
- 76% to 88% of retained Base candidates were tagged partial solutions and 10% to 22% fragments by the authors' own tagger; about 1% to 2% were complete attempts.
- GPQA letter parsing at 128 tokens: 28% of samples parsed some letter, only 3% via an explicit marker. Among parsed letters, A made up 57% and I 17% (articles and pronouns picked up by the fallback), and letters E to J appeared on a four-option task.
- The verifier scoring path matches the authors' `_score_continuations_batched` to within 0.09 nats (bf16).

## Code-level observations to test (from reading the pinned code, not yet measured at scale)

1. The fixed verifier (`qwen3_17b_gsm8k512_verifier_yesno_v1`) is not released. The released recipe (`build_verifier_datasets.py`) uses other questions' gold answers as negatives and trains on `prompt\nresponse`, but scoring reads a ` yes`/` no` continuation. We therefore reconstruct the verifier (see `DEVIATIONS.md`).
2. Base candidates are the bare extracted last line; CACC completion candidates are multi-line reasoning text. The verifier sees different input formats in the two arms (`cacc_bare` arm controls for this).
3. `_extract_prediction` falls back to the last line, and numeric matching takes the last number in it, so truncated fragments can count as parsed candidates and as oracle hits.
4. CACC adds a batch of 4 completions (up to 160 tokens each) per question. The paper states total inference cost is not matched, so the equal-effort baselines in the plan (longer budget, resampling through the same machinery, majority vote over the same samples) are the test of attribution.
5. GPQA Base (11/198) and CACC (38/198) are both at or below the 25% chance level of a four-option question, and the paper's own majority-vote control on GPQA (16.67% to 19.70%) is also below chance.

## Decisions needed

- Whether to release more Modal budget to finish (about $4 to $6), or leave this as a documented, unrun design.
