# Falsification attempt: Correct but Unselectable (CACC), arXiv 2610.32235

**Author:** Mackenzie Arevalo, Mac Labs AI

Paper: [arXiv:2610.32235](https://arxiv.org/abs/2610.32235). Authors' code: [drongzzz0/CACC-nips](https://github.com/drongzzz0/CACC-nips), pinned at `8fdf207`.

Private, extra reproduction. It is not one of the five NeurIPS 2026 ML-Intern Repro submissions.

## Links

- Hugging Face Space (private): [mackenzietechdocs/repro-2610.32235-cacc](https://huggingface.co/spaces/mackenzietechdocs/repro-2610.32235-cacc)
- Traces dataset (private): [mackenzietechdocs/repro-2610.32235-cacc-traces](https://huggingface.co/datasets/mackenzietechdocs/repro-2610.32235-cacc-traces)

## Verdict: falsified

The pre-registered rule in `PREREGISTRATION.md` is applied to the primary setting (hybrid-p6 retention, reconstructed `vcand` verifier, paired bootstrap 10,000 resamples, seed 14251, percentile 95% intervals).

- **C1 reproduced** on both numeric sets: CACC beats the paper's 128-token Base, the interval excludes 0, and the lift is at least 3 pp on GSM8K and 4 pp on competition_math.
- **C2 failed on both numeric sets:** longer token budgets and majority vote over the same 16 samples beat CACC by large, significant margins. Four plain extra samples pushed through the authors' own completion machinery (`resample4`) do *not* beat CACC, so the motif-completion step is doing something relative to that narrow control. It is not what produces the headline lift against a truncated 128-token Base.
- Under the pre-registered rule, when the attribution claim collapses against an equal-effort baseline on both numeric sets, the result is **falsified**, even though the truncated-Base comparison itself reproduces.

This is a **paper and protocol issue**, not a bug in the authors' merge or tagging code. Those functions were imported unmodified. With the authors' raw prompt and a 128-token cap, Qwen3-1.7B almost never emits an end token: 99.96% of GSM8K samples and 99.97% of competition_math samples are still running at 128 tokens. A longer budget on the same samples, or a majority vote at 256 or 512 tokens, outperforms CACC. The paper itself notes that total inference cost is not matched (Sec. 4).

On GPQA Diamond, the paper's Base (11/198, 5.6%) and CACC (38/198, 19.2%) are at or below the 25% chance level of a four-option question. Our CACC rate (49/198, 24.7%) is consistent with chance (binomial P(≥ 49 | p = 0.25) = 0.560). Letter fallback parsing often picks up 'A' and 'I', and letters E–J appear.

Absolute accuracies are higher than the paper's (vLLM sampling and a reconstructed verifier; the paper's adapter was not released). The qualitative pattern — a real lift over truncated Base-128, reversed by a longer budget or a majority vote — is stable under the `dedupe_only` retention sensitivity and, for the longer-budget and majority-vote comparisons, under the zero-shot and released-recipe verifiers as well.

Modal spend: $3.99 actual (Modal billing report $4.00), cap $7, one preemptible A100 at a time. Deviations are in `DEVIATIONS.md`.

### Primary comparison (hyb6, vcand)

| Claim | Paper | Ours (acc, 95% CI) | CACC − Base-128 (paired 95% CI) |
|---|---|---|---|
| GSM8K, N = 1,319 | 0.2873 → 0.3632 | 38.82% (512/1,319) [36.22, 41.48] → 48.29% (637/1,319) [45.61, 50.99] | **+9.48 pp [+6.52, +12.51]** |
| competition_math numeric, N = 3,199 | 0.1519 → 0.2579 | 19.19% (614/3,199) [17.87, 20.59] → 27.79% (889/3,199) [26.26, 29.37] | **+8.60 pp [+7.06, +10.13]** |
| GPQA Diamond, N = 198 | 11/198 (5.6%) → 38/198 (19.2%) | 14/198 (7.1%) → 49/198 (24.7%) | see chance check below |

### Equal-effort arms minus CACC (primary; positive means the arm beats CACC)

| Arm | GSM8K | competition_math |
|---|---|---|
| Base, 256-token budget | **+16.15 pp [+13.04, +19.11]** | **+13.44 pp [+11.69, +15.19]** |
| Base, 512-token budget | **+17.66 pp [+14.56, +20.77]** | **+25.20 pp [+23.23, +27.10]** |
| Base + 4 plain resamples (same CACC post-processing) | −6.29 pp [−9.10, −3.49] | −8.57 pp [−10.10, −7.06] |
| Majority vote, same 16 samples @128 tokens | −27.52 pp [−30.55, −24.49] | −16.97 pp [−18.63, −15.32] |
| Majority vote, same 16 samples @256 tokens | **+24.41 pp [+21.46, +27.29]** | **+11.00 pp [+9.32, +12.72]** |
| Majority vote, same 16 samples @512 tokens | **+32.83 pp [+30.02, +35.71]** | **+34.82 pp [+32.98, +36.67]** |
| CACC with bare-answer candidates − Base-128 | +6.44 pp [+3.56, +9.40] | +6.28 pp [+4.78, +7.78] |

Point estimates for the winning arms, same primary setting: GSM8K Base-256 64.44%, Base-512 65.96%, majority vote @256 72.71%, @512 81.12% (CACC 48.29%). competition_math Base-256 41.23%, Base-512 52.99%, majority vote @256 38.79%, @512 62.61% (CACC 27.79%). Mean tokens in the 16-sample Base-128 pool are 2,048 on both sets (the cap); the Base-512 pool is 8,075 (GSM8K) and 8,099 (competition_math). CACC adds up to four 160-token completions per question.

`resample4` and majority vote at 128 tokens are *worse* than CACC. The interfaces that actually spend a longer generation budget are better.

## Truncation and parsing audit (Base samples)

|  | GSM8K | competition_math | GPQA |
|---|---|---|---|
| Samples (16 × N) | 21,104 | 51,184 | 3,168 |
| Truncated at 128 tokens | 99.96% | 99.97% | 100% |
| `Final answer:` marker inside 128 tokens | 35.60% | 11.58% | 7.45% |
| Authors' tagger, Base-128 pool: complete / fragment / partial | 1.1% / 20.5% / 78.4% | 1.8% / 18.2% / 79.9% | 2.4% / 11.7% / 85.9% |
| Base-128 errors (questions) | 807 / 1,319 | 2,585 / 3,199 | 184 / 198 |
| Of those, recoverable at 512 tokens (no correct extract at 128, pass@16 at 512) | 591 | 1,520 | 82 |
| Of those, selector miss (oracle already hit at 128) | 146 | 437 | 33 |

Pass@16 at 128 / 256 / 512: GSM8K 55.0% / 90.2% / 94.2%; competition_math 35.5% / 62.0% / 79.5%; GPQA 33.3% / 47.0% / 60.6%. Coverage is already high once the cap is raised; the 128-token Base is not a complete-attempt pool.

## GPQA chance check

Chance on a four-option question is 25%. Gold letters in our slice are roughly balanced (A 49, B 48, C 43, D 58). A constant guess of D would score 29.3%.

| System | k / 198 | Acc. | Wilson 95% CI | P(≥ k \| p = 0.25) |
|---|---|---|---|---|
| Paper Base | 11 | 5.6% | [3.1, 9.7] | ~1 (below chance) |
| Paper CACC | 38 | 19.2% | [14.3, 25.2] | — (paper 19.2% is at or below 25%) |
| Ours Base-128 (hyb6, vcand) | 14 | 7.1% | [4.3, 11.5] | 1.000 |
| Ours CACC | 49 | 24.7% | [19.3, 31.2] | 0.560 |
| Ours Base-512 | 33 | 16.7% | [12.1, 22.5] | 0.998 |
| Ours majority vote @512 | 44 | 22.2% | [17.0, 28.5] | 0.838 |

Among Base samples, 25.2% parse some letter and only 3.4% do so with an explicit marker. Of parsed letters, A is 62.8% and I is 15.1%; letters E–J appear on a four-option task. Fallback parsing is a large share of the selected letters (446 A's and 117 I's among fallback counts).

## Sensitivities (short)

The Base-128 → CACC lift remains under `dedupe_only` with `vcand` (GSM8K +7.13 pp [+4.47, +9.78]; competition_math +8.63 pp [+7.25, +10.00]) and under `hyb6` with the zero-shot and released-recipe verifiers. It does not remain under `dedupe_only` with those weaker verifiers (the CACC arm then ties or loses to Base-128). In every sensitivity, majority vote at 512 tokens and, on the numeric sets, Base-512 beat CACC. Full arm tables are in `results/metrics.json` and `results/analyze_stdout.txt`.

The verifier used in the paper was not released. Primary `vcand` was trained on 4,046 real Base-128 candidates from 512 GSM8K training questions (435 positives, 10.8%), LoRA r=8, α=16, 2 epochs, 506 steps, response-only loss at the ` yes` / ` no` position. The released recipe (`vrel`) was trained with the authors' own trainer (2,048 examples, 1 epoch, train loss 0.6083). A 64-pair check of our scorer against the authors' `_score_continuations_batched` had a maximum absolute difference of 0.26 nats (bf16) on the full vcand run.

## Layout

| Path | Contents |
|---|---|
| `PREREGISTRATION.md` | claims, fixed design choices, equal-effort arms, bootstrap setup, and the verdict rule, written before the full run |
| `scripts/` | Modal stages, local CPU pipeline, analysis, audit, and `falsify.py` |
| `run.sh` | stage order |
| `env/` | platform pins and dataset revisions |
| `results/` | per-question flags (no problem text), `metrics.json`, truncation and GPQA-chance audits, falsify screen |
| `DEVIATIONS.md` | every difference from the paper's protocol |

Raw samples, pools, and verifier pairs stay out of git. They include dataset text, and the GPQA license asks not to reveal question text in plain text. Rerun: `bash run.sh` with `CACC_DIR` pointing at the pinned authors' checkout and a Modal account; expected GPU cost is about $4.

## Explainer

## Takeaway
