# Pre-registered analysis plan (written before any full-scale run)

Target: arXiv 2610.32235 ("Correct but Unselectable"), Table 1 numeric rows and the GPQA Diamond abstract claim.
Extra private falsification reproduction; not a NeurIPS 2026 ML-Intern Repro submission.

**Claims under test**

- C1 (numeric): with Qwen3-1.7B, 16 samples x 128 tokens, retained cap 8, a fixed yes/no verifier, CACC raises final accuracy
  on GSM8K (N = 1,319) from 0.2873 to 0.3632 and on competition_math numeric (N = 3,199) from 0.1519 to 0.2579.
- C2 (attribution): the gain comes from the candidate-interface layer, not from spending more generation.
  The paper itself says "total inference cost is not matched" (Sec. 4).
- C3 (GPQA Diamond, N = 198): Base 5.6% (11/198) to CACC 19.2% (38/198).

**Fixed design choices (made before looking at results)**

- Generator Qwen/Qwen3-1.7B, raw prompt (no chat template) as in the authors' code, T = 0.7, top-p 0.95, top-k 20 (the model's
  generation_config default, which the authors' HF `generate` inherits), 16 samples, seed 7. Base 128-token pool = the first 128
  tokens of each sample. Longer-budget arms reuse the same samples, so they are paired exactly.
- Primary retention policy: `text_prefix_numeric_fill`, 6 text-unique prefix candidates, cap 8 (the "hybridp6" label on the authors'
  pool names). Sensitivity: `dedupe_only`, numeric_or_text, cap 8 (the released README command).
- Primary verifier: our reconstruction `vcand` (the paper's adapter is not released). Sensitivities: zero-shot Qwen3-1.7B and the
  authors' released training recipe (`vrel`).
- Equal-effort arms (same verifier, same retained cap): Base at 256 and 512 new tokens; Base + 4 plain resamples pushed through the
  authors' own completion post-processing and slot-replacement merge ("resample4"); majority vote over the same 16 samples at
  128/256/512 tokens (no verifier); CACC with candidates reduced to bare answers ("cacc_bare").
- Statistics: question-level paired bootstrap, 10,000 resamples, seed 14251, percentile 95% intervals.

**Verdict rule**

- C1 reproduced on a dataset if the Delta CI excludes 0 and the point estimate is at least 3 pp (GSM8K) / 4 pp (competition_math).
- C2 holds on a dataset only if CACC beats every equal-effort arm (Base-512, resample4, majority vote at equal token cost) with a
  Delta CI that excludes 0.
- Verified: C1 and C2 on both numeric sets. Partially verified: C1 reproduces but C2 fails on at least one set. Falsified: C1 does not
  reproduce, or the claim collapses against an equal-effort baseline on both sets.
- C3 is judged against the 25% chance level of a 4-option question and against the paper's own below-chance Base.
