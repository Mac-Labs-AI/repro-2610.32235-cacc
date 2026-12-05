# Deviations from the paper and the authors' code

Mackenzie Arevalo, Mac Labs AI. Full-scale run completed. Primary numbers and the verdict are in `README.md` and `results/`.

1. **Verifier reconstructed.** The paper's adapter is unreleased. Primary `vcand`: LoRA (r 8, alpha 16, lr 2e-4, 2 epochs) on real sampled Base-128 candidates of 512 GSM8K train questions, labeled by exact match, response-only loss at the ` yes`/` no` position. The trained set had 4,046 candidates, 435 positives (10.8%), 506 steps; the step-500 training loss was 0.0838. Sensitivities: zero-shot Qwen3-1.7B, and `vrel`, the released recipe run through the authors' own trainer unmodified (2,048 examples, 1 epoch, train loss 0.6083, 448.5 seconds). Absolute accuracies are higher than the paper's under `vcand` and lower under zero-shot and `vrel`. The qualitative C1/C2 pattern on the numeric sets does not depend on `vcand` alone: Base-512 and majority vote at 512 tokens still beat CACC under the other verifiers.

2. **vLLM sampling instead of per-example HF `generate`.** Same decoding settings (T 0.7, top-p 0.95, top-k 20 inherited from the model's generation config, raw prompt, EOS `<|im_end|>`), per-request seeds, `max_model_len` 4096. Not bitwise comparable to the authors' runs. Generator pin: `Qwen/Qwen3-1.7B` at `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`.

3. **Samples are generated once at up to 512 tokens and cut.** The Base 128-token pool is the first 128 tokens of each sample (the same distribution as generating with that cap); longer-budget arms reuse the same samples, so they are paired exactly. Four extra plain samples per question (160 tokens) feed the resample arm.

4. **Retention policy inferred.** The authors' pool names carry `hybridp6`; we read it as `text_prefix_numeric_fill` with 6 prefix candidates and run `dedupe_only` as a sensitivity. This is an inference from file names. The primary verdict is reported for `hyb6`; `ded` is in `results/metrics.json`.

5. **Authors' code imported unmodified** for prompts, parsing, matching, tagging, completion post-processing and the slot-replacement merge. Only generation and the verifier differ. A 64-pair check of our yes/no log-prob scorer against the authors' `_score_continuations_batched` on the full `vcand` scoring run had a maximum absolute difference of 0.26 nats (bf16). An earlier smoke check on a smaller slice was 0.09 nats. Margins are used only to rank candidates already in a pool; we did not treat the 0.26-nat figure as a reason to stop.

6. **Context length 4096.** An earlier full-generation attempt with `max_model_len` 2048 failed request validation on one prompt longer than 2048 tokens and produced no samples. The successful run used 4096. No other generation setting changed.

7. **Datasets** are the authors' preparation scripts' sources (revisions in `env/PLATFORM.md`). GPQA text is never committed or published (the dataset asks not to reveal examples in plain text). Per-question result tables store only example ids and flags.

8. **Scope.** MMLU-Pro, the SP / CACC+SP rows and the Mistral/ARC controls are out of scope.

9. **Hardware.** One preemptible Modal A100 at a time (`max_containers=1`). Modal assigned a mix of 40 GB and 80 GB parts across stages. That does not change the samples or the scores. Total actual spend was $3.99 (Modal billing report $4.00) against a $7 per-paper cap.
