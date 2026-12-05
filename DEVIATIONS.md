# Deviations from the paper and the authors' code (planned for the full run)

Mackenzie Arevalo, Mac Labs AI. The full run did not execute; these describe the implemented pipeline.

1. **Verifier reconstructed.** The paper's adapter is unreleased. Primary `vcand`: LoRA (r 8, alpha 16, lr 2e-4, 2 epochs) on real sampled Base candidates of 512 GSM8K train questions, labeled by exact match, response-only loss at the ` yes`/` no` position. Sensitivities: zero-shot Qwen3-1.7B, and `vrel`, the released recipe run through the authors' own trainer unmodified.
2. **vLLM sampling instead of per-example HF `generate`.** Same decoding settings (T 0.7, top-p 0.95, top-k 20 inherited from the model's generation config, raw prompt, EOS `<|im_end|>`), per-request seeds. Not bitwise comparable to the authors' runs.
3. **Samples are generated once at up to 512 tokens and cut.** The Base 128-token pool is the first 128 tokens of each sample (same distribution as generating with that cap); longer-budget arms reuse the same samples. Four extra plain samples per question (160 tokens) feed the resample arm.
4. **Retention policy inferred.** The authors' pool names carry `hybridp6`; we read it as `text_prefix_numeric_fill` with 6 prefix candidates and run `dedupe_only` as a sensitivity. This is an inference from file names.
5. **Authors' code imported unmodified** for prompts, parsing, matching, tagging, completion post-processing and the slot-replacement merge. Only generation and the verifier differ.
6. **Datasets** are the authors' preparation scripts' sources (revisions in `env/PLATFORM.md`). GPQA text is never committed or published (the dataset asks not to reveal examples in plain text).
7. **Scope.** MMLU-Pro, the SP / CACC+SP rows and the Mistral/ARC controls are out of scope.
8. **Budget stop.** The full sampling stage was halted by the shared Modal budget limit.
