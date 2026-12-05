Modal Functions: Debian slim, Python 3.12, `vllm==0.34.0`, `peft==0.22.0`, `datasets`, `pyarrow`, `pandas`, `numpy`, `huggingface_hub`
(torch/transformers versions are whatever vllm 0.34.0 resolves; run `pip freeze` inside the image to lock them before a full run).
GPU: one preemptible A100 (`gpu="A100-40GB"`; Modal served an 80 GB part), `max_containers=1`.
Authors' code: github.com/drongzzz0/CACC-nips @ 8fdf207705958fdeaaebaaad153cd045dc4d7e34 (MIT), cloned into the image and imported unmodified.
Generator: Qwen/Qwen3-1.7B @ 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e.
Data: GSM8K test (openai/grade-school-math raw files), competition_math numeric test (jeggers/competition_math @ bd76e17d5b06797bc5ae48f30d0d9634c3255a86,
3,199 rows), GPQA Diamond (johnsonafool/gpqa @ 5a23a74145ca2f15c981879dda39287d12917dee, 198 rows, options shuffled with seed 7 by the authors' script).
