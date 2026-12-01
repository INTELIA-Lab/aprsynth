# Reference run

Output of `aprsynth pipeline --config reference_run/config.yaml` (APRSynth 1.0.1, 100 samples, one generation worker). It is `configs/demo.yaml` with the port, GPU and paths of the machine used.

- Model: `Qwen/Qwen2.5-32B-Instruct`, revision `5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd`
- Serving: vLLM 0.20.1 (`uv sync --locked --extra serve`), Python 3.13
- Hardware: 1 x NVIDIA RTX PRO 6000 Blackwell (96 GB), driver 620.70.06
- Result: 69 samples selected and 31 rejected at threshold 8.5
