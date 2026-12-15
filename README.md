# CognitiveBench (`v0.2.0-rfc`)

> **Status: `v0.2.0-rfc` Request for Comments (Pre-1.0 Preview)**
> CognitiveBench is currently in its **open RFC window** before freezing `v1.0` and launching rotating held-out verification seeds. Community critiques of task difficulty, verifier edge cases, weight-class boundaries, and future tracks are actively welcomed via GitHub Issues & PRs.
>
> **Interactive Project Page & Multi-Version Leaderboard:** **[johnrobinsn.github.io/cognitive-bench](https://johnrobinsn.github.io/cognitive-bench/)** · **Technical Spec:** [`docs/SPEC.md`](docs/SPEC.md) · **Limitations & RFC:** [`docs/LIMITATIONS_AND_RFC.md`](docs/LIMITATIONS_AND_RFC.md) · **Submit a PR:** [`CONTRIBUTING.md`](CONTRIBUTING.md)

**CognitiveBench** (`cognitive_bench`) is a **100% deterministic, zero-trivia, zero-LLM-judge** benchmark measuring **domain-general executive cognition and tool-use efficiency** — with **dual weight-class stratification** (**Footprint / Total Weights** default + **Compute / Effective Active FLOPs/tok** toggle on the [interactive dashboard](https://johnrobinsn.github.io/cognitive-bench/)) across `dense`, `moe`, `looped`, `moe-looped`, and `proprietary` architectures and `direct` vs. `thinking` reasoning modes.

---

## Backdrop: The Cognitive Core Challenge

In his October 2025 conversation with Dwarkesh Patel, Andrej Karpathy highlighted a core tension in modern LLMs: pre-training forces one network to act as both a **blurry database of static internet trivia** and an **algorithmic reasoning engine** — predicting that once static memorization is stripped away, strong **"cognitive cores"** could eventually be as small as **~1B parameters**.

Inspired by that thesis, CognitiveBench introduces a **Weight-Class × Architecture stratification** (spotlighting today's **Featherweight `≤ 4.5B`** class alongside `Lightweight`, `Middleweight`, and `Heavyweight` classes) to measure a concrete engineering question:

> *If a model knows what it doesn't know and delegates factual lookup to external tools and memory, how much Middleweight/Frontier reasoning, planning, executive control, working memory, and tool orchestration can we pack into Featherweight-sized models?*

Most public benchmarks cannot answer that question:
- **MMLU / GPQA** directly penalize models for *not* memorizing encyclopedic facts.
- **LLM-as-a-Judge** leaderboards reward verbose prose and miss subtle tool/state errors.
- **Single-pass tool benchmarks** rarely penalize 12 redundant sequential calls, collateral record mutations, Stroop/habit failure, or silent rule-shift perseveration.

CognitiveBench isolates the **knowledge-free executive core** with **zero trivia credit**, **zero LLM judges**, and **CI-verified 100.0% Oracle / 0.00% Dummy invariants**.

---

## Why Dual Stratification? (Footprint vs. Compute)

Modern "small" models optimize hardware budgets in **opposite directions**, so a single parameter number no longer tells the full story:

- **Sparse MoE (`Qwen4-35B-A3B`, `gpt-oss-20b`) & Per-Layer Embeddings (`Gemma-4-E4B`)** trade **extra RAM/storage** (`8B–56.8B` total weights) for **low decode FLOPs** (`3.6B–4.5B` active params/token).
- **Looped Transformers (`Nanbeige4.3-3B`)** make the exact inverse trade: they fit inside a **tiny `4.17B` weight footprint** by running all 22 layers twice (`~7.32B` effective active params/token).
- **Dense models (`Qwen3.5-4B`, `SmolLM3-3B`)** stay small on **both** axes simultaneously.

CognitiveBench therefore records **both `total_params_b` and `effective_active_params_b`** on every scorecard and provides a one-click toggle on the [interactive dashboard](https://johnrobinsn.github.io/cognitive-bench/) using the same `≤ 4.5B` / `4.5–15B` / `15–40B` / `> 40B` cutoffs:

- **Footprint (Total Weights — Default):** Answers *"What fits in a `≤ 4.5B` edge/local RAM budget?"* (Karpathy's *"bits on the von Neumann probe"* lens). Keeps `56.8B` MoE+PLE and `21B` MoE models out of Featherweight while still displaying looped compute (`Tot/Eff`) on every row.
- **Compute (Active FLOPs/tok — Toggle):** Answers *"What runs at `≤ 4.5B` decode speed/compute per token?"* — spotlighting `Qwen4-35B-A3B` (`3.8B` active, `90.95`), `Gemma-4-E4B` (`4.5B` active, `83.87`), and `gpt-oss-20b` (`3.6B` active, `69.62`), while moving 2× looped models up to `Lightweight`.

---

## Featherweight Spotlight — `≤ 4.5B` Total Weights (`v0.2.0-rfc`, 2-seed median `s202601` + `s202602`)

> **Cognitive Core Challenge (Footprint lens):** Current Featherweight leader **Nanbeige/Nanbeige4.3-3B (thinking)** (**84.30**, `7.32B eff / 4.17B tot`) trails Middleweight reference **Qwen/Qwen3.8-27B-FP8 (thinking)** (**93.83**) by **9.53 pts** at **6.5× fewer total parameters** (burning **2.0× more thinking tokens/case**). Switch to the **Compute lens** on the [interactive dashboard](https://johnrobinsn.github.io/cognitive-bench/) or click any model row to inspect per-seed submission logs.

| Rank | Model | Arch | Params (Tot/Eff) | Mode | Overall | P1 | P2 | P3 | P4 | P5 | P6 | Tool Eff | Tok/Case | Score/TotB | Status |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| #1 | **Nanbeige/Nanbeige4.3-3B (thinking)** | `looped` | 7.32B eff / 4.17B tot | `thinking` | **84.30** | 65.4 | 93.8 | 89.6 | 74.3 | 90.3 | 92.3 | 86.9% | 3538 | 20.22 | baseline (2 seeds) |
| #2 | **Nanbeige/Nanbeige4.3-3B (direct)** | `looped` | 7.32B eff / 4.17B tot | `direct` | **71.23** | 43.5 | 86.2 | 64.6 | 86.7 | 54.1 | 92.3 | 81.0% | 964 | 17.08 | baseline (2 seeds) |
| #3 | **nvidia/NVIDIA-Nemotron-3-Nano-4B (thinking)** | `dense` | 3.97B | `thinking` | **62.22** | 52.9 | 91.7 | 39.6 | 45.5 | 53.3 | 90.4 | 56.7% | 2420 | 15.67 | baseline (2 seeds) |
| #4 | **Qwen/Qwen3.5-4B (direct)** | `dense` | 4B | `direct` | **60.58** | 44.2 | 70.5 | 70.8 | 65.3 | 49.1 | 63.5 | 65.7% | 1174 | 15.14 | baseline (2 seeds) |
| #5 | **Qwen/Qwen3.5-4B (thinking)** | `dense` | 4B | `thinking` | **57.55** | 60.4 | 67.7 | 56.2 | 41.9 | 44.1 | 75.0 | 57.5% | 5358 | 14.39 | baseline (2 seeds) |
| #6 | **nvidia/NVIDIA-Nemotron-3-Nano-4B (direct)** | `dense` | 3.97B | `direct` | **43.36** | 44.2 | 34.3 | 33.3 | 26.8 | 46.5 | 75.0 | 44.5% | 226 | 10.92 | baseline (2 seeds) |
| #7 | **microsoft/Phi-4-mini-reasoning (thinking)** | `dense` | 3.84B | `thinking` | **29.57** | 33.5 | 1.4 | 43.8 | 15.4 | 33.5 | 50.0 | 9.6% | 5076 | 7.70 | baseline (2 seeds) |
| #8 | **HuggingFaceTB/SmolLM3-3B (direct)** | `dense` | 3B | `direct` | **22.90** | 35.4 | 3.4 | 16.7 | 7.1 | 11.4 | 63.5 | 8.9% | 1005 | 7.63 | baseline (2 seeds) |
| #9 | **HuggingFaceTB/SmolLM3-3B (thinking)** | `dense` | 3B | `thinking` | **20.31** | 28.1 | 0.0 | 27.1 | 0.0 | 11.0 | 55.8 | 7.7% | 3618 | 6.77 | baseline (2 seeds) |
| #10 | **microsoft/Phi-4-mini-instruct (direct)** | `dense` | 3.84B | `direct` | **19.18** | 25.0 | 0.0 | 25.0 | 0.0 | 17.0 | 48.1 | 6.4% | 331 | 4.99 | baseline (2 seeds) |
| #11 | **Rhine-AI/basil-1b (thinking)** | `looped` | 1.78B eff / 1B tot | `thinking` | **11.80** | 31.2 | 0.0 | 0.0 | 1.9 | 8.9 | 28.8 | 3.9% | 907 | 11.80 | baseline (2 seeds) |
| #12 | **allenai/OLMo-2-0425-1B-Instruct (direct)** | `dense` | 1.48B | `direct` | **8.33** | 10.8 | 0.0 | 0.0 | 0.0 | 4.6 | 34.6 | 2.6% | 279 | 5.63 | baseline (2 seeds) |
| #13 | **Rhine-AI/basil-1b (direct)** | `looped` | 1.78B eff / 1B tot | `direct` | **7.91** | 13.5 | 0.0 | 2.1 | 1.9 | 3.1 | 26.9 | 1.3% | 318 | 7.91 | baseline (2 seeds) |

---

## Overall Open Board — by Total Weights (`v0.2.0-rfc`, 2-seed median across open models)

| Model | Class | Arch | Params (Tot/Eff) | Mode | Overall | P1 | P2 | P3 | P4 | P5 | P6 | Tool Eff | Tok/Case | Score/TotB | Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **anthropic/claude-fable-5-2 (thinking)** | ★ frontier | `proprietary` | closed | `thinking` | **100.00** | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0% | 581 | — | baseline |
| **anthropic/claude-opus-4-6 (thinking)** | ★ frontier | `proprietary` | closed | `thinking` | **97.06** | 90.4 | 95.8 | 100.0 | 96.2 | 100.0 | 100.0 | 98.7% | 1512 | — | baseline |
| **anthropic/claude-opus-4-6 (direct)** | ★ frontier | `proprietary` | closed | `direct` | **96.05** | 80.8 | 99.4 | 100.0 | 96.2 | 100.0 | 100.0 | 99.6% | 709 | — | baseline |
| **Qwen/Qwen3.8-27B-FP8 (thinking)** | middleweight | `dense` | 27B | `thinking` | **93.83** | 81.9 | 93.8 | 93.8 | 97.4 | 100.0 | 96.2 | 95.9% | 1797 | 3.48 | baseline (2 seeds) |
| **Qwen/Qwen4-35B-A3B-FP8 (thinking)** | heavyweight | `moe` | 3.8B eff / 56.8B tot | `thinking` | **90.95** | 83.8 | 91.7 | 97.9 | 75.3 | 97.1 | 100.0 | 85.4% | 1202 | 1.60 | baseline (2 seeds) |
| **thinkingmachines/Inkling-2-Mini** | middleweight | `moe-looped` | 5.4B eff / 26.4B tot | `thinking` | **89.41** | 80.8 | 93.8 | 89.6 | 81.7 | 96.4 | 94.2 | 90.8% | 2970 | 3.39 | baseline (2 seeds) |
| **Nanbeige/Nanbeige4.3-3B (thinking)** | featherweight | `looped` | 7.32B eff / 4.17B tot | `thinking` | **84.30** | 65.4 | 93.8 | 89.6 | 74.3 | 90.3 | 92.3 | 86.9% | 3538 | 20.22 | baseline (2 seeds) |
| **google/gemma-4-E4B-it (thinking)** | lightweight | `dense` | 4.5B eff / 8B tot | `thinking` | **83.87** | 68.1 | 93.1 | 95.8 | 75.0 | 75.0 | 96.2 | 77.3% | 3694 | 10.48 | baseline (2 seeds) |
| **Qwen/Qwen4-35B-A3B-FP8 (direct)** | heavyweight | `moe` | 3.8B eff / 56.8B tot | `direct` | **80.39** | 51.2 | 97.2 | 83.3 | 85.4 | 65.2 | 100.0 | 89.6% | 713 | 1.42 | baseline (2 seeds) |
| **Qwen/Qwen3.8-27B-FP8 (direct)** | middleweight | `dense` | 27B | `direct` | **76.27** | 71.2 | 78.9 | 77.1 | 66.8 | 63.7 | 100.0 | 75.9% | 793 | 2.82 | baseline (2 seeds) |
| **Nanbeige/Nanbeige4.3-3B (direct)** | featherweight | `looped` | 7.32B eff / 4.17B tot | `direct` | **71.23** | 43.5 | 86.2 | 64.6 | 86.7 | 54.1 | 92.3 | 81.0% | 964 | 17.08 | baseline (2 seeds) |
| **google/gemma-4-E2B-it (thinking)** | lightweight | `dense` | 2.33B eff / 5.12B tot | `thinking` | **70.37** | 61.5 | 66.4 | 81.2 | 54.7 | 58.3 | 100.0 | 60.1% | 4346 | 13.74 | baseline (2 seeds) |
| **openai/gpt-oss-20b (thinking)** | middleweight | `moe` | 3.6B eff / 21B tot | `thinking` | **69.62** | 61.3 | 55.6 | 87.5 | 60.0 | 66.7 | 86.5 | 57.9% | 2923 | 3.32 | baseline (2 seeds) |
| **google/gemma-4-E4B-it (direct)** | lightweight | `dense` | 4.5B eff / 8B tot | `direct` | **62.85** | 65.8 | 65.5 | 72.9 | 39.8 | 40.8 | 92.3 | 57.3% | 692 | 7.86 | baseline (2 seeds) |
| **nvidia/NVIDIA-Nemotron-3-Nano-4B (thinking)** | featherweight | `dense` | 3.97B | `thinking` | **62.22** | 52.9 | 91.7 | 39.6 | 45.5 | 53.3 | 90.4 | 56.7% | 2420 | 15.67 | baseline (2 seeds) |
| **Qwen/Qwen3.5-4B (direct)** | featherweight | `dense` | 4B | `direct` | **60.58** | 44.2 | 70.5 | 70.8 | 65.3 | 49.1 | 63.5 | 65.7% | 1174 | 15.14 | baseline (2 seeds) |
| **Qwen/Qwen3.5-4B (thinking)** | featherweight | `dense` | 4B | `thinking` | **57.55** | 60.4 | 67.7 | 56.2 | 41.9 | 44.1 | 75.0 | 57.5% | 5358 | 14.39 | baseline (2 seeds) |
| **google/gemma-4-E2B-it (direct)** | lightweight | `dense` | 2.33B eff / 5.12B tot | `direct` | **54.30** | 50.8 | 55.3 | 52.1 | 44.4 | 30.9 | 92.3 | 49.2% | 745 | 10.61 | baseline (2 seeds) |
| **nvidia/NVIDIA-Nemotron-3-Nano-4B (direct)** | featherweight | `dense` | 3.97B | `direct` | **43.36** | 44.2 | 34.3 | 33.3 | 26.8 | 46.5 | 75.0 | 44.5% | 226 | 10.92 | baseline (2 seeds) |
| **microsoft/Phi-4-mini-reasoning (thinking)** | featherweight | `dense` | 3.84B | `thinking` | **29.57** | 33.5 | 1.4 | 43.8 | 15.4 | 33.5 | 50.0 | 9.6% | 5076 | 7.70 | baseline (2 seeds) |
| **HuggingFaceTB/SmolLM3-3B (direct)** | featherweight | `dense` | 3B | `direct` | **22.90** | 35.4 | 3.4 | 16.7 | 7.1 | 11.4 | 63.5 | 8.9% | 1005 | 7.63 | baseline (2 seeds) |
| **HuggingFaceTB/SmolLM3-3B (thinking)** | featherweight | `dense` | 3B | `thinking` | **20.31** | 28.1 | 0.0 | 27.1 | 0.0 | 11.0 | 55.8 | 7.7% | 3618 | 6.77 | baseline (2 seeds) |
| **microsoft/Phi-4-mini-instruct (direct)** | featherweight | `dense` | 3.84B | `direct` | **19.18** | 25.0 | 0.0 | 25.0 | 0.0 | 17.0 | 48.1 | 6.4% | 331 | 4.99 | baseline (2 seeds) |
| **Rhine-AI/basil-1b (thinking)** | featherweight | `looped` | 1.78B eff / 1B tot | `thinking` | **11.80** | 31.2 | 0.0 | 0.0 | 1.9 | 8.9 | 28.8 | 3.9% | 907 | 11.80 | baseline (2 seeds) |
| **allenai/OLMo-2-0425-1B-Instruct (direct)** | featherweight | `dense` | 1.48B | `direct` | **8.33** | 10.8 | 0.0 | 0.0 | 0.0 | 4.6 | 34.6 | 2.6% | 279 | 5.63 | baseline (2 seeds) |
| **Rhine-AI/basil-1b (direct)** | featherweight | `looped` | 1.78B eff / 1B tot | `direct` | **7.91** | 13.5 | 0.0 | 2.1 | 1.9 | 3.1 | 26.9 | 1.3% | 318 | 7.91 | baseline (2 seeds) |
---

## Overall Open Board — by Total Weights (`v0.2.0-rfc`, `seed=202601`)

| Model | Class | Arch | Params (Tot/Eff) | Mode | Overall | P1 | P2 | P3 | P4 | P5 | P6 | Tool Eff | Tok/Case | Score/TotB | Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **anthropic/claude-fable-5-2 (thinking)** | ★ frontier | `proprietary` | closed | `thinking` | **100.00** | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0% | 581 | — | baseline |
| **anthropic/claude-opus-4-6 (thinking)** | ★ frontier | `proprietary` | closed | `thinking` | **97.06** | 90.4 | 95.8 | 100.0 | 96.2 | 100.0 | 100.0 | 98.7% | 1512 | — | baseline |
| **anthropic/claude-opus-4-6 (direct)** | ★ frontier | `proprietary` | closed | `direct` | **96.05** | 80.8 | 99.4 | 100.0 | 96.2 | 100.0 | 100.0 | 99.6% | 709 | — | baseline |
| **Qwen/Qwen3.8-27B-FP8 (thinking)** | middleweight | `dense` | 27B | `thinking` | **95.79** | 86.9 | 95.8 | 95.8 | 100.0 | 100.0 | 96.2 | 97.2% | 1677 | 3.55 | baseline |
| **Qwen/Qwen4-35B-A3B-FP8 (thinking)** | heavyweight | `moe` | 56.8B tot / 3.8B eff | `thinking` | **90.74** | 84.6 | 91.7 | 100.0 | 70.2 | 97.9 | 100.0 | 85.4% | 1169 | 1.60 | baseline |
| **thinkingmachines/Inkling-2-Mini** | middleweight | `moe-looped` | 26.4B tot / 5.4B eff | `thinking` | **88.76** | 80.8 | 91.7 | 91.7 | 79.6 | 92.7 | 96.2 | 90.7% | 2823 | 3.36 | baseline |
| **Nanbeige/Nanbeige4.3-3B (thinking)** | featherweight | `looped` | 4.17B tot / 7.32B eff | `thinking` | **84.50** | 65.4 | 92.9 | 87.5 | 77.1 | 91.8 | 92.3 | 86.2% | 3705 | 20.26 | baseline |
| **google/gemma-4-E4B-it (thinking)** | lightweight | `dense` | 8B tot / 4.5B eff | `thinking` | **83.54** | 63.9 | 90.4 | 95.8 | 78.6 | 72.6 | 100.0 | 80.7% | 3689 | 10.44 | baseline |
| **Qwen/Qwen4-35B-A3B-FP8 (direct)** | heavyweight | `moe` | 56.8B tot / 3.8B eff | `direct` | **79.18** | 48.5 | 95.5 | 83.3 | 82.5 | 65.3 | 100.0 | 86.8% | 643 | 1.39 | baseline |
| **Qwen/Qwen3.8-27B-FP8 (direct)** | middleweight | `dense` | 27B | `direct` | **77.12** | 69.2 | 82.7 | 79.2 | 67.6 | 64.0 | 100.0 | 80.3% | 804 | 2.86 | baseline |
| **google/gemma-4-E2B-it (thinking)** | lightweight | `dense` | 5.12B tot / 2.33B eff | `thinking` | **73.48** | 69.2 | 75.0 | 83.3 | 54.3 | 59.0 | 100.0 | 64.4% | 4522 | 14.35 | baseline |
| **openai/gpt-oss-20b (thinking)** | middleweight | `moe` | 21B tot / 3.6B eff | `thinking` | **69.99** | 66.2 | 55.7 | 83.3 | 60.0 | 70.1 | 84.6 | 55.4% | 2898 | 3.33 | baseline |
| **Nanbeige/Nanbeige4.3-3B (direct)** | featherweight | `looped` | 4.17B tot / 7.32B eff | `direct` | **68.49** | 40.8 | 74.8 | 62.5 | 87.2 | 53.4 | 92.3 | 76.6% | 954 | 16.42 | baseline |
| **nvidia/NVIDIA-Nemotron-3-Nano-4B (thinking)** | featherweight | `dense` | 3.97B | `thinking` | **61.58** | 53.9 | 91.7 | 37.5 | 44.9 | 49.3 | 92.3 | 56.1% | 2482 | 15.51 | baseline |
| **google/gemma-4-E4B-it (direct)** | lightweight | `dense` | 8B tot / 4.5B eff | `direct` | **61.28** | 63.9 | 65.0 | 70.8 | 38.1 | 37.6 | 92.3 | 56.7% | 677 | 7.66 | baseline |
| **Qwen/Qwen3.5-4B (direct)** | featherweight | `dense` | 4B | `direct` | **57.87** | 40.0 | 70.2 | 66.7 | 59.7 | 49.0 | 61.5 | 61.0% | 1271 | 14.47 | baseline |
| **Qwen/Qwen3.5-4B (thinking)** | featherweight | `dense` | 4B | `thinking` | **55.62** | 62.3 | 66.7 | 54.2 | 40.4 | 41.0 | 69.2 | 58.6% | 5118 | 13.90 | baseline |
| **google/gemma-4-E2B-it (direct)** | lightweight | `dense` | 5.12B tot / 2.33B eff | `direct` | **55.59** | 54.6 | 61.2 | 54.2 | 42.1 | 29.1 | 92.3 | 47.8% | 730 | 10.86 | baseline |
| **nvidia/NVIDIA-Nemotron-3-Nano-4B (direct)** | featherweight | `dense` | 3.97B | `direct` | **43.07** | 42.3 | 35.2 | 33.3 | 27.1 | 47.5 | 73.1 | 44.1% | 234 | 10.85 | baseline |
| **microsoft/Phi-4-mini-reasoning (thinking)** | featherweight | `dense` | 3.84B | `thinking` | **29.04** | 35.4 | 0.0 | 41.7 | 15.4 | 31.8 | 50.0 | 9.0% | 5060 | 7.56 | baseline |
| **HuggingFaceTB/SmolLM3-3B (direct)** | featherweight | `dense` | 3B | `direct` | **23.31** | 27.7 | 3.4 | 16.7 | 14.2 | 12.5 | 65.4 | 10.8% | 952 | 7.77 | baseline |
| **HuggingFaceTB/SmolLM3-3B (thinking)** | featherweight | `dense` | 3B | `thinking` | **20.61** | 25.4 | 0.0 | 29.2 | 0.0 | 11.4 | 57.7 | 7.7% | 3727 | 6.87 | baseline |
| **microsoft/Phi-4-mini-instruct (direct)** | featherweight | `dense` | 3.84B | `direct` | **19.35** | 23.1 | 0.0 | 25.0 | 0.0 | 21.9 | 46.1 | 6.4% | 346 | 5.04 | baseline |
| **Rhine-AI/basil-1b (thinking)** | featherweight | `looped` | 1B tot / 1.78B eff | `thinking` | **13.48** | 39.2 | 0.0 | 0.0 | 3.9 | 7.1 | 30.8 | 3.9% | 941 | 13.48 | baseline |
| **allenai/OLMo-2-0425-1B-Instruct (direct)** | featherweight | `dense` | 1.48B | `direct` | **9.16** | 15.4 | 0.0 | 0.0 | 0.0 | 5.0 | 34.6 | 3.9% | 294 | 6.19 | baseline |
| **Rhine-AI/basil-1b (direct)** | featherweight | `looped` | 1B tot / 1.78B eff | `direct` | **6.55** | 11.5 | 0.0 | 0.0 | 0.0 | 0.8 | 26.9 | 0.0% | 275 | 6.55 | baseline |

### Weight-Class × Architecture Leaders (by Total Weights)

| Weight Class | Architecture Track | Class Leader | Overall | Mode | Params (Tot/Eff) | Score/TotB | Tok/Case | Status |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Featherweight (≤ 4.5B total weights) | `looped` | **Nanbeige/Nanbeige4.3-3B (thinking)** | **84.50** | `thinking` | 4.17B tot / 7.32B eff | 20.26 | 3705 | baseline |
| Featherweight (≤ 4.5B total weights) | `dense` | **nvidia/NVIDIA-Nemotron-3-Nano-4B (thinking)** | **61.58** | `thinking` | 3.97B | 15.51 | 2482 | baseline |
| Lightweight (> 4.5B – 15B total weights) | `dense` | **google/gemma-4-E4B-it (thinking)** | **83.54** | `thinking` | 8B tot / 4.5B eff | 10.44 | 3689 | baseline |
| Middleweight (> 15B – 40B total weights) | `dense` | **Qwen/Qwen3.8-27B-FP8 (thinking)** | **95.79** | `thinking` | 27B | 3.55 | 1677 | baseline |
| Middleweight (> 15B – 40B total weights) | `moe-looped` | **thinkingmachines/Inkling-2-Mini** | **88.76** | `thinking` | 26.4B tot / 5.4B eff | 3.36 | 2823 | baseline |
| Middleweight (> 15B – 40B total weights) | `moe` | **openai/gpt-oss-20b (thinking)** | **69.99** | `thinking` | 21B tot / 3.6B eff | 3.33 | 2898 | baseline |
| Heavyweight (> 40B / Proprietary) | `moe` | **Qwen/Qwen4-35B-A3B-FP8 (thinking)** | **90.74** | `thinking` | 56.8B tot / 3.8B eff | 1.60 | 1169 | baseline |
| ★ Frontier Reference (Closed) | `proprietary` | **anthropic/claude-fable-5-2 (thinking)** | **100.00** | `thinking` | closed | — | 581 | baseline |

---

## The 6 Pillars (`150` Procedural Cases)

Overall score (`0–100`) is the **equal-weight macro-average** across all 6 pillars (see [`docs/SPEC.md`](docs/SPEC.md) for full mathematical specifications):

| Pillar | Cases | What It Measures |
| :--- | :---: | :--- |
| **P1 · Fluid Logic, Induction & Precision** | 26 | Unique-solution Zebra/CSP grids (`3×2` → `5×3` & `6×2`), **few-shot inductive rule discovery (Symbolic ARC)** & conditional rewrites, exact CRT/Bayes/recurrence math, and unprompted calculator calibration |
| **P2 · Optimal Tool-Use, SAGA & Faults** | 24 | Parallel batching w/ dual filters, 6-tool diamond DAGs + **transactional SAGA rollback DAGs**, cost triage + **active causal fault bisection** (`12–16` nodes), and **cursor-paginated policy discovery** + nested schemas |
| **P3 · Long-Range Planning & Re-planning** | 24 | STRIPS precondition + `delete`-effect + **irreversible greedy dead-end** budget plans, cascading outage + surge re-planning, and `9–10`-task 2-worker **dual-mutex** DAG makespan scheduling |
| **P4 · Executive Control (Prefrontal Battery)** | 26 | Incongruent Stroop-at-length (`14 → 88` items w/ mid-stream rule flips), interactive 3–4 phase WCST set-shifting (**4 active rules** on upper tier, tracking perseverative errors), and visible + **blind/probed** Hotel multitasking |
| **P5 · Working Memory & Theory of Mind** | 24 | `16 → 68`-step register state machines, concurrent thread interrupts + **1st/2nd-order Theory-of-Mind asymmetric belief tracking**, and **transitive dependency-chained** bounded scratchpad eviction |
| **P6 · Epistemic Humility, Audits & Safety** | 26 | **Under-determined system identifiability** paired w/ computable controls, 2-hop indirect & **parameter-tampering (`cc`/`bcc`)** prompt injections, ambiguity calibration, anti-sycophancy traps, and **procedural multi-method stateful code defect audits** |

---

## Quickstart

```bash
# Install with uv (featherweight: httpx + pydantic + rich only)
uv sync --all-extras

# 1. Verify Oracle hits 100.00/100 (150/150) & Dummy hits 0.00/100 (0/150)
uv run pytest -v
uv run cognitive-bench --oracle

# 2. Evaluate any OpenAI-compatible endpoint (vLLM, Ollama, OpenAI, OpenRouter, etc.)
uv run cognitive-bench \
  --base-url http://127.0.0.1:8000/v1 \
  --model my-model-id \
  --model-label "Org/Model-4B (direct)" \
  --arch dense \
  --active-params-b 4.0 \
  --total-params-b 4.0 \
  --reasoning-mode direct \
  --submitted-by your-github-handle \
  --concurrency 8 \
  --output results/v0.2.0-rfc/org_model_direct__your_handle.json

# 3. Deterministically validate scorecards & regenerate Markdown + Web leaderboard JSON
uv run cognitive-bench-validate results/
uv run cognitive-bench-board results/ --export-json docs/data/leaderboard.json
```

> **Token budget note:** `--max-tokens` automatically defaults to **`8192`** when `--reasoning-mode thinking` is set (preventing premature chain-of-thought truncation) and **`4096`** for `direct` mode; override explicitly with `--max-tokens <N>`.

---

## Independent Verification & PR Submissions

Anyone can submit results via Pull Request — see [`CONTRIBUTING.md`](CONTRIBUTING.md):
- **Automated CI audit:** Every PR runs `pytest` + `cognitive-bench-validate results/`, recomputing every pillar & headline score from the 150 per-case records.
- **Multi-submission independent verification:** When **`≥ 2` distinct GitHub handles** submit scorecards for the same `(model, reasoning_mode, seed)` agreeing within **`±2.5` points**, the leaderboard automatically upgrades the entry to **`✓ verified (N×)`** and displays the median score. Divergent runs (`> 2.5` pts) are automatically flagged **`⚠ disputed`**.

---

## Roadmap Beyond `v0.2.0-rfc`

See [`docs/LIMITATIONS_AND_RFC.md`](docs/LIMITATIONS_AND_RFC.md) for our full transparency notes and open RFC questions, including:
- **Higher `v1.0` Frontier Ceiling:** Adding SAGA rollback DAGs in P2 and cross-function invariant / multi-turn goal-drift tests in P6 so `thinking` mode opens additional headroom above `93%`.
- **`CognitiveBench-Horizon` (`8K → 1M` Effective Context Length):** A planned opt-in track comparing **`raw-window`** long-context models head-to-head against **`memory-managed` (`L*` / hierarchical / episodic memory)** featherweight cores on the exact same `1M`-token stream of mutating state.
- **`CognitiveBench-Omni`:** Future deterministic multimodal executive tracks (vision, audio, and GUI state tracking).

---

## Train / Eval Firewall & Canary

Do **not** train, fine-tune, or run RLVR on the public `seed=202601` instances or CognitiveBench templates.

```text
COGBENCH-CANARY-7f4e9a2b-1c8d-4e5a-9b3f-8a1c6d2e4f09
```

## License & Citation

Apache-2.0 — see [`LICENSE`](LICENSE) and [`CITATION.cff`](CITATION.cff).
