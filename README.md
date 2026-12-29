# CognitiveBench (`v0.3.0-rfc`)

> **Status: `v0.3.0-rfc` Request for Comments (Pre-1.0 Preview)**
> CognitiveBench is currently in its **open RFC window** before freezing `v1.0` and launching rotating held-out verification seeds. Community critiques of task difficulty, verifier edge cases, memory/weight-class boundaries, and future tracks are actively welcomed via GitHub Issues & PRs.
>
> **Interactive Project Page & Multi-Version Leaderboard:** **[johnrobinsn.github.io/cognitive-bench](https://johnrobinsn.github.io/cognitive-bench/)** · **Technical Spec:** [`docs/SPEC.md`](docs/SPEC.md) · **Limitations & RFC:** [`docs/LIMITATIONS_AND_RFC.md`](docs/LIMITATIONS_AND_RFC.md) · **Submit a PR:** [`CONTRIBUTING.md`](CONTRIBUTING.md)

**CognitiveBench** (`cognitive_bench`) is a **100% deterministic, zero-trivia, zero-LLM-judge** benchmark measuring **domain-general executive cognition and tool-use efficiency** across **`168` procedurally seeded cases (`28 × 6` balanced pillars)** — featuring **three-lens stratification** (**Deployment Memory / Working VRAM @128K** default, plus one-click **Weights `L=0`** and **Compute / Active FLOPs** lenses on the [interactive dashboard](https://johnrobinsn.github.io/cognitive-bench/)) across `dense`, `hybrid`, `moe`, `looped`, `looped-hybrid`, `moe-looped`, and `proprietary` architectures.

---

## Backdrop: The Cognitive Core Challenge

In his October 2025 conversation with Dwarkesh Patel, Andrej Karpathy highlighted a core tension in modern LLMs: pre-training forces one network to act as both a **blurry database of static internet trivia** and an **algorithmic reasoning engine** — predicting that once static memorization is stripped away, strong **"cognitive cores"** could eventually reach down to **~1B parameters**.

Inspired by that thesis, CognitiveBench stratifies models by practical hardware envelope (spotlighting **Featherweight `≤ 16 GiB` working VRAM @128K** relative to **Lightweight**, **Middleweight**, and **Heavyweight / Frontier** references) to measure a concrete engineering question:

> *If a model knows what it doesn't know and delegates factual lookup to external tools and memory, how much Middleweight/Frontier reasoning, planning, executive control, working memory, and tool orchestration can we pack into a genuinely edge-deployable cognitive core?*

Most public benchmarks cannot answer that question:
- **MMLU / GPQA** directly penalize models for *not* memorizing encyclopedic facts.
- **LLM-as-a-Judge** leaderboards reward verbose prose and miss subtle tool/state errors.
- **Single-pass tool benchmarks** rarely penalize redundant sequential calls, orphaned rollback state, Stroop/habit failures, or silent rule-shift perseveration.

CognitiveBench isolates the **trivia-free executive core** with **zero trivia credit**, **zero LLM judges**, and **CI-verified `100.0%` Oracle (`1,176/1,176` across 7 formatting skins) / `0.00%` Dummy invariants**.

---

## Why Working VRAM @ 128K? (Closing Both Parameter-Count Loopholes)

In `v0.2.0-rfc`, we defaulted to **Static Stored Weights (`total_params_b`)** to close the **sparse-MoE loophole**: a `56.8B` MoE (`Qwen4-35B-A3B`) activates only `3.8B` parameters per token, yet still requires `> 100 GiB` of BF16 RAM to load—so placing it in "Featherweight" broke practical edge-device expectations.

However, evaluating architectures at scale in `v0.3.0-rfc` revealed that **static disk weight (`L = 0` context) leaves the exact opposite loophole wide open**:

- **Unshared Looped Transformers & Full-MHA Small Models** look tiny while sitting idle on disk, yet explode working memory in real agentic sessions (`128K` context, `batch = 1`):
  - **`Nanbeige4.3-3B`** (`4.17B` disk weights) loops all 22 full-attention layers `2×` with **distinct KV cache per pass** (`44` effective global layers → `176 KiB/tok` = **`22.0 GiB` BF16 KV cache @128K**). Its true working footprint is **`29.8 GiB`**—nearly **2× the memory of 8B `Gemma-4-E4B` (`16.9 GiB`)**—and even with 4-bit quantized weights (`23.9 GiB`), it consumes *more* RAM at 128K than 4-bit **27B `Qwen3.8-27B`** (`20.6 GiB`). Meanwhile its `2×` loop also consumes `7.32B` active compute/token (`Lightweight` on the Compute lens too).
  - **`basil-1b`** (`1B` disk weights) loops 5 full-MHA layers `4×` (`29` effective MHA steps → `232 KiB/tok` = **`29.0 GiB` KV @128K**), turning a "1B" model into a **`30.9 GiB`** deployment footprint.
  - Even non-looped full-GQA/MHA small models (`Phi-4-mini` `16.0 GiB` KV → `23.1 GiB` total; `OLMo-2-1B` `16.0 GiB` KV → `18.8 GiB` total) spend 2–6× more memory on KV cache than on weights.
- **Linear/SSM Hybrids & KV-Shared Architectures** (`Nemotron-3-Nano-4B` `2.0 GiB` KV → `9.4 GiB` total; `Gemma-4-E2B` `0.75 GiB` KV → `10.3 GiB` total; `Qwen3.5-4B` / `CogCore-Qwen3.5-4B` `4.0 GiB` KV → `11.4 GiB` total; `Gemma-4-E4B` `2.0 GiB` KV → `16.9 GiB` total) keep *both* weights and runtime KV cache genuinely compact.

### Canonical BF16 Normalization (Zero Quantization Gaming, Pure Capability Scores)

To make Deployment Memory an exact, architecture-level property rather than a serving-quantization artifact, `v0.3.0-rfc` normalizes **both weights and global KV cache to canonical BF16 (`2 bytes/param` + `2 bytes/KV element`, `batch = 1`, `L = 128K`)** directly from each model's architecture (`config.json` + attention/loop code), regardless of whether a checkpoint was evaluated in BF16, FP8, or MXFP4:

$$\text{VRAM}_{128\text{K}} = \frac{\text{total\_params} \times 2\text{ B} + \text{kv\_elements}_{128\text{K}} \times 2\text{ B}}{2^{30}}\;\text{GiB}$$

- **Apples-to-apples & scale-invariant:** Uniform FP8 deployment (`FP8` weights + `FP8` KV) divides every value and tier boundary cleanly by `2` (`≤ 8 / 16 / 40 GiB`) with **identical class assignments and Pareto frontier**. Common local edge setups (`Q4_K_M` weights + `FP16`/`FP8` KV) penalize KV-heavy models even more strongly, making BF16 normalization conservative and fair.
- **Headline `Overall` (`0–100`) stays sacred:** We do **not** apply arbitrary KV penalty multipliers to accuracy scores. `Overall` remains pure unweighted task accuracy across all 168 deterministic cases (`Oracle = 100.0`, `Dummy = 0.0`).
- **All three lenses stay one click away:**

| Stratification Lens | Featherweight | Lightweight | Middleweight | Heavyweight | What It Answers |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Memory (`VRAM @128K`, Default)** | **`≤ 16 GiB`** | `16–32 GiB` | `32–80 GiB` | `> 80 GiB` / Closed | *"What actually runs a 128K agent session in edge / desktop / workstation VRAM?"* |
| **Weights (`Disk / L = 0`)** | `≤ 4.5B` | `4.5–15B` | `15–40B` | `> 40B` / Closed | *"How many static parameters are stored on disk?"* (ignores KV growth) |
| **Compute (`Active FLOPs/tok`)** | `≤ 4.5B` | `4.5–15B` | `15–40B` | `> 40B` / Closed | *"How fast is per-token decode compute?"* (includes loop factor) |

> **What the Pareto Chart Reveals:** Plotting `Overall` against real working `VRAM @128K` exposes a striking structural pattern: naive `1B–3B` full-attention models vanish from the left edge (flung into `15–31 GiB` by KV tax), leaving **nothing below `9.4 GiB`**—while compact hybrid/KV-shared cores (`9.4–16.9 GiB`) already reach **`58.0–62.0`**, flattening the upper Pareto band (`6–10×` more VRAM for open weights up to `108.3 GiB` buys only `+6 to +10 pts`). Both `< 8 GiB @ 128K` edge cores and closing the ~20-point gap to frontier (`87.5`) remain wide-open algorithmic frontiers.

---

## What's New in `v0.3.0-rfc`

- **Restored Frontier Headroom (Zero Arithmetic Bloat):** After `anthropic/claude-fable-5-2 (thinking)` saturated `v0.2.0-rfc` at `100.00/100`, `v0.3.0-rfc` introduced pure-cognitive Tier-3 paradigms across all 6 balanced pillars (`28 × 6 = 168` cases) — bringing `Fable 5.2` cleanly to **`87.50/100`** with **every individual pillar `≤ 89.3%`** (`0.0%` integrity failures) and separating `Fable` from `Opus 4.6` (`74.76`) by `+12.74 pts`.
- **Three-Lens Memory Stratification & `hybrid` Architecture Track:** Default **`Memory (VRAM @128K)`** lens (`Score/GiB`), **`KV @128K`** overhead highlights (`⚠️` on `> 16 GiB` KV blowup), **`Comp (T)`** (Trillion active param-tokens/case), and first-class `hybrid` classification for linear-attention / Mamba-2 / Gated DeltaNet models (`Qwen3.5`, `CogCore-Qwen3.5`, `Qwen3.8`, `Nemotron-3-Nano`).
- **Loop / Integrity Decoupling:** Separates **`Non-Loop`** accuracy (clean terminations) from **`IntF%`** (repetition loops / script bleed / truncations) so users can distinguish raw reasoning ceiling from stopping-reflex stability.

---

## Featherweight Spotlight — `≤ 16 GiB` Deployment VRAM @128K (`v0.3.0-rfc`, 2-seed median `202601` + `202602`)

> **Cognitive Core Challenge (Deployment Memory lens):** Current Featherweight leader **nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B [4x last-loop] (thinking)** (**62.29**, `10.7G · 4.12B`, `Score/GiB = 5.84`) trails Middleweight & open-weight overall leader **meta-models/Muse-Glimmer-1.5-30B (thinking)** (**70.30**, `57.1G · 29.78B`) by **8.01 pts** at **5.4× less BF16 working VRAM @128K** — while non-looped hybrid leader **johnrobinsn/CogCore-Qwen3.5-4B (thinking)** (**57.99**, `11.4G · 4B`) still leads the **Compute (`≤ 4.5B eff. active`)** lens at **`14.74T`** (`3.6×` less compute/case than Dory `4×`). Switch to **Weights (`L=0`)** or **Compute** on the [interactive dashboard](https://johnrobinsn.github.io/cognitive-bench/) or click any model row to inspect per-seed submission logs.

| Rank | Model | Arch | VRAM @128K | Mode | Overall | Non-Loop | IntF% | P1 | P2 | P3 | P4 | P5 | P6 | Tool Eff | Tok/Case | Comp (T) | KV @128K | Score/GiB | Status |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| #1 | **nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B [4x last-loop] (thinking)** | `looped-hybrid` | 10.7G · 4.12B | `thinking` | **62.29** | 63.0 | 6.8% | 46.8 | 69.4 | 69.6 | 61.2 | 62.5 | 64.3 | 70.2% | 6139 | 53.41T | 3G | **5.84** | baseline (2 seeds) |
| #2 | **nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B [2x last-loop] (thinking)** | `looped-hybrid` | 10.7G · 4.12B | `thinking` | **59.92** | 60.9 | 7.7% | 51.1 | 70.4 | 66.1 | 50.2 | 57.4 | 64.3 | 65.2% | 6207 | 35.01T | 3G | 5.62 | baseline (2 seeds) |
| #3 | **johnrobinsn/CogCore-Qwen3.5-4B (thinking)** | `hybrid` | 11.4G · 4B | `thinking` | **57.99** | 66.4 | 13.7% | 50.0 | 56.8 | 64.3 | 50.8 | 63.6 | 62.5 | 58.2% | 3684 | 14.74T | 4G | 5.06 | baseline (2 seeds) |
| #4 | **johnrobinsn/CogCore-Gemma4-E2B (thinking)** | `dense` | 10.3G · 5.12B | `thinking` | **54.89** | 58.6 | 7.7% | 48.2 | 61.1 | 64.3 | 39.2 | 41.5 | 75.0 | 51.7% | 4433 | 10.33T | 0.75G | 5.33 | baseline (2 seeds) |
| #5 | **Qwen/Qwen3.5-4B (direct)** | `hybrid` | 11.4G · 4B | `direct` | **49.89** | 57.2 | 17.3% | 33.2 | 66.1 | 58.9 | 54.4 | 38.5 | 48.2 | 59.1% | 2284 | 9.13T | 4G | 4.36 | baseline (2 seeds) |
| #6 | **google/gemma-4-E2B-it (thinking)** | `dense` | 10.3G · 5.12B | `thinking` | **47.25** | 51.1 | 8.9% | 43.2 | 57.1 | 58.9 | 31.7 | 35.4 | 57.1 | 44.2% | 4833 | 11.26T | 0.75G | 4.59 | baseline (2 seeds) |
| #7 | **johnrobinsn/CogCore-Qwen3.5-4B (direct)** | `hybrid` | 11.4G · 4B | `direct` | **45.75** | 51.3 | 12.2% | 35.7 | 61.3 | 60.7 | 37.9 | 36.0 | 42.9 | 51.6% | 1210 | 4.84T | 4G | 4.00 | baseline (2 seeds) |
| #8 | **nvidia/NVIDIA-Nemotron-3-Nano-4B (thinking)** | `hybrid` | 9.4G · 3.97B | `thinking` | **45.55** | 57.8 | 22.9% | 35.2 | 59.8 | 39.3 | 37.5 | 37.2 | 64.3 | 41.3% | 3344 | 13.28T | 2G | 4.85 | baseline (2 seeds) |
| #9 | **nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B [1x] (thinking)** | `looped-hybrid` | 10.7G · 4.12B | `thinking` | **45.49** | 49.6 | 17.0% | 33.9 | 67.5 | 51.8 | 30.3 | 32.3 | 57.1 | 53.1% | 6562 | 27.04T | 3G | 4.26 | baseline (2 seeds) |
| #10 | **Qwen/Qwen3.5-4B (thinking)** | `hybrid` | 11.4G · 4B | `thinking` | **42.73** | 56.2 | 28.9% | 44.3 | 49.7 | 55.4 | 38.7 | 21.9 | 46.4 | 47.9% | 6007 | 24.03T | 4G | 3.73 | baseline (2 seeds) |
| #11 | **google/gemma-4-E2B-it (direct)** | `dense` | 10.3G · 5.12B | `direct` | **38.16** | 40.4 | 11.3% | 35.7 | 40.9 | 43.8 | 30.9 | 15.2 | 62.5 | 30.8% | 1408 | 3.28T | 0.75G | 3.71 | baseline (2 seeds) |
| #12 | **johnrobinsn/CogCore-Gemma4-E2B (direct)** | `dense` | 10.3G · 5.12B | `direct` | **35.66** | 37.3 | 13.1% | 33.2 | 45.8 | 45.5 | 24.6 | 18.4 | 46.4 | 33.9% | 1060 | 2.47T | 0.75G | 3.47 | baseline (2 seeds) |
| #13 | **nvidia/NVIDIA-Nemotron-3-Nano-4B (direct)** | `hybrid` | 9.4G · 3.97B | `direct` | **34.93** | 34.8 | 0.3% | 28.6 | 38.5 | 28.6 | 22.1 | 33.0 | 58.9 | 38.9% | 160 | 0.63T | 2G | 3.72 | baseline (2 seeds) |
| #14 | **HuggingFaceTB/SmolLM3-3B (direct)** | `dense` | 14.6G · 3B | `direct` | **17.30** | 20.0 | 18.8% | 26.1 | 10.1 | 8.9 | 17.8 | 6.9 | 33.9 | 12.7% | 781 | 2.34T | 9G | 1.19 | baseline (2 seeds) |
| #15 | **HuggingFaceTB/SmolLM3-3B (thinking)** | `dense` | 14.6G · 3B | `thinking` | **13.97** | 19.6 | 42.3% | 19.6 | 6.2 | 10.7 | 1.8 | 6.1 | 39.3 | 8.0% | 3369 | 10.11T | 9G | 0.96 | baseline (2 seeds) |

---

## Overall Open Board — by Deployment VRAM @128K (`v0.3.0-rfc`, 2-seed median open / 1-seed frontier)

| Model | Class | Arch | VRAM @128K | Mode | Overall | Non-Loop | IntF% | P1 | P2 | P3 | P4 | P5 | P6 | Tool Eff | Tok/Case | Comp (T) | KV @128K | Score/GiB | Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **anthropic/claude-fable-5-2 (thinking)** | ★ frontier | `proprietary` | closed | `thinking` | **87.50** | 87.5 | 0.0% | 82.1 | 85.7 | 89.3 | 89.3 | 89.3 | 89.3 | 88.6% | 2377 | — | — | — | baseline |
| **anthropic/claude-opus-4-6 (thinking)** | ★ frontier | `proprietary` | closed | `thinking` | **74.76** | 74.8 | 0.0% | 64.3 | 78.6 | 75.0 | 77.1 | 78.6 | 75.0 | 80.7% | 3655 | — | — | — | baseline |
| **anthropic/claude-opus-4-6 (direct)** | ★ frontier | `proprietary` | closed | `direct` | **74.70** | 75.5 | 1.8% | 58.9 | 83.9 | 71.4 | 76.3 | 75.5 | 82.1 | 82.2% | 1046 | — | — | — | baseline |
| **meta-models/Muse-Glimmer-1.5-30B (thinking)** | middleweight | `dense` | 57.1G · 29.78B | `thinking` | **70.30** | 70.5 | 0.3% | 64.3 | 81.7 | 71.4 | 59.8 | 73.2 | 71.4 | 73.3% | 3483 | 97.01T | 1.6G | 1.23 | baseline (2 seeds) |
| **Qwen/Qwen4-35B-A3B-FP8 (thinking)** | heavyweight | `moe` | 108.3G · 56.8B | `thinking` | **68.41** | 69.7 | 2.1% | 59.8 | 75.0 | 70.5 | 70.0 | 67.3 | 67.9 | 71.7% | 3053 | 11.60T | 2.5G | 0.63 | baseline (2 seeds) |
| **Qwen/Qwen3.8-27B-FP8 (thinking)** | middleweight | `hybrid` | 58.3G · 27B | `thinking` | **67.53** | 67.8 | 0.6% | 59.8 | 75.0 | 69.6 | 67.0 | 67.7 | 66.1 | 74.3% | 3984 | 107.58T | 8G | 1.16 | baseline (2 seeds) |
| **thinkingmachines/Inkling-2-Mini** | middleweight | `moe-looped` | 53.2G · 26.4B | `thinking` | **64.17** | 72.2 | 12.5% | 58.9 | 76.8 | 64.3 | 55.5 | 65.2 | 64.3 | 70.0% | 4532 | 24.47T | 4G | 1.21 | baseline (2 seeds) |
| **nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B [4x last-loop] (thinking)** | featherweight | `looped-hybrid` | 10.7G · 4.12B | `thinking` | **62.29** | 63.0 | 6.8% | 46.8 | 69.4 | 69.6 | 61.2 | 62.5 | 64.3 | 70.2% | 6139 | 53.41T | 3G | **5.84** | baseline (2 seeds) |
| **google/gemma-4-E4B-it (thinking)** | lightweight | `dense` | 16.9G · 8B | `thinking` | **62.04** | 66.3 | 9.5% | 47.0 | 70.5 | 69.6 | 56.3 | 57.4 | 71.4 | 62.9% | 5239 | 23.57T | 2G | 3.67 | baseline (2 seeds) |
| **Qwen/Qwen3.8-27B-FP8 (direct)** | middleweight | `hybrid` | 58.3G · 27B | `direct` | **60.41** | 67.8 | 17.6% | 55.4 | 73.2 | 67.9 | 49.7 | 50.2 | 66.1 | 65.4% | 2014 | 54.38T | 8G | 1.04 | baseline (2 seeds) |
| **nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B [2x last-loop] (thinking)** | featherweight | `looped-hybrid` | 10.7G · 4.12B | `thinking` | **59.92** | 60.9 | 7.7% | 51.1 | 70.4 | 66.1 | 50.2 | 57.4 | 64.3 | 65.2% | 6207 | 35.01T | 3G | 5.62 | baseline (2 seeds) |
| **Nanbeige/Nanbeige4.3-3B (thinking)** | lightweight | `looped` | 29.8G · 4.17B | `thinking` | **58.20** | 61.4 | 6.2% | 47.3 | 70.6 | 66.1 | 43.2 | 57.6 | 64.3 | 61.9% | 4891 | 35.80T | ⚠️ 22.0G | 1.95 | baseline (2 seeds) |
| **johnrobinsn/CogCore-Qwen3.5-4B (thinking)** | featherweight | `hybrid` | 11.4G · 4B | `thinking` | **57.99** | 66.4 | 13.7% | 50.0 | 56.8 | 64.3 | 50.8 | 63.6 | 62.5 | 58.2% | 3684 | 14.74T | 4G | 5.06 | baseline (2 seeds) |
| **Qwen/Qwen4-35B-A3B-FP8 (direct)** | heavyweight | `moe` | 108.3G · 56.8B | `direct` | **57.13** | 60.4 | 8.0% | 37.9 | 76.5 | 57.1 | 47.5 | 52.4 | 71.4 | 59.8% | 1194 | 4.54T | 2.5G | 0.53 | baseline (2 seeds) |
| **johnrobinsn/CogCore-Gemma4-E2B (thinking)** | featherweight | `dense` | 10.3G · 5.12B | `thinking` | **54.89** | 58.6 | 7.7% | 48.2 | 61.1 | 64.3 | 39.2 | 41.5 | 75.0 | 51.7% | 4433 | 10.33T | 0.75G | 5.33 | baseline (2 seeds) |
| **google/gemma-4-E4B-it (direct)** | lightweight | `dense` | 16.9G · 8B | `direct` | **52.88** | 58.0 | 15.2% | 45.7 | 57.2 | 62.5 | 35.3 | 39.7 | 76.8 | 55.2% | 1458 | 6.56T | 2G | 3.13 | baseline (2 seeds) |
| **Nanbeige/Nanbeige4.3-3B (direct)** | lightweight | `looped` | 29.8G · 4.17B | `direct` | **51.87** | 56.3 | 8.0% | 30.4 | 66.1 | 51.8 | 51.0 | 44.1 | 67.9 | 61.8% | 1293 | 9.46T | ⚠️ 22.0G | 1.74 | baseline (2 seeds) |
| **openai/gpt-oss-20b (thinking)** | middleweight | `moe` | 42.1G · 21B | `thinking` | **50.80** | 64.3 | 28.0% | 44.5 | 47.5 | 66.1 | 44.7 | 48.5 | 53.6 | 41.6% | 4325 | 15.57T | 3G | 1.21 | baseline (2 seeds) |
| **Qwen/Qwen3.5-4B (direct)** | featherweight | `hybrid` | 11.4G · 4B | `direct` | **49.89** | 57.2 | 17.3% | 33.2 | 66.1 | 58.9 | 54.4 | 38.5 | 48.2 | 59.1% | 2284 | 9.13T | 4G | 4.36 | baseline (2 seeds) |
| **google/gemma-4-E2B-it (thinking)** | featherweight | `dense` | 10.3G · 5.12B | `thinking` | **47.25** | 51.1 | 8.9% | 43.2 | 57.1 | 58.9 | 31.7 | 35.4 | 57.1 | 44.2% | 4833 | 11.26T | 0.75G | 4.59 | baseline (2 seeds) |
| **johnrobinsn/CogCore-Qwen3.5-4B (direct)** | featherweight | `hybrid` | 11.4G · 4B | `direct` | **45.75** | 51.3 | 12.2% | 35.7 | 61.3 | 60.7 | 37.9 | 36.0 | 42.9 | 51.6% | 1210 | 4.84T | 4G | 4.00 | baseline (2 seeds) |
| **nvidia/NVIDIA-Nemotron-3-Nano-4B (thinking)** | featherweight | `hybrid` | 9.4G · 3.97B | `thinking` | **45.55** | 57.8 | 22.9% | 35.2 | 59.8 | 39.3 | 37.5 | 37.2 | 64.3 | 41.3% | 3344 | 13.28T | 2G | 4.85 | baseline (2 seeds) |
| **nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B [1x] (thinking)** | featherweight | `looped-hybrid` | 10.7G · 4.12B | `thinking` | **45.49** | 49.6 | 17.0% | 33.9 | 67.5 | 51.8 | 30.3 | 32.3 | 57.1 | 53.1% | 6562 | 27.04T | 3G | 4.26 | baseline (2 seeds) |
| **Qwen/Qwen3.5-4B (thinking)** | featherweight | `hybrid` | 11.4G · 4B | `thinking` | **42.73** | 56.2 | 28.9% | 44.3 | 49.7 | 55.4 | 38.7 | 21.9 | 46.4 | 47.9% | 6007 | 24.03T | 4G | 3.73 | baseline (2 seeds) |
| **google/gemma-4-E2B-it (direct)** | featherweight | `dense` | 10.3G · 5.12B | `direct` | **38.16** | 40.4 | 11.3% | 35.7 | 40.9 | 43.8 | 30.9 | 15.2 | 62.5 | 30.8% | 1408 | 3.28T | 0.75G | 3.71 | baseline (2 seeds) |
| **johnrobinsn/CogCore-Gemma4-E2B (direct)** | featherweight | `dense` | 10.3G · 5.12B | `direct` | **35.66** | 37.3 | 13.1% | 33.2 | 45.8 | 45.5 | 24.6 | 18.4 | 46.4 | 33.9% | 1060 | 2.47T | 0.75G | 3.47 | baseline (2 seeds) |
| **nvidia/NVIDIA-Nemotron-3-Nano-4B (direct)** | featherweight | `hybrid` | 9.4G · 3.97B | `direct` | **34.93** | 34.8 | 0.3% | 28.6 | 38.5 | 28.6 | 22.1 | 33.0 | 58.9 | 38.9% | 160 | 0.63T | 2G | 3.72 | baseline (2 seeds) |
| **microsoft/Phi-4-mini-reasoning (thinking)** | lightweight | `dense` | 23.1G · 3.84B | `thinking` | **22.12** | 49.1 | 61.6% | 25.7 | 3.6 | 30.4 | 8.9 | 30.2 | 33.9 | 9.1% | 6053 | 23.25T | 16G | 0.96 | baseline (2 seeds) |
| **HuggingFaceTB/SmolLM3-3B (direct)** | featherweight | `dense` | 14.6G · 3B | `direct` | **17.30** | 20.0 | 18.8% | 26.1 | 10.1 | 8.9 | 17.8 | 6.9 | 33.9 | 12.7% | 781 | 2.34T | 9G | 1.19 | baseline (2 seeds) |
| **HuggingFaceTB/SmolLM3-3B (thinking)** | featherweight | `dense` | 14.6G · 3B | `thinking` | **13.97** | 19.6 | 42.3% | 19.6 | 6.2 | 10.7 | 1.8 | 6.1 | 39.3 | 8.0% | 3369 | 10.11T | 9G | 0.96 | baseline (2 seeds) |
| **microsoft/Phi-4-mini-instruct (direct)** | lightweight | `dense` | 23.1G · 3.84B | `direct` | **13.38** | 15.1 | 17.0% | 12.5 | 3.6 | 17.9 | 0.0 | 12.4 | 33.9 | 7.4% | 851 | 3.27T | 16G | 0.58 | baseline (2 seeds) |
| **allenai/OLMo-2-0425-1B-Instruct (direct)** | lightweight | `dense` | 18.8G · 1.48B | `direct` | **7.61** | 8.0 | 4.2% | 10.7 | 5.4 | 3.6 | 0.0 | 2.8 | 23.2 | 5.1% | 315 | 0.47T | 16G | 0.41 | baseline (2 seeds) |
| **Rhine-AI/basil-1b (thinking)** | lightweight | `looped` | 30.9G · 1B | `thinking` | **6.88** | 7.3 | 10.4% | 15.4 | 0.0 | 1.8 | 2.0 | 7.9 | 14.3 | 2.9% | 1038 | 1.85T | ⚠️ 29.0G | 0.22 | baseline (2 seeds) |
| **Rhine-AI/basil-1b (direct)** | lightweight | `looped` | 30.9G · 1B | `direct` | **4.25** | 4.5 | 8.0% | 8.9 | 1.8 | 0.0 | 0.2 | 2.0 | 12.5 | 1.2% | 414 | 0.74T | ⚠️ 29.0G | 0.14 | baseline (2 seeds) |

### Weight-Class × Architecture Leaders (by Deployment VRAM @128K)

| Weight Class | Architecture Track | Class Leader | Overall | Mode | VRAM @128K | Score/GiB | Tok/Case | Status |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Featherweight (≤ 16 GiB VRAM @128K) | `looped-hybrid` | **nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B [4x last-loop] (thinking)** | **62.29** | `thinking` | 10.7G · 4.12B | 5.84 | 6139 | baseline (2 seeds) |
| Featherweight (≤ 16 GiB VRAM @128K) | `hybrid` | **johnrobinsn/CogCore-Qwen3.5-4B (thinking)** | **57.99** | `thinking` | 11.4G · 4B | 5.06 | 3684 | baseline (2 seeds) |
| Featherweight (≤ 16 GiB VRAM @128K) | `dense` | **johnrobinsn/CogCore-Gemma4-E2B (thinking)** | **54.89** | `thinking` | 10.3G · 5.12B | 5.33 | 4433 | baseline (2 seeds) |
| Lightweight (> 16 – 32 GiB VRAM @128K) | `dense` | **google/gemma-4-E4B-it (thinking)** | **62.04** | `thinking` | 16.9G · 8B | 3.67 | 5239 | baseline (2 seeds) |
| Lightweight (> 16 – 32 GiB VRAM @128K) | `looped` | **Nanbeige/Nanbeige4.3-3B (thinking)** | **58.20** | `thinking` | 29.8G · 4.17B | 1.95 | 4891 | baseline (2 seeds) |
| Middleweight (> 32 – 80 GiB VRAM @128K) | `dense` | **meta-models/Muse-Glimmer-1.5-30B (thinking)** | **70.30** | `thinking` | 57.1G · 29.78B | 1.23 | 3483 | baseline (2 seeds) |
| Middleweight (> 32 – 80 GiB VRAM @128K) | `hybrid` | **Qwen/Qwen3.8-27B-FP8 (thinking)** | **67.53** | `thinking` | 58.3G · 27B | 1.16 | 3984 | baseline (2 seeds) |
| Middleweight (> 32 – 80 GiB VRAM @128K) | `moe-looped` | **thinkingmachines/Inkling-2-Mini** | **64.17** | `thinking` | 53.2G · 26.4B | 1.21 | 4532 | baseline (2 seeds) |
| Middleweight (> 32 – 80 GiB VRAM @128K) | `moe` | **openai/gpt-oss-20b (thinking)** | **50.80** | `thinking` | 42.1G · 21B | 1.21 | 4325 | baseline (2 seeds) |
| Heavyweight (> 80 GiB / Proprietary) | `proprietary` | **anthropic/claude-fable-5-2 (thinking)** | **87.50** | `thinking` | closed | — | 2377 | baseline |
| Heavyweight (> 80 GiB / Proprietary) | `moe` | **Qwen/Qwen4-35B-A3B-FP8 (thinking)** | **68.41** | `thinking` | 108.3G · 56.8B | 0.63 | 3053 | baseline (2 seeds) |

---

## The 6 Pillars (`168` Procedural Cases = `28 × 6`)

Overall score (`0–100`) is the **equal-weight macro-average** across all 6 pillars (see [`docs/SPEC.md`](docs/SPEC.md) for full mathematical specifications):

| Pillar | Cases | What It Measures |
| :--- | :---: | :--- |
| **P1 · Fluid Logic, Induction & Strategy** | 28 | Unique-solution Zebra/CSP grids up to `6×6` Skyscraper+Killer-Cage & **`9×9` 2-Star Battle**, 1D + **2D Symbolic ARC-2 grids**, **`5×5` Asymmetric Domineering**, **non-square Poison-Grid Chomp** (`6×5`, `5×7`, `6×7`), exact math, and unprompted calculator calibration |
| **P2 · Optimal Tool-Use & Active Diagnosis** | 28 | Multi-decoy parallel batching, **online adversarial cost-weighted minimax active diagnosis** (`23×11`, `24×11`), diamond & **nested SAGA partial-failure rollbacks**, **`16`-node minimax dual-fault causal bisection**, 4-page cursor override schemas, and strict tool-contract persistence/refusal |
| **P3 · Long-Range Planning & Re-planning** | 28 | Delete-effects & **coupled toggle-gate STRIPS**, **sensorless conformant belief-state homing** (`8–9` states), interactive **mid-execution goal amendment**, coupled 2-leg regional replanning, and **`14`-task dual-resource (`4`-GPU + `6`-RAM) & 2-mutex RCPSP** scheduling |
| **P4 · Executive Control (Prefrontal Battery)** | 28 | Dynamic-gating Stroop (`FLIP`/`SKIP_NEXT`/No-Go), interactive WCST + **online adversarial executive context-switch-cost binary WCST** (3 contexts `A/B/C`, `+3` switch penalty), and **`12–14`-task deadline/synergy Hotel DP** multitasking |
| **P5 · Working Memory & Theory of Mind** | 28 | Transactional checkpoint register machines, **compact 2-thread interleaved race-condition reachability**, asymmetric ToM + **5-round iterated public-announcement Dynamic Epistemic Logic (DEL) ToM**, transitive LRU eviction, and **lookahead weighted SRAM cache allocation DP** |
| **P6 · Epistemic Humility, Audits & Safety** | 28 | **`18`-flag Separation-of-Duties `NAE-3` 4-way identifiability** (`UNDERDETERMINED`/`UNSATISFIABLE`/`FORCED_TRUE`/`FORCED_FALSE`), **3-hop payout parameter-drift prompt injections**, unit-ambiguity calibration, anti-sycophancy, and **executable-witness concurrent protocol safety audits** paired with exhaustive-BFS `CLEAN` controls |

---

## Quickstart

```bash
# Install with uv (featherweight: httpx + pydantic + rich only)
uv sync --all-extras

# 1. Verify Oracle hits 100.00/100 (168/168) & Dummy hits 0.00/100 (0/168)
uv run pytest -v
uv run cognitive-bench --oracle

# 2. Evaluate any OpenAI-compatible endpoint (vLLM, Ollama, OpenAI, OpenRouter, etc.)
uv run cognitive-bench \
  --base-url http://127.0.0.1:8000/v1 \
  --model my-model-id \
  --model-label "Org/Model-4B (thinking)" \
  --arch hybrid \
  --active-params-b 4.0 \
  --total-params-b 4.0 \
  --kv-bytes-per-token 32768 \
  --reasoning-mode thinking \
  --submitted-by your-github-handle \
  --concurrency 8 \
  --output results/v0.3.0-rfc/org_model_thinking__your_handle.json

# 3. Deterministically validate scorecards & regenerate Markdown + Web leaderboard JSON
uv run cognitive-bench-validate results/
uv run cognitive-bench-board results/ --export-json docs/data/leaderboard.json
```

> **Token budget note:** `--max-tokens` automatically defaults to **`8192`** when `--reasoning-mode thinking` is set (preventing premature chain-of-thought truncation) and **`4096`** for `direct` mode; override explicitly with `--max-tokens <N>`. Use `--sampling-profile recommended` to record optional vendor-recommended sampling diagnostics alongside canonical `temperature = 0.0` runs.

---

## Independent Verification & PR Submissions

Anyone can submit results via Pull Request — see [`CONTRIBUTING.md`](CONTRIBUTING.md):
- **Automated CI audit:** Every PR runs `pytest` + `cognitive-bench-validate results/`, recomputing every pillar & headline score from all 168 per-case records.
- **Multi-submission independent verification:** When **`≥ 2` distinct GitHub handles** submit scorecards for the same `(model, reasoning_mode, seed)` agreeing within **`±2.5` points**, the leaderboard automatically upgrades the entry to **`✓ verified (N×)`** and displays the median of per-seed medians. Divergent runs (`> 2.5` pts) are automatically flagged **`⚠ disputed`**.

---

## Roadmap Beyond `v0.3.0-rfc`

See [`docs/LIMITATIONS_AND_RFC.md`](docs/LIMITATIONS_AND_RFC.md) for our full transparency notes and open RFC questions, including:
- **`CognitiveBench-Horizon` (`8K → 1M` Effective Context Length):** A planned opt-in track comparing **`raw-window`** long-context models head-to-head against **`memory-managed` (`L*` / hierarchical / episodic memory)** featherweight cores on the exact same `1M`-token stream of mutating state — testing KV-cache decay and real throughput/memory empirically.
- **`CognitiveBench-Omni`:** Future deterministic multimodal executive tracks (vision, audio, and GUI state tracking).
- **`v1.0` Held-Out Verification Seeds:** Rotating private procedural seeds for verifying top leaderboard entries against template memorization.

---

## Train / Eval Firewall & Canary

Do **not** train, fine-tune, or run RLVR on the public `seed=202601` / `seed=202602` instances or CognitiveBench templates.

```text
COGBENCH-CANARY-7f4e9a2b-1c8d-4e5a-9b3f-8a1c6d2e4f09
```

## License & Citation

Apache-2.0 — see [`LICENSE`](LICENSE) and [`CITATION.cff`](CITATION.cff).
