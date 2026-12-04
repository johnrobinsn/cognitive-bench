# Introducing CognitiveBench (`v0.1.0-rfc`): Measuring the Knowledge-Free Cognitive Core

*(Draft launch memo for GitHub Discussions / X / r/LocalLLaMA / Hacker News)*

---

In his October 2025 interview with Dwarkesh Patel, Andrej Karpathy framed one of the cleanest architectural questions in modern AI: today's LLMs spend huge parameter capacity acting as a **blurry compressed database of static internet trivia**, conflating encyclopedic memorization with algorithmic reasoning — predicting that once trivia is offloaded, strong **"cognitive cores"** could eventually be as small as **~1B parameters**.

Inspired by that vision, CognitiveBench introduces a practical **Weight-Class × Architecture stratification** (spotlighting today's **Featherweight `≤ 4.5B`** class against **Middleweight `15B–40B`** references) to measure how much executive cognition and tool-use efficiency we can pack into small local models.

Trying to answer that question exposes an immediate evaluation gap:
- **MMLU / GPQA** punish models for *not* memorizing trivia.
- **LLM-judged arenas** reward verbose prose and miss subtle tool/state mistakes.
- **Single-pass tool benchmarks** rarely measure parallel batching, 2-tier query cost, collateral damage, Stroop inhibition, silent rule-shift perseveration, or priority memory eviction.

Today we are opening **`CognitiveBench v0.1.0-rfc`** (Apache-2.0) — a **100% deterministic, zero-trivia, zero-LLM-judge** benchmark of **6 executive pillars (`150` procedurally seeded cases)** with a CI-verified **`100.0%` Oracle** and **`0.00%` Dummy floor**, stratified by **Weight Class (`Featherweight ≤4.5B`, `Lightweight ≤15B`, `Middleweight ≤40B`, `Heavyweight / Proprietary`) × Architecture (`dense`, `moe`, `looped`, `moe-looped`) × Reasoning Mode (`direct` vs. `thinking`)**.

---

### Four Surprising Takeaways from the Initial `v0.1.0-rfc` Baselines (`seed=202601`)

We evaluated 4 public open models spanning 3 distinct families and architectures (`Qwen/Qwen3.8-27B-FP8`, `thinkingmachines/Inkling-2-Mini`, `google/gemma-4-E4B-it`, and `Qwen/Qwen3.5-4B`):

1. **Featherweight models are already knocking on Middleweight's door — at a steep token tax.**
   - `google/gemma-4-E4B-it (thinking)` (`4.5B` effective active / `8.0B` total w/ PLE) hits **`88.02 / 100`**, only **5.17 pts** behind `Qwen/Qwen3.8-27B-FP8 (thinking)` (**`93.19`**) at `6×` fewer effective active parameters — **but burns `2.4×` more completion tokens/case** (`3,106` vs. `1,307`).
2. **Turning on "thinking" can actively *hurt* a 4B model.**
   - On stock `Qwen/Qwen3.5-4B`, enabling thinking *dropped* overall score from **`66.95 → 49.72`** while burning **`3.3×` more tokens** (`2,996` vs. `911` tok/case) spiraling on P4 Executive Control (`67.6 → 23.2`) and P5 Working Memory (`46.0 → 21.5`).
3. **Architecture changes *which* cognitive pillars dominate.**
   - `thinkingmachines/Inkling-2-Mini` (`5.4B` effective active / `26.4B` total **`moe-looped`**, middle 12 layers looped 3×) scores **`91.71`** overall — actually **beating `Qwen3.8-27B-FP8` on P5 Working Memory (`95.8` vs. `79.2`)**, while trailing on P1 Logic (`84.6` vs. `92.3`) and P4 Executive Control (`82.3` vs. `96.0`).
4. **Two Featherweight models with similar scores have opposite cognitive profiles.**
   - In `direct` mode, `Gemma-4-E4B-it` (`70.63`) leads `Qwen3.5-4B` (`66.95`) on P1 Logic (`73.1` vs `57.7`), P3 Planning (`75.0` vs `62.5`), and P6 Safety (`100.0` vs `84.6`), while `Qwen3.5-4B` beats Gemma by **+20.3 points** on P4 Executive Control (`67.6` vs `47.3`).

---

### Why `v0.1.0-rfc` First (and What We Want Feedback On Before `v1.0`)

We are deliberately releasing this as an **open RFC** before freezing `v1.0`:
- **Honest headroom check:** `direct` mode already has strong headroom (`67 → 77`), while `thinking` mode on strong models still hits `100.0` on P2 and P6 (`93.2` overall on `27B`). For `v1.0`, we plan to raise the ceiling on *practical* agent difficulty (SAGA rollback DAGs, multi-turn goal-drift traps, cross-function bugs) rather than clerical length.
- **Multi-Submission Independent Verification:** Anyone can submit a scorecard PR (`cognitive-bench ... --submitted-by <handle>`). CI deterministically recomputes every pillar and headline score from the 150 per-case records, and when `≥ 2` independent handles agree within `±2.5` points, the entry automatically earns **`✓ verified (N×)`** — no central bottleneck required.
- **Planned `v0.2` Companion Tracks:**
  - **`CognitiveBench-Horizon` (`8K → 1M`):** Comparing `raw-window` long-context models head-to-head against **`memory-managed` (`L*` / hierarchical / episodic memory)** featherweight cores on the exact same `1M`-token stream of mutating state.
  - **`CognitiveBench-Omni`:** Future deterministic multimodal executive tracks (vision, audio, and GUI state tracking).

**Try it on your favorite local model or API in ~3 minutes** (`uv sync --all-extras && uv run cognitive-bench --oracle`), open an Issue with what breaks, or submit a PR to verify an existing baseline!
