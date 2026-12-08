# Introducing CognitiveBench (`v0.2.0-rfc`): Measuring the Knowledge-Free Cognitive Core

*(Draft launch memo for GitHub Discussions / X / r/LocalLLaMA / Hacker News)*

---

In his October 2025 interview with Dwarkesh Patel, Andrej Karpathy framed one of the cleanest architectural questions in modern AI: today's LLMs spend huge parameter capacity acting as a **blurry compressed database of static internet trivia**, conflating encyclopedic memorization with algorithmic reasoning — predicting that once trivia is offloaded, strong **"cognitive cores"** could eventually be as small as **~1B parameters**.

Inspired by that vision, CognitiveBench introduces a practical **Weight-Class × Architecture stratification** (spotlighting today's **Featherweight `≤ 4.5B`** class against **Middleweight `15B–40B`** references) to measure how much executive cognition and tool-use efficiency we can pack into small local models.

Trying to answer that question exposes an immediate evaluation gap:
- **MMLU / GPQA** punish models for *not* memorizing trivia.
- **LLM-judged arenas** reward verbose prose and miss subtle tool/state mistakes.
- **Single-pass tool benchmarks** rarely measure SAGA compensating rollbacks, active causal fault bisection, paginated policy synthesis, Stroop/WCST set-shifting, 2nd-order Theory of Mind, or subtle `cc`/`bcc` parameter-tampering prompt injection.

Today we are opening **`CognitiveBench v0.2.0-rfc`** (Apache-2.0) — a **100% deterministic, zero-trivia, zero-LLM-judge** benchmark of **6 executive pillars (`150` procedurally seeded cases, `0/22` saturated subtasks, `0/22` dead subtasks)** with a CI-verified **`100.0%` Oracle** and **`<2%` Dummy floor**, stratified by **Weight Class (`Featherweight ≤4.5B`, `Lightweight ≤15B`, `Middleweight ≤40B`, `Heavyweight / Proprietary`) × Architecture (`dense`, `moe`, `looped`, `moe-looped`) × Reasoning Mode (`direct` vs. `thinking`)**.

---

### Four Surprising Takeaways from the `v0.2.0-rfc` Baselines (`seed=202601`)

We evaluated **6 public open-weights models (`10` mode-separated scorecards)** spanning **5 organizations and 3 architectures** (`Qwen/Qwen3.8-27B-FP8`, `thinkingmachines/Inkling-2-Mini`, `google/gemma-4-E4B-it`, `openai/gpt-oss-20b`, `Qwen/Qwen3.5-4B`, and `HuggingFaceTB/SmolLM3-3B`):

1. **Zero saturated subtasks and a wide 75-point dynamic range (`20.6 → 95.8`).**
   - `Qwen/Qwen3.8-27B-FP8 (thinking)` leads at **`95.79`** (`143/150`), `thinkingmachines/Inkling-2-Mini` (`5.4B` eff. active `moe-looped`) lands at **`88.76`** (with zero `100.0` pillars!), and Featherweight leader `google/gemma-4-E4B-it (thinking)` hits **`83.54`** — trailing 27B by **`12.25 pts`** at **`6×` fewer effective active parameters** (burning `2.2×` more tokens/case: `3,689` vs. `1,677`).
2. **Real-world agentic tasks (SAGA rollbacks, causal fault bisection, few-shot induction, 2nd-order ToM) sharply separate Featherweight models.**
   - Across 4 Featherweight families, scores span **63 points**: `Gemma-4-E4B (thinking)` **`83.54`** > `openai/gpt-oss-20b` (`3.6B`-active MoE, **`69.99`**) > `Qwen3.5-4B` (`57.87` direct / `55.62` thinking) > `SmolLM3-3B` (`23.31` direct / `20.61` thinking).
3. **Architecture & test-time compute interact non-linearly on hard executive tasks.**
   - `Gemma-4-E4B` gains **`+22.3 pts`** from thinking (`61.28 → 83.54`), whereas `Qwen3.5-4B` actually drops slightly (`57.87 → 55.62`, burning `4×` more tokens at `5,118 tok/case`) as overthinking loops hurt P3/P4/P5, and `openai/gpt-oss-20b` (`3.6B` active MoE) delivers the top public **`Score/EffB` (`19.44`)** despite Harmony's sequential tool-calling penalty on P2 (`55.7`).
4. **Empirical variance check (`3×` same-seed + `3×` cross-seed `202601`–`202603`):**
   - Repeated same-seed runs at `temperature=0` show **`sd = 0.50`** on `Gemma-4-E4B (direct)` (BF16) and **`sd = 1.47`** on `Qwen3.8-27B-FP8 (direct)` (FP8); cross-seed spread across `202601`–`202603` is **`sd = 2.46–2.47` pts** — grounding our **`±2.5 pt`** independent verification band.

---

### Why `v0.2.0-rfc` First (and What We Want Feedback On Before `v1.0`)

We are deliberately releasing this as an **open RFC** before freezing `v1.0`:
- **Community stress-test:** Every one of the 22 subtasks now discriminates cleanly across open models (`0` dead, `0` saturated), and archived `v0.1.1-rfc` scorecards remain viewable side-by-side in the web board's version switcher.
- **Multi-Submission Independent Verification:** Anyone can submit a scorecard PR (`cognitive-bench ... --submitted-by <handle>`). CI deterministically recomputes every pillar and headline score from the 150 per-case records, and when `≥ 2` independent handles agree within `±2.5` points, the entry automatically earns **`✓ verified (N×)`**.
- **Planned Companion Tracks:**
  - **`CognitiveBench-Horizon` (`8K → 1M`):** Comparing `raw-window` long-context models head-to-head against **`memory-managed` (`L*` / hierarchical / episodic memory)** featherweight cores on the exact same `1M`-token stream of mutating state.
  - **`CognitiveBench-Omni`:** Future deterministic multimodal executive tracks (vision, audio, and GUI state tracking).

**Try it on your favorite local model or API in ~3 minutes** (`uv sync --all-extras && uv run cognitive-bench --oracle`), open an Issue with what breaks, or submit a PR to verify an existing baseline!
