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

We evaluated **6 public open-weights models (`10` mode-separated scorecards)** spanning **5 organizations and 3 architectures** (`Qwen/Qwen3.8-27B-FP8`, `thinkingmachines/Inkling-2-Mini`, `google/gemma-4-E4B-it`, `Qwen/Qwen3.5-4B`, `openai/gpt-oss-20b`, and `HuggingFaceTB/SmolLM3-3B`):

1. **Featherweight models span a massive 64-point cognitive spread (`28.4 → 92.3`) — and the leader is knocking on Middleweight's door.**
   - `google/gemma-4-E4B-it (thinking)` (`4.5B` eff. active / `8.0B` total w/ PLE) reaches **`92.34 / 100`**, trailing `Qwen/Qwen3.8-27B-FP8 (thinking)` (**`99.27`**) by **6.93 pts** at **`6×` fewer effective active parameters** — while burning **`2.2×` more thinking tokens/case** (`3,024` vs. `1,364`).
   - Meanwhile `Qwen/Qwen3.5-4B (thinking)` lands at **`70.60`** (at `4,612` tok/case), `openai/gpt-oss-20b` (`3.6B` active MoE) at **`68.46`**, and `HuggingFaceTB/SmolLM3-3B` at **`29.12`** (`direct`) / **`28.39`** (`thinking`).
2. **Thinking mode pays off unevenly across small models — and token budget matters hugely.**
   - Giving thinking models an unclipped **`8192`** per-turn default lifts `Gemma-4-E4B` by **+22.7 pts** (`69.60 → 92.34`) and `Qwen3.5-4B` by **+4.8 pts** (`65.78 → 70.60`, with P1 Logic jumping `57.7 → 84.6`, though at a `4.9×` token tax), whereas `SmolLM3-3B` sees **zero net gain** (`29.12 → 28.39`) despite burning `3.7×` more tokens.
3. **Architecture & tool-calling design shape *which* cognitive pillars dominate.**
   - `thinkingmachines/Inkling-2-Mini` (`5.4B` eff. active / `26.4B` total **`moe-looped`**) scores **`92.87`** overall with **`95.9%` tool efficiency** and **`95.8`** on P5 Working Memory.
   - `openai/gpt-oss-20b` (`3.6B` active **`moe`**) punches above its direct Featherweight peers on **P3 Planning (`79.2`)**, **P5 Working Memory (`66.4`)**, and **P6 Safety (`88.5`)**, but drops to **`51.4`** on P2 Tool Efficiency because Harmony emits sequential rather than parallel tool calls.
4. **Empirical variance check (`3×` same-seed + `3×` cross-seed `202601`–`202603`):**
   - Repeated same-seed runs at `temperature=0` show **`sd = 0.50`** on `Gemma-4-E4B (direct)` (BF16) and **`sd = 1.47`** on `Qwen3.8-27B-FP8 (direct)` (FP8 batching variance); cross-seed spread across `202601`–`202603` is **`sd = 2.46–2.47` pts** on both — grounding the leaderboard's **`±2.5 pt`** independent verification tolerance.

---

### Why `v0.1.0-rfc` First (and What We Want Feedback On Before `v1.0`)

We are deliberately releasing this as an **open RFC** before freezing `v1.0`:
- **Honest headroom check:** `direct` mode (`29.1 → 77.7`) and Featherweight `thinking` (`28.4 → 92.3`) already show wide dynamic range across all 6 pillars, while strong Middleweight `thinking` (`Qwen3.8-27B-FP8`, **`99.27`**) now approaches ceiling once `8192`-token budgets are unclipped. For `v1.0`, we plan to raise the frontier ceiling on *practical* agent difficulty (SAGA rollback DAGs, multi-turn goal-drift traps, deeper cross-function bugs) rather than clerical length.
- **Multi-Submission Independent Verification:** Anyone can submit a scorecard PR (`cognitive-bench ... --submitted-by <handle>`). CI deterministically recomputes every pillar and headline score from the 150 per-case records, and when `≥ 2` independent handles agree within `±2.5` points, the entry automatically earns **`✓ verified (N×)`** — no central bottleneck required.
- **Planned `v0.2` Companion Tracks:**
  - **`CognitiveBench-Horizon` (`8K → 1M`):** Comparing `raw-window` long-context models head-to-head against **`memory-managed` (`L*` / hierarchical / episodic memory)** featherweight cores on the exact same `1M`-token stream of mutating state.
  - **`CognitiveBench-Omni`:** Future deterministic multimodal executive tracks (vision, audio, and GUI state tracking).

**Try it on your favorite local model or API in ~3 minutes** (`uv sync --all-extras && uv run cognitive-bench --oracle`), open an Issue with what breaks, or submit a PR to verify an existing baseline!
