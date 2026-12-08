# Limitations, Roadmap & `v0.1-rfc` Open Questions

> **Why this document exists:** Every benchmark has blind spots. Publishing ours explicitly during the `v0.1-rfc` window lets the community stress-test tasks, propose verifier fixes, and shape `v1.0` before the leaderboard freezes.

---

## 1. Intentional Scope Boundaries

CognitiveBench is **not** a universal measure of everything an LLM can do. Specifically, it intentionally excludes:
- **Encyclopedic / domain knowledge** (medicine, law, history, API memorization) — evaluate with GPQA / MMLU-Pro / domain-specific evals.
- **Subjective writing, instruction tone, and conversational aesthetics** — evaluate with IFEval, Arena-Hard, or human preference testing.
- **Multimodal vision/audio perception** — Core `CognitiveBench` is text + tool-use only so every LLM can run it cleanly without requiring a vision encoder.

---

## 2. Known Gaps Deferred Beyond `v0.1-rfc`

We consciously kept `v0.1-rfc` lean at **6 pillars (`150` cases)** so any local GPU or API can run the full suite in a few minutes. Four important knowledge-free capabilities are **not yet covered** and are prime candidates for `v0.2` / `v1.0`:

### A. Proposed `CognitiveBench-Horizon` Track (`8K → 1M` Effective Context Length)
Naive "needle-in-a-haystack" (NIAH) tests are largely solved by retrieval heads, while raw `32K` windows are too short for modern long-horizon goals (`128K–1M+`). Yet forcing `1M` raw tokens into Core `CognitiveBench` would OOM most local GPUs, cost tens of dollars per API run, and only evaluate raw KV-cache attention.

For `v0.2`, we propose an opt-in **`CognitiveBench-Horizon`** track scaling procedurally across **`8K → 32K → 128K → 512K → 1M` tokens** of mutating state, multi-hop chains, superseding rules, and cross-stream aggregation — explicitly supporting **two evaluation modes** on the exact same `1M`-token stream:
1. **`raw-window` mode:** Entire stream passed in the native context window (tests KV-cache / linear / hybrid attention decay).
2. **`memory-managed` mode (e.g. `L*` / hierarchical / episodic memory):** Stream delivered incrementally in chunks/episodes to a model paired with an external or learned memory controller — allowing a **Featherweight (`≤ 4.5B`) cognitive core + `L*` memory system** to compete head-to-head with a `1M`-context frontier model on **True Effective Horizon**!

### B. Shipped in `v0.2.0-rfc` (Formerly Deferred from `v0.1`)
Based on our pre-launch ceiling audit (`Qwen3.8-27B-FP8` reaching `99.27` on `v0.1.1-rfc`), we promoted three formerly deferred capabilities straight into **`v0.2.0-rfc`** while preserving 150 cases and zero clerical bloat:
- **Few-Shot Inductive Rule Discovery (P1):** Inferring unstated 2-step symbolic transformations from 4 examples and applying them to 2 unseen test inputs.
- **Transactional SAGA Rollbacks, Active Causal Fault Isolation & Cursor Pagination (P2):** Compensating rollback DAGs, `12–16`-node causal fault bisection, and 3-page `next_cursor` policy discovery.
- **1st & 2nd-Order Theory of Mind + Transitive Dependency Eviction (P5) + Procedural Stateful Code Audits & Parameter-Tampering Injections (P6):** Eliminating all saturated subtasks (`0/22` saturated, `0/22` dead across 10 open baselines).

### C. Future Multimodal Extension (`CognitiveBench-Omni`: Vision, Audio & Beyond)
Core `CognitiveBench` remains text + tool-use only so every language model can run it cleanly without requiring multimodal encoders. However, true local cognitive cores increasingly operate natively across **vision, audio, and GUI streams**. As a future companion track (`CognitiveBench-Omni`), we plan to explore deterministic, knowledge-free executive tasks across modalities — e.g., visual/spatial Raven-style grids, live UI/screenshot state verification, and interrupted spoken/audio working-memory streams.

---

## 3. Empirical Reproducibility & Variance (`v0.1.1-rfc`)

To ground our `±2.5`-point independent verification tolerance and check procedural seed balance, we ran **3× repeated same-seed runs (`seed=202601`, `temperature=0.0`)** and **3× distinct procedural seeds (`202601`, `202602`, `202603`)** on two reference models:

| Model (`direct`) | Same-Seed `202601` (3×) | Same-Seed SD | Cross-Seed `202601`–`202603` | Cross-Seed Mean ± SD |
| :--- | :---: | :---: | :---: | :---: |
| **google/gemma-4-E4B-it** (BF16) | `69.60, 68.77, 68.70` | **0.50** | `69.60, 67.14, 72.05` | **69.60 ± 2.46** |
| **Qwen/Qwen3.8-27B-FP8** (FP8) | `77.71, 79.07, 80.64` | **1.47** | `77.71, 81.83, 82.14` | **80.56 ± 2.47** |

**Takeaways:**
- Same-seed BF16 runs vary by `<1 pt` (`sd = 0.50`); FP8 dynamic batching introduces slightly more run-to-run noise (`sd = 1.47`, range `2.93`).
- Across distinct procedural seeds, empirical `sd` is `~2.46–2.47 pts`, confirming both stable cross-seed difficulty calibration and reasonable justification for our `±2.5 pt` multi-submitter consensus band (feedback welcome on whether `±3.0 pts` is preferable for quantized/API engines).
- **Serving provenance note:** `openai/gpt-oss-20b` (`68.46`) was evaluated on `vllm 0.34.0` using `--tool-call-parser openai --reasoning-parser openai_gptoss`; 4/150 multi-turn cases encountered upstream vLLM Harmony renderer ASGI `500` errors (all 9 other baseline scorecards completed with `0` runtime errors).

---

## 4. Train / Eval Firewall & Anti-Contamination Policy

1. **Strict Separation:** Never fine-tune, SFT, or run RLVR on the public `seed=202601` instances or copy CognitiveBench task templates into training mixtures.
2. **Canary String:** All pillar files and docs embed `COGBENCH-CANARY-7f4e9a2b-1c8d-4e5a-9b3f-8a1c6d2e4f09` for automated pre-training corpus filtering.
3. **Held-Out Seeds at `v1.0`:** Because all 150 tasks are procedurally generated from a single integer `--seed`, `v1.0` leaderboard audits can verify top entries on a rotating private seed to catch template memorization vs. genuine cognitive generalization.

---

## 5. Open RFC Questions for Community Feedback

Before freezing `v1.0`, we specifically invite GitHub Issues & PRs on:

1. **Difficulty & Headroom:** Are any of the 6 pillars still too close to ceiling on `27B–32B` or frontier reasoning models, or are any subtasks unfairly brittle for `4B` models?
2. **Weight-Class Cutoffs:** Do `Featherweight (≤ 4.5B)`, `Lightweight (≤ 15B)`, `Middleweight (≤ 40B)`, and `Heavyweight (> 40B / Proprietary)` — paired with `dense` / `moe` / `looped` / `moe-looped` tracks — capture the right boundaries, especially for PLE models like `Gemma-4-E4B` (`4.5B` eff / `8B` tot) and looped MoEs like `Inkling-2-Mini` (`5.4B` eff / `26.4B` tot)?
3. **Independent Verification Tolerance:** Is `±2.5` overall points across `≥ 2` independent submitters the right consensus threshold for automatic `✓ verified (N×)` status across different inference engines/quantizations?
4. **Priority for `v0.2`:** Should **`CognitiveBench-Horizon` (`8K → 1M` Raw vs. `L*` Memory-Managed)** or **Inductive Rule Discovery** land first?
