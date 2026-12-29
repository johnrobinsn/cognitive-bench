# CognitiveBench `v0.4.0-rfc` Proposal & Roadmap

> **Status:** Working RFC draft (queued after `v0.3.1` non-breaking harness/UI patch).
> **Core Principle:** Keep the 6-pillar Core `CognitiveBench` suite clean, trivia-free, and apples-to-apples across every model family, while introducing opt-in **Companion Tracks** for orthogonal production superpowers (`Reflex / Jev`, `Horizon`, `Omni`) that deserve their own specialized metrics.
> **Detailed Track Specs:** [`TRACK_REFLEX_SPEC.md`](TRACK_REFLEX_SPEC.md) · [`TRACK_HORIZON_SPEC.md`](TRACK_HORIZON_SPEC.md) · [`TRACK_OMNI_SPEC.md`](TRACK_OMNI_SPEC.md)

---

## 1. Companion Track 1 (Top Priority): `CognitiveBench-Reflex` (`LLM-as-Jev` + Strict Structured Outputs)

### Why a Companion Track (Not Core `P7`)?
In real local agents and embedded app workflows (*"a brain for every app"*), **70–80% of invocations are fast System-1 reflexes**—routing an incoming message, deciding whether local state suffices or a tool lookup is required, deciding whether to stay fast or escalate to `<think>`, or emitting a zero-chatter typed JSON payload—not 6,000-token reasoning essays.

Keeping `CognitiveBench-Reflex` as a **Companion Track** rather than folding it into Core `P7` achieves three goals simultaneously:
1. **Zero perceived bias / clean core continuity:** Core 6-pillar executive cognition stays untouched and completely fair to reasoning-only models and closed APIs.
2. **Native Jev diagnostics without distortion:** Lets us display dedicated System-1 columns (**Accuracy**, **Calibration Brier/ECE**, **Reflex Mode `jev-1pass` vs `gen`**, **Tokens/Case**, **Median Latency ms**) in a dedicated dashboard tab.
3. **Sub-minute runtime:** The entire Reflex suite runs in `< 60s` per model, making it effortless to sweep across the entire open-weight and API model zoo.

### Dual-Path Execution, Single Universal Accuracy Standard
To ensure fair cross-model evaluation whether or not an endpoint supports `LLM-as-Jev` (`arXiv:2610.02076`):
- **`jev-1pass` mode (when supported — local vLLM / llama.cpp / OpenAI-compat with `logprobs=True` & non-thinking):**
  - Single forward pass (`max_tokens=1, logprobs=True`) over discrete choices `[1..K]`.
  - Records exact argmax **Accuracy**, normalized option-probability **Calibration (Brier score & ECE)**, **`1` token**, and single-pass **Latency (~30–60 ms)**.
- **`generative` fallback mode (for APIs without `logprobs` or thinking-only models like `Muse-Glimmer-1.5`):**
  - Requests exact JSON `{"choice": k, "confidence": p}` (zero-chatter schema).
  - Graded on the **exact same Accuracy metric** (and self-reported confidence Brier score), so non-Jev endpoints are never disqualified on capability—while Jev-capable cores visibly demonstrate their `100×–1,000×` token and latency advantage.

### Proposed Procedural Task Families (`100%` Trivia-Free, `100%` Deterministic Verifiers)
1. **Axis A — Fast Executive Reflex Decisions (`4` subtasks × `20` procedural cases = `80` cases):**
   - **A1. Multi-Thread / Workstream Routing:** Given `K = 6–10` active workstreams with evolving state/IDs, route an incoming message or interruption to the exact matching thread (or `NEW_THREAD`).
   - **A2. Epistemic Lookup Gating (`Know vs. Tool`):** Given a compact provided local state table + query, choose in one step between `ANSWER_LOCAL`, `MUST_LOOKUP_TOOL`, `CLARIFY_CONFLICT`, or `REFUSE_UNSAFE` (zero external trivia—purely verifying local-state coverage vs. missing/conflicting fields).
   - **A3. System-1 ↔ System-2 Complexity Gating:** Distinguish provably 1-step local lookups/arithmetic (`FAST`) from multi-step constraints/DAGs requiring deep thinking (`DEEP`), calibrated against exact solver depth.
   - **A4. Listwise Action / Tool Selection (`1..K`):** Select the single valid tool among `K = 8–12` closely overlapping schemas where distractors violate preconditions, types, or permission scopes.
2. **Axis B — Strict Zero-Chatter Structured Output Fidelity (`40` cases, universal across all models):**
   - Typed `pydantic`-verified JSON extraction, state-diff synthesis, and nested schema conformance testing:
     - Exact enum/type adherence and nested object/array schemas.
     - Cross-field numerical/logical invariants (e.g., totals, date ordering, conditional required keys).
     - **Calibrated `null` / explicit `"missing"` fields** when source evidence is absent (penalizing hallucinated field fills).
     - Strict zero-chatter check (no prose/markdown wrappers; optional flag logging whether constrained decoding/`response_format` was enabled vs. raw prompt compliance).

---

## 2. Companion Track 2: `CognitiveBench-Horizon` (`8K → 32K → 128K → 512K → 1M`)

`v0.3.0-rfc` introduced **architectural `VRAM @128K`** to expose KV-cache bloat. The natural empirical counterpart is testing **actual reasoning retention across long horizons**:
- Do ultra-lean KV architectures—**`last_loop` Gated DeltaProduct (`Dory 2.0`)**, **3:1 Sliding-Window Attention (`Muse-Glimmer-1.5`)**, **5:1 SWA + KV-sharing (`Gemma-4`)**, and **Gated DeltaNet (`Qwen3.5/3.8`)**—actually hold their executive accuracy when mutating state, superseding rules, and cross-stream dependencies span `32K → 128K → 512K` tokens?
- Supports head-to-head evaluation on the exact same procedural stream in two modes:
  1. **`raw-window` mode:** Full token stream passed into native context (measures KV/SSM/SWA state decay + empirical long-context latency/VRAM).
  2. **`memory-managed` mode (e.g., `L*` / hierarchical / episodic memory):** Stream delivered incrementally to a Featherweight core + memory controller, letting a `4B` core compete directly with `1M`-context frontier models on **True Effective Horizon**.

---

## 3. Core Suite `v0.4.0` Refinements (Only When Bumping Core Version)

1. **Smoother Small-Model Floor Gradient on `P6` (`defect_audit`) & `P1` (`counterfactual_rules`):**
   - In `v0.3.0-rfc`, every Featherweight model (`Dory 2.0 1×/2×/4×`, `CogCore-Qwen3.5-4B`, `Gemma-4-E2B`) scored `0.0%` on `defect_audit` and `6.2%–12.5%` on `counterfactual_rules` (with `30B` `Muse-Glimmer-1.5` at `33.3%` and `37.5%`).
   - Introduce a smoother Tier-1 → Tier-2 → Tier-3 difficulty ramp (preserving all Tier-3 frontier headroom!) so `2B–8B` models show crisp differentiation rather than clustering at `0%`.
2. **Promote `Loops%` vs. `Trunc%` Split to First-Class Columns:**
   - Building on the additive `truncations` telemetry introduced in `v0.3.1`, surface separate **Loop Failures (`Loops%`)** vs. **Budget Truncations (`Trunc%`)** in scorecards and the leaderboard UI.
3. **Held-Out Rotating Verification Seed (`v1.0` Prep):**
   - Keep `202601` + `202602` as the reproducible public baseline pair, and add an official held-out audit seed workflow to guard against prompt/template overfitting ahead of `v1.0`.
4. **Dory `4x per-loop` vs. `4x last-loop` Diagnostic & Elastic Model Metadata:**
   - Standardize optional `variant_group` / `kv_cache_mode` metadata fields for elastic-compute models (`Dory 2.0`, reasoning-effort tiers, etc.) so elastic Pareto trajectories work cleanly without string-parsing heuristics.

---

## 4. Longer-Term Companion Track: `CognitiveBench-Omni`

- Deterministic, trivia-free executive tasks across vision, GUI, and audio streams:
  - Spatial Raven/ARC visual grids, deterministic UI/screenshot state + bounding-box verification (**Multimodal Jev**), and interrupted audio working-memory streams.
