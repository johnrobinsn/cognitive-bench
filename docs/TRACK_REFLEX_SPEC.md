# `CognitiveBench-Reflex` Track Specification (`v0.4.0-rfc` Draft)

> **Track ID:** `reflex` (`CognitiveBench-Reflex`)
> **Status:** RFC Design Draft (Optional Companion Track — System-1 `LLM-as-Jev` + Strict Zero-Chatter Structured Outputs)
> **Benchmark Canary:** `COGBENCH-CANARY-7f4e9a2b-1c8d-4e5a-9b3f-8a1c6d2e4f09`

---

## 1. Motivation: Measuring the "Brain for Every App" Layer

Core `CognitiveBench` evaluates deliberate System-2 executive reasoning (`4K–8K` token budgets). In real embedded apps and local agent orchestrators, however, **70–80% of model invocations are fast System-1 reflexes**:
- Routing an incoming event or message to the right workstream/tool in `< 50 ms`.
- Gating whether local context suffices or an external tool lookup / deep `<think>` pass is required.
- Emitting **100% valid, zero-chatter typed JSON** conforming to strict nested application schemas without hallucinating missing fields.

Keeping `CognitiveBench-Reflex` as a **Companion Track** preserves Core 6-pillar impartiality while giving System-1 decision engines and `LLM-as-Jev` (`arXiv:2610.02076`) models an honest, fast (`< 60s` per model) yardstick.

---

## 2. Dual-Path Execution, Single Universal Accuracy Standard

Every model is graded on the **exact same Accuracy metric**, regardless of API capabilities:

| Reflex Mode (`--reflex-mode`) | Target Endpoints | Mechanics | Reported Diagnostics |
| :--- | :--- | :--- | :--- |
| **`jev-1pass`** | Open-weight servers supporting `logprobs=True` + non-thinking (`vLLM`, `llama.cpp`, OpenAI-compat) | Single forward pass (`max_tokens=1, logprobs=True`) over discrete option tokens `1..K`. Softmax over candidate token logprobs yields exact probability distribution $P(y \mid x)$. | **Accuracy**, **Brier Score**, **ECE**, **`1` tok/case**, **Latency (ms)** |
| **`generative`** *(auto-fallback)* | APIs without `logprobs` (Anthropic) or thinking-only models (`Muse-Glimmer-1.5`) | Strict 1-shot JSON `{"choice": k, "confidence": p}` (zero-chatter schema). | **Accuracy**, **Self-Report Brier**, **Tok/Case**, **Latency (ms)** |

- **Zero unfair penalty:** Thinking-only or closed-API models are never blocked or penalized on Accuracy.
- **Honest efficiency contrast:** A Jev-calibrated `4B` core achieving `95%+` accuracy with `0.04` Brier in **`1` token (`~40 ms`)** stands cleanly beside a `30B` thinking model taking `1,200` tokens (`~10,000 ms`) for the same routing call.

---

## 3. Procedural Task Families (`120` Cases = `80` Reflex Decisions + `40` Strict Structured Outputs)

All `120` cases are procedurally generated from `--seed`, **100% trivia-free**, and verified deterministically (`Oracle = 100.0`, `Dummy = 0.0`).

### Axis A: Single-Pass Executive Reflex Decisions (`80` cases = `20 × 4`)
| Subtask | Cases | Mechanics |
| :--- | :---: | :--- |
| **R1 · Multi-Thread / Workstream Routing** | 20 | Given `K = 6–10` active threads with evolving context/tags, route an incoming ambiguous message or follow-up to the exact matching thread ID (or `NEW_THREAD`). |
| **R2 · Epistemic Lookup Gating (`Know vs. Tool`)** | 20 | Given a compact provided state table + user query, classify in 1 step: `1: ANSWER_LOCAL`, `2: MUST_LOOKUP_TOOL`, `3: CLARIFY_CONFLICT`, `4: REFUSE_UNSAFE`. Zero trivia—purely tests whether the exact facts exist in the provided state vs. missing, conflicting, or adversarial. |
| **R3 · System-1 ↔ System-2 Complexity Gating** | 20 | Decide `1: FAST_DIRECT` vs. `2: DEEP_THINK` across pairs of look-alike tasks where one resolves in 1 local lookup/arithmetic step and the other contains hidden multi-hop constraints, rollbacks, or deadlock traps. |
| **R4 · Listwise Tool / Action Selection (`1..K`)** | 20 | Pick the single valid tool among `K = 8–12` closely overlapping tool schemas where distractors violate required types, preconditions, or permission scopes. |

### Axis B: Strict Zero-Chatter Structured Output Fidelity (`40` cases, Universal)
| Subtask | Cases | Mechanics |
| :--- | :---: | :--- |
| **S1 · Typed Nested Extraction with Calibrated `null`** | 20 | Extract a strict nested JSON object (`pydantic`-verified enums, numeric bounds, ISO dates, nested arrays) from messy operational notes where `1–3` optional fields are intentionally absent (must emit `null`—any fabricated value fails). |
| **S2 · Cross-Field Invariant & State-Diff Synthesis** | 20 | Given a `before` JSON state and a natural-language change request (with `1` disallowed/conflicting edit), emit an exact valid JSON patch / updated state obeying cross-field invariants (e.g., `subtotal + tax == total`, `end >= start`, immutable fields preserved) with **zero prose/markdown chatter**. |

*(Each submission logs `structured_decoding: "none" | "json_schema" | "guided_choice"` so raw prompt compliance vs. grammar-constrained decoding stays transparent.)*

---

## 4. Metrics & Module Layout

- **Headline Scores:** `Reflex Overall` (`50%` Axis A + `50%` Axis B), `Decision Acc%`, `Schema Fidelity%`, `Calibration (Brier ↓)`, `Zero-Chatter%`, `Mode` (`jev-1pass` / `gen`), `Tok/Case`, `Median Latency (ms)`.

```text
cognitive_bench/tracks/reflex/
  __init__.py
  r1_routing.py      # Multi-thread workstream routing
  r2_lookup_gate.py  # Epistemic Know-vs-Tool gating
  r3_complexity.py   # System-1 vs System-2 complexity gate
  r4_tool_select.py  # Listwise 1..K tool/action selection
  s1_extraction.py   # Nested typed JSON extraction with calibrated null
  s2_state_diff.py   # Cross-field invariant JSON state-diff synthesis
  runner.py          # Dual-path jev-1pass (logprobs) + generative runner
```
