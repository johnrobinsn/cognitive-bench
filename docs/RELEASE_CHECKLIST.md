# CognitiveBench Release & Due-Diligence Checklist (`v0.1-rfc` → `v1.0`)

Run every section below before cutting a new tagged benchmark release (`v0.2`, `v1.0`) or promoting major leaderboard updates.

---

## 1. Verifier, Parser & Spec Correctness
- [x] **CI Invariants Green:** `pytest` passes 100%, including **`100.0%` Oracle** and **`<2%` Dummy** invariants across all 6 pillars and all 22 subtasks (`10/10` passing).
- [x] **Frontier Failure-Trace Audit:** Manually inspected failed cases from `Qwen3.8-27B-FP8 (thinking)`, `Inkling-2-Mini`, `Gemma-4-E4B (thinking)`, and `gpt-oss-20b`; caught and fixed `<think>` false-positive `repetition_loop`, `p5_memevict` annotation normalization & `max_turns`, `p5_state` misleading `mod 50` note, `client.py` HTTP 400 `max_tokens` clamp, and 6 previously saturated subtasks.
- [x] **Adversarial & Alternate-Format Unit Tests:** Added unit tests covering reasoning vs. content integrity, markdown-table safety, parenthetical annotation acceptance + adversarial rejection, and deterministic scorecard validation.

---

## 2. Cross-Family Baseline Fairness
- [x] **Official Serving Config per Model Family:** Confirmed all 6 reference model families (`Qwen3.8`, `Qwen3.5`, `Gemma-4`, `Inkling-2-Mini`, `gpt-oss-20b`, `SmolLM3-3B`) ran with official chat templates, tool-call parsers, reasoning parsers, and `8192` default thinking budget.
- [x] **Full Serving Provenance Logged:** All 10 JSON scorecards record exact `model`, `reasoning_mode`, `seed`, `eval_config.max_tokens`, and `serving_provenance` (engine, quantization, parsers).
- [x] **Both Modes Where Applicable:** Published both `direct` and `thinking` scorecards for `Qwen3.8-27B-FP8`, `Gemma-4-E4B-it`, `Qwen3.5-4B`, and `SmolLM3-3B`.

---

## 3. Statistical Rigor & Subtask Discrimination
- [x] **Run-to-Run & Cross-Seed Variance:** Measured `3×` same-seed (`sd = 0.50` BF16 / `1.47` FP8) and `3×` cross-seed (`202601`–`202603`, `sd = 2.46–2.47`) on `Gemma-4-E4B` and `Qwen3.8-27B-FP8`; documented in `docs/LIMITATIONS_AND_RFC.md`.
- [x] **Subtask Floor / Ceiling Audit:** Audited all 22 subtasks across all 10 `v0.2.0-rfc` baselines: **0 dead (`0%`) subtasks**, **0 saturated (`100%`) subtasks** (22/22 show real spread!).
- [x] **Token & Integrity Failure Diagnostics:** Confirmed `0` runtime errors on 9/10 baselines (documented 4 upstream vLLM Harmony `500`s on `gpt-oss-20b`), and eliminated `<think>` false-positive integrity flags (`Gemma-4-E4B` `41 → 5`, `Qwen3.8-27B` `9 → 3`).

---

## 4. Author Independence & Anti-Contamination Firewall
- [x] **Canary String Intact:** Confirmed `COGBENCH-CANARY-7f4e9a2b-1c8d-4e5a-9b3f-8a1c6d2e4f09` embedded in all 6 pillar source files and public documentation.
- [ ] **Zero-Overlap Verification:** *(Applies when publishing any author-trained model such as `CogCore-4B`; no author-trained models are committed in `v0.2.0-rfc`.)*
- [ ] **Unseen-Seed Generalization Test:** *(Applies before reporting any author-trained model publicly.)*
- [x] **Conflict-of-Interest Transparency:** Public leaderboard contains strictly public open-weights reference models (`Qwen`, `Google`, `Thinking Machines`, `OpenAI`, `HuggingFace`); zero unreleased/author checkpoints included.

---

## 5. Versioning, Reproducibility & Community Governance
- [x] **Strict Semantic Versioning:** Cutting clean `v0.2.0-rfc` tag only after all verifier upgrades and re-evaluated baselines match the tagged commit (preserving `v0.1.1-rfc` archived in `results/v0.1.1-rfc/`).
- [x] **Frozen Release Artifacts:** All 10 validated `v0.2.0-rfc` scorecards archived under `results/v0.2.0-rfc/` with `docs/data/leaderboard.json` synced.
- [x] **Community PR Validation:** CI runs `pytest -v`, `cognitive-bench-validate results/`, and `cognitive-bench-board results/`.
- [x] **Privacy & Repo Cleanliness:** Confirmed zero local paths (`/mntc/`, `/home/...`), API keys, or private run files in the repo.
