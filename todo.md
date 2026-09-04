# CuteCurry Project TODO & Research Roadmap

## 1. 3-Way Scientific Ablation (Compute vs. Architecture Control)
**Objective:** Disentangle the "2x Compute / 2 LLM Calls" confound from the structural value of the category-theoretic contract ($Z_Q$) and deterministic runtime kernel.

- [ ] **Implement Baseline B (Generic Unstructured 2-Pass)** in `pipeline.py`:
  - **Stage 1 (Draft / CoT):** Prompt: `"Think step-by-step and write a detailed preliminary draft or chain of thought for the following question. Do not finalize yet."`
  - **Stage 2 (Refine):** Prompt: `"Review the preliminary draft in context and provide the final answer to the original question."`
  - *Control:* No Pydantic schema constraints, no algebraic combinators (`SEQ`, `FAN`, `REDUCE`, `GUARD`), and no deterministic kernel validation.
- [ ] **Update Unified Runner (`run_tri_pipeline`)**:
  - Compare across:
    1. **Baseline A:** Vanilla Single-Shot ($Q \to R$)
    2. **Baseline B:** Generic 2-Pass ($Q \to \text{Draft} \to \text{Refine} \to R$)
    3. **Experiment C:** Budden Proposal–Check–Execute ($Q \to \text{Compile}_A(Q) \to \text{Kernel} \to \text{Exec}_B(Z_Q, Q) \to R$)
- [ ] **Streamlit UI 3-Way Grid**:
  - Update `app.py` to show 3 side-by-side columns: Vanilla vs. Generic 2-Pass vs. Budden Engine.
  - Add compute/token parity metrics: Delta accuracy normalized by token count.

---

## 2. Benchmark Expansion & Integration
- [x] Incorporate verified public reasoning benchmarks (DeepMind BBEH [Zebra Puzzles, Web of Lies, Dyck Languages, Shuffled Objects, Arithmetic], AIME 2026, HMMT Feb 2026, GPQA Diamond, GSM-NoOp).
- [x] Tag all problems by Category-Theoretic mechanisms:
  - **Typing:** Tracking entity state, types, and mutating roles.
  - **Indexing:** Coordinate/positional reference resolution without drift (BBEH Zebra Puzzles, Shuffled Objects).
  - **Recursion:** Deep tree/graph unrolling and base-case termination (BBEH Dyck Languages).
  - **Composition:** Morphism pipelines ($f \circ g \circ h$) (BBEH Multi-Step Arithmetic, HMMT).
  - **Invariants / Guards:** Conservation laws, cycle detection, falsification (BBEH Web of Lies, GSM-NoOp).
- [x] Add difficulty-ranked sorting system (23 benchmarks from Frontier Impossible to Saturated).
- [x] Add batch evaluation mode with CSV/JSON export of benchmark results.
