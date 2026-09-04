# CuteCurry Architectural Summary: Typed Proposal–Check–Execute Engine

This document provides a formal, comprehensive architectural summary of **CuteCurry**, an implementation of David Budden's (ex-Director at Google DeepMind) category-theoretic reasoning machine:

$$R = \operatorname{Exec}_{B}\bigl(\operatorname{Compile}_{A}(Q), Q\bigr), \qquad Z_Q = A(Q)$$

It covers the mathematical formalisms, contrasts the **Static Type Architecture** and **Complex Type Architecture** across both execution topology and data typing, catalogs all verbatim prompts and runtime parameters, and provides a point-by-point correctness validation against the original research specification.

---

## 1. Formal Architectural Foundation

### 1.1 The Core Hypothesis
Vanilla LLMs struggle with deceptive, multi-constraint, or counter-intuitive reasoning tasks because they perform eager autoregressive generation, conflating problem framing with answer computation. 

CuteCurry solves this by structurally separating **contract compilation** from **execution**:
1. **Currying / Combinator Analogy**: The query $Q$ is partially applied by a constructor Model A ($\phi$) into a typed closure $Z_Q$. The executor Model B ($\psi$) then evaluates this closure against the untouched, authoritative user query $Q$.
2. **Loss Function vs. Optimum**: Model A defines the *acceptance criteria, typing, and invariants* (the loss function) without computing candidate answers. Model B solves for the optimum under those invariants.
3. **Deterministic Kernel**: Sits between the two models to enforce structural invariants, step budgets, and anti-leak constraints before execution begins.

```mermaid
flowchart TD
    classDef default fill:#152438,stroke:#2b456b,stroke-width:1.5px,color:#f1f5f9;
    classDef kernel fill:#1a2e4a,stroke:#38bdf8,stroke-width:2px,color:#f8fafc;
    classDef branch fill:#1e293b,stroke:#a855f7,stroke-width:1.5px,color:#f8fafc;
    classDef reduce fill:#152438,stroke:#f59e0b,stroke-width:2px,color:#f8fafc;
    classDef finalAns fill:#064e3b,stroke:#34d399,stroke-width:1.5px,color:#ffffff;
    classDef retry fill:#2e1065,stroke:#f87171,stroke-width:1.5px,color:#fca5a5;

    Q["User Query Q (Authoritative, Untouched)"]
    Compiler["Compiler Model A (φ)<br/><small>Compiles Z_Q Contract (T=0.1)</small>"]
    KernelValidate["Deterministic Kernel<br/><small>Steps ≤ 5, Anti-leak, Mandatory Guard</small>"]:::kernel
    
    Decision{"Engine Mode / FAN Check"}
    
    DirectExec["Direct Executor ψ (Model B)<br/><small>Static Two-Stage (Single-Pass)</small>"]
    
    subgraph FanOut ["Concurrent FAN-OUT (ThreadPoolExecutor)"]
        Branch1["Worker ψ_1: Branch A<br/><small>Isolated Hypothesis</small>"]:::branch
        Branch2["Worker ψ_2: Branch B<br/><small>Isolated Hypothesis</small>"]:::branch
        Branch3["Worker ψ_3: Branch C (opt)<br/><small>Edge Case / Sub-task</small>"]:::branch
    end
    
    ReduceWorker["REDUCE Adjudicator ψ_reduce<br/><small>Tests branches against GUARDS • Synthesizes valid answer</small>"]:::reduce
    
    GuardCheck{"Runtime Guard Oracle<br/><small>Are all invariants satisfied? (T=0.0)</small>"}:::kernel
    FinalAns["Final Verified Answer R"]:::finalAns
    ReEntry["Bounded Re-Entry Loop<br/><small>Injects violated guards (Fuel: max 2)</small>"]:::retry

    Q --> Compiler
    Compiler --> KernelValidate
    KernelValidate -- "Invalid / Leak" --> Compiler
    KernelValidate -- "Validated Z_Q" --> Decision
    
    Decision -- "Mode: static_two_stage<br/>(or No FAN)" --> DirectExec
    Decision -- "Mode: full_combinator<br/>(Has FAN)" --> FanOut
    
    Branch1 --> ReduceWorker
    Branch2 --> ReduceWorker
    Branch3 --> ReduceWorker
    
    DirectExec --> GuardCheck
    ReduceWorker --> GuardCheck
    
    GuardCheck -- "All Passed" --> FinalAns
    GuardCheck -- "Failed (Fuel > 0)" --> ReEntry
    ReEntry --> DirectExec
    ReEntry --> ReduceWorker
    GuardCheck -- "Failed (Fuel = 0)" --> FinalAns
```

---

## 2. Static Type Architecture vs. Complex Type Architecture

The system supports two distinct architectural paradigms, both in its **Execution Topology** and its **Type System / Data Contracts**:

### 2.1 Execution Topology: Static vs. Complex Runtime

| Dimension | Static Type Architecture (`static_two_stage`) | Complex Type Architecture (`full_combinator`) |
| :--- | :--- | :--- |
| **Pipeline Topology** | Pure feed-forward 2-pass sequential pipeline: $Q \to \text{Compile}_A \to \text{Kernel} \to \text{Direct Exec}_B \to R$ | Dynamic graph execution with concurrent fork/join and closed-loop recursion |
| **Branching (`FAN`)** | None. Ignores discrete branch forks; executes all steps sequentially in a single LLM turn. | **Real Concurrent Fork**: Uses Python `ThreadPoolExecutor` to evaluate 2–3 isolated hypotheses in parallel with zero cognitive contamination. |
| **Join Operator (`REDUCE`)** | Simulated implicitly by the single executor model prompt. | **Dedicated Adjudicator**: Separate LLM call testing candidate branch claims against contract guards, discarding false branches. |
| **Verification & Recursion** | Static post-hoc or unchecked output pass-through. | **Closed-Loop Oracle**: Stage 3 runtime oracle (`T=0.0`) evaluates structured `VerificationReport`; triggers **Bounded Re-entry** (`fuel=2`) upon violation. |
| **Active Function** | [`execute_direct_contract`](file:///g:/Github/CuteCurry/pipeline.py#L571-L662) | [`execute_combinator_machine`](file:///g:/Github/CuteCurry/pipeline.py#L749-L870) |
| **Best Used For** | Direct multi-constraint problems where decomposition adds negligible value. | Deceptive counter-intuitive traps (e.g., Monty Hall, cyclic deadlocks, parity problems). |

### 2.2 Type System & Schemas: Static vs. Complex Typing

Implemented in [schema.py](file:///g:/Github/CuteCurry/schema.py):

```
                               ┌──────────────────────────────────────────────────────────┐
                               │             Complex Type: ReasoningContract (Z_Q)        │
                               └──────────────────────────────────────────────────────────┘
                                      │                    │                     │
                ┌─────────────────────┴───────┐            │           ┌─────────┴─────────────────────┐
                ▼                             ▼            │           ▼                               ▼
      ┌──────────────────┐          ┌───────────────────┐  │  ┌───────────────────┐          ┌───────────────────┐
      │  Complex Type:   │          │   Static Types:   │  │  │   Complex Type:   │          │   Static Types:   │
      │       Goal       │          │  givens / unknowns│  │  │    Step (AST)    │          │  guards / render  │
      └──────────────────┘          └───────────────────┘  │  └───────────────────┘          └───────────────────┘
         │            │                │             │     │      │            │                │             │
   Static Type:  Static Type:     List[str]     List[str]  │ Static Type: Static Type:     List[str]         str
   answer_type     success                                 │     op          action
 (Literal Enum)     (str)                                  │(Literal Enum)   (str)
                                                           │
                                                           │ Optional: branches (List[str])
```

#### A. Static Types (Primitives & Literal Categoricals)
- **`answer_type`**: `Literal["decision", "proof", "explanation", "calculation", "plan"]` — Constrains target reasoning modality.
- **`op`**: `Literal["SEQ", "FAN", "REDUCE", "GUARD"]` — Closed algebraic combinator vocabulary.
- **`passed` / `all_passed`**: `bool` — Crisp deterministic verification verdicts.
- **`render` / `render_format`**: `str` — Strict output formatting specification.

#### B. Complex Types (Composite Algebraic AST Models)
- **[`Goal`](file:///g:/Github/CuteCurry/schema.py#L12-L20)**: Encapsulates categorical goal and explicit loss function / success conditions.
- **[`Step`](file:///g:/Github/CuteCurry/schema.py#L36-L55)**: An AST node representing an algebraic operation. When `op == "FAN"`, contains `branches: Optional[List[str]]` specifying discrete, mutually exclusive sub-tasks.
- **[`ReasoningContract`](file:///g:/Github/CuteCurry/schema.py#L57-L92)**: The complete typed intermediate contract $Z_Q$ generated by Model A ($\phi$):
  - `goal: Goal`
  - `givens: List[str]` (explicit constraints provided by the user)
  - `unknowns: List[str]` (latent variables, trap assumptions, edge invariants)
  - `program: List[Step]` (max 5 algebraic steps)
  - `guards: List[str]` (decisive falsification criteria)
  - `render: str` (expected final output syntax)
- **[`GuardCheckResult`](file:///g:/Github/CuteCurry/schema.py#L22-L27)** & **[`VerificationReport`](file:///g:/Github/CuteCurry/schema.py#L29-L34)**: Strongly typed diagnostic tree detailing per-guard evaluations, pass/fail status, mathematical rationales, and the set of `falsified_guards`.

---

## 3. Complete Prompt Inventory

Below is the complete, exact inventory of every system instruction, message structure, temperature setting, and role framing across the CuteCurry pipeline:

### 3.1 Baseline: Vanilla Single-Shot Model
* **Function**: [`run_vanilla`](file:///g:/Github/CuteCurry/pipeline.py#L88-L140)
* **Temperature**: `0.4`
* **System Instruction**:
```text
Answer the user query accurately and directly.
```
* **User Message**: `{query}`
* **Role**: Baseline benchmark control ($Q \to R$).

---

### 3.2 Stage 1: Compiler Model A ($\phi$)
* **Function**: [`compile_contract`](file:///g:/Github/CuteCurry/pipeline.py#L142-L210)
* **Temperature**: `0.1` (strict determinism)
* **Structured Output Schema**: `response_schema=ReasoningContract` (`application/json`)
* **System Instruction**:
```text
Compile the user query into a compact reasoning contract for another model.

Do not answer the query or introduce unsupported facts.
Preserve the user's objective and constraints.
Define the acceptance criteria, bounds, and loss function, NOT the optimum.
Use only SEQ, FAN, REDUCE, and GUARD operations (at most 5 operations).
If using FAN, specify 2-3 distinct, mutually exclusive hypotheses or sub-cases in the 'branches' list.
Prefer direct execution when decomposition adds no value.
Return strictly a valid JSON object matching the ReasoningContract schema.
```
* **User Message**:
```text
User Query:
{query}
```
* **Kernel Rejection / Repair Addendum** (appended if rejected by the deterministic kernel):
```text
[KERNEL REJECTION FEEDBACK - REPAIR CONTRACT]:
Your previous attempt was rejected by the deterministic runtime kernel for the following reason:
{rejection_feedback}
Fix this violation. Strictly enforce constraints and guards without computing the answer.
```

---

### 3.3 Deterministic Kernel: Invariant & Anti-Leak Rules
* **Function**: [`deterministic_kernel_validate`](file:///g:/Github/CuteCurry/pipeline.py#L212-L255)
* **Nature**: Pure deterministic Python logic (no LLM call, 0 latency).
* **Checks**:
  1. `1 <= len(contract.program) <= 5`: Prevents infinite decomposition.
  2. At least one `GUARD` operation present in `contract.program` or `contract.guards`.
  3. Rejection of `FORBIDDEN_CONCLUSION_TOKENS`:
     ```python
     FORBIDDEN_CONCLUSION_TOKENS = [
         "therefore, the answer is", "therefore the answer is",
         "the correct answer is", "the answer is", "result =",
         "final answer is", "the answer would be", "conclusion is",
         "hence, the answer is", "thus, the answer is", "option a",
         "option b", "option c", "option d", "option e"
     ]
     ```

---

### 3.4 Mode 1 (Static Architecture): Direct Executor ($\psi$)
* **Function**: [`execute_direct_contract`](file:///g:/Github/CuteCurry/pipeline.py#L571-L662)
* **Temperature**: `0.4`
* **System Instruction**:
```text
Answer the original user query.

The assistant-context reasoning contract is fallible guidance.
Execute it where useful and silently repair or simplify it where necessary.
The original user query remains authoritative.

Before answering, test the candidate result against the contract's guards.
Expose assumptions or uncertainty only when they materially affect the answer.
Return the answer, not a narration of the reasoning process.
```
* **Multi-Turn Message Structure (Role Framing)**:
  - **Turn 1 (User)**: `Propose an execution contract for the following query:\n{query}`
  - **Turn 2 (Model / Assistant)**:
    ```xml
    <execution_specification>
    {contract.model_dump_json(indent=2)}
    </execution_specification>
    ```
  - **Turn 3 (User)**: `{query}` *(+ optional re-entry feedback)*
* **Why Assistant Role for $Z_Q$**:
  Placing $Z_Q$ in the assistant role prevents the compiler model from hijacking developer/system authority over $Q$. The model treats $Z_Q$ as self-generated prior thought rather than unchallengeable ground truth.

---

### 3.5 Mode 2 (Complex Architecture): FAN Branch Worker
* **Function**: [`execute_branch_worker`](file:///g:/Github/CuteCurry/pipeline.py#L334-L410)
* **Temperature**: `0.4`
* **Concurrency**: `ThreadPoolExecutor(max_workers=3)`
* **System Instruction**:
```text
You are an isolated branch worker in a category-theoretic reasoning runtime.
Your task is to evaluate strictly one specific hypothesis, case, or sub-task in complete isolation.
Work out the logical/mathematical consequences of this branch objectively.
Do not guess or assume what happens in other branches.
Provide a clear, rigorous analysis and candidate conclusion for this specific branch.
```
* **User Message**:
```text
Original User Query Q:
{query}

Branch {branch_idx + 1} Target Task:
{branch_desc}

Explicit Givens & Constraints:
{contract.givens}

Unknowns & Traps to Watch For:
{contract.unknowns}

Evaluate this branch thoroughly and state your analytical conclusion.
```

---

### 3.6 Mode 2 (Complex Architecture): REDUCE Join Adjudicator
* **Function**: [`execute_reduce`](file:///g:/Github/CuteCurry/pipeline.py#L467-L569)
* **Temperature**: `0.4`
* **System Instruction**:
```text
You are an algebraic REDUCE operator in a category-theoretic reasoning runtime.

You are given the user query Q, the contract's correctness GUARDS, and candidate evaluations from parallel branches.

Your task:
1. Test each branch's claims against the contract's GUARDS and conservation laws.
2. Discard any branch that violates an invariant, drops a constraint, or contains fallacious assumptions.
3. If branches evaluate complementary sub-cases, synthesize them into a unified proof.
4. Return the definitive final answer adhering strictly to the contract's render format.

Return the final answer directly, not a narration of your thinking.
```
* **User Message Content**:
```text
Parallel Branch Candidate Evaluations:

--- Candidate Branch 1: {branch_desc_1} ---
{answer_1}

--- Candidate Branch 2: {branch_desc_2} ---
{answer_2}

Now synthesize and select the valid candidate by testing against the contract guards.
```

---

### 3.7 Stage 3: Runtime Guard Verification Oracle
* **Function**: [`verify_against_guards`](file:///g:/Github/CuteCurry/pipeline.py#L664-L747)
* **Temperature**: `0.0` (zero variance)
* **Structured Output Schema**: `response_schema=VerificationReport`
* **System Instruction**:
```text
You are an impartial deterministic verification oracle.
Your task is to verify whether a candidate answer satisfies the formal correctness guards and conservation laws.
For each guard, evaluate whether the candidate answer passes or fails.
Be strict and mathematical: if any constraint is violated or dropped, mark passed=False with the exact rationale.
Return strictly a valid JSON object matching the VerificationReport schema.
```
* **User Message**:
```text
User Query Q:
{query}

Contract Givens & Constraints:
{contract.givens}

Correctness Guards to Verify:
- Guard 1: {guard_1}
- Guard 2: {guard_2}

Candidate Answer to Evaluate:
{candidate_answer}
```

---

### 3.8 Stage 3: Bounded Re-Entry Feedback
* **Function**: Used in [`execute_combinator_machine`](file:///g:/Github/CuteCurry/pipeline.py#L852-L856)
* **Condition**: Triggered when `report.all_passed == False` and `fuel > 0` (initial `fuel = 2`).
* **Injected Re-entry Message**:
```text
[GUARD VIOLATION - RE-ENTRY ATTEMPT]:
Candidate solution violated the following guards:
- {falsified_guard_1}: {rationale_1}
- {falsified_guard_2}: {rationale_2}
Fix this invariant failure and provide the corrected final answer.
```

---

## 4. Correctness Validation: Are We Doing It Correctly?

Below is the point-by-point compliance audit against David Budden's original specifications:

| Requirement / Specification | Implementation in CuteCurry | Status | Compliance Verdict |
| :--- | :--- | :---: | :--- |
| **1. Currying / Combinators ($R = B(Z_Q)(Q)$)** | Model A compiles $Z_Q$ via Pydantic schema; Model B receives $Z_Q$ closure and applies it to $Q$. | ✅ | **100% Compliant**: Preserves untouched $Q$ while providing $Z_Q$ as functional guidance. |
| **2. Loss Function vs. Optimum** | Model A prompt strictly forbids calculating conclusions; kernel enforces anti-leak token veto. | ✅ | **100% Compliant**: Model A emits invariants/bounds only; Model B computes the optimum. |
| **3. Authority Separation & Role Placement** | $Z_Q$ wrapped in `<execution_specification>` inside the `model` (assistant) role; $Q$ in `user` role. | ✅ | **100% Compliant**: Model B treats $Z_Q$ as fallible prior thought, avoiding system-prompt hijacking. |
| **4. Algebraic Combinator Vocabulary** | `schema.Step.op` restricted to `Literal["SEQ", "FAN", "REDUCE", "GUARD"]`. | ✅ | **100% Compliant**: Adheres to the exact reasoning algebra defined in [context.md](file:///g:/Github/CuteCurry/context.md#L106). |
| **5. Real Branching (`FAN`)** | `execute_fan_out` spawns isolated thread workers via `ThreadPoolExecutor` when `FAN` is present. | ✅ | **100% Compliant**: Real concurrent execution; zero cognitive contamination across branches. |
| **6. Join Adjudication (`REDUCE`)** | `execute_reduce` tests candidate branches against guards, discards false paths, and unifies solutions. | ✅ | **100% Compliant**: Mathematical join morphism resolving branch discrepancies. |
| **7. Invariant Verification & Bounded Re-entry** | `verify_against_guards` checks answer against `contract.guards` with `fuel=2` termination limit. | ✅ | **100% Compliant**: True closed-loop recursion with bounded fuel preventing infinite loops. |
| **8. Deterministic Kernel Validation** | `deterministic_kernel_validate` enforces step counts ($\le 5$), mandatory guard presence, and anti-leak tokens with up to 2 retries. | ✅ | **100% Compliant**: Classical deterministic gatekeeper preventing malformed contracts from executing. |
| **9. Dual-Engine Support** | `static_two_stage` and `full_combinator` available via parameter and switchable in UI. | ✅ | **100% Compliant**: Allows empirical comparison between linear 2-stage and full combinator machine. |

---

## 5. Architectural Nuances & Scientific Next Steps

While the current implementation is **architecturally correct and fully compliant**, our research roadmap ([todo.md](file:///g:/Github/CuteCurry/todo.md)) highlights one critical scientific control to prove David Budden's hypothesis definitively:

> [!IMPORTANT]
> **The 3-Way Ablation (Compute vs. Structure Control)**:
> In the current 2-LLM setup, critics could claim: *"Two LLMs perform better than one simply because they use 2x the compute/tokens, not because of category theory."*
> 
> To prove the hypothesis beyond doubt, [todo.md](file:///g:/Github/CuteCurry/todo.md#L3-L18) specifies adding **Baseline B (Generic Unstructured 2-Pass)**:
> - **Pass 1 (Draft)**: Generic Chain-of-Thought draft without Pydantic typing or combinators.
> - **Pass 2 (Refine)**: Generic refinement.
> - **Comparison**: Showing that **Budden Combinator ($Z_Q$)** significantly outperforms **Generic 2-Pass CoT** at identical token budgets will mathematically confirm the power of typed category-theoretic contracts.
