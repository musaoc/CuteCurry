# Implementation Plan: Genuine Two-LLM Combinator Runtime (Real Fan-Out/Merge & Bounded Re-entry)

This plan upgrades **CuteCurry** from a static, 2-pass prompt approximation to David Budden's **genuine two-LLM combinator machine**:

$$R = \operatorname{Exec}_{B}\bigl(\operatorname{Compile}_{A}(Q), Q\bigr), \qquad Z_Q = A(Q)$$

It turns the "analogies into enforcement" by implementing the three foundational runtime primitives:
1. **Enforced Typing** (Pydantic Schema Validation & Anti-Leak Filtering).
2. **Real Branching** (Concurrent `FAN` fork execution in Python + `REDUCE` join adjudication).
3. **Real Recursion** (Guard verification on candidate answers with Bounded Re-entry up to termination fuel limits).

---

## User Review Required

> [!IMPORTANT]
> **Concurrence & Rate Limits**: Real `FAN` execution will fire 2–3 worker calls in parallel (`ThreadPoolExecutor`). To avoid Google Gemini free-tier rate limits (15 RPM / 429 errors), all parallel branch invocations must go through our exponential backoff wrapper `_call_with_retry`.
> 
> **Model Selection**: Branch workers and the `REDUCE` adjudicator can use `gemini-2.5-flash` for high throughput, or `gemini-2.5-pro` for maximum logical rigor.

---

## Architecture Flow: Real Combinator Runtime

```mermaid
flowchart TD
    classDef default fill:#152438,stroke:#2b456b,stroke-width:1.5px,color:#f1f5f9;
    classDef kernel fill:#1a2e4a,stroke:#38bdf8,stroke-width:2px,color:#f8fafc;
    classDef branch fill:#1e293b,stroke:#a855f7,stroke-width:1.5px,color:#f8fafc;
    classDef reduce fill:#152438,stroke:#f59e0b,stroke-width:2px,color:#f8fafc;
    classDef finalAns fill:#064e3b,stroke:#34d399,stroke-width:1.5px,color:#ffffff;
    classDef retry fill:#2e1065,stroke:#f87171,stroke-width:1.5px,color:#fca5a5;

    Q["User Query Q (Authoritative, Immutable)"]
    Compiler["Compiler Model A (φ)<br/><small>Compiles Z_Q Contract (T=0.1)</small>"]
    KernelValidate["Kernel Validation<br/><small>Schema, steps ≤ 5, mandatory GUARD, anti-leak</small>"]:::kernel
    
    Decision{"Program Structure"}
    
    %% Linear Path
    DirectExec["Direct Executor ψ (Model B)<br/><small>Single Sequential Execution</small>"]
    
    %% Branching Path (Real FAN)
    subgraph FanOut ["Concurrent FAN-OUT Execution (Python ThreadPoolExecutor)"]
        Branch1["Worker ψ_1: Branch A<br/><small>Isolated hypothesis/case</small>"]:::branch
        Branch2["Worker ψ_2: Branch B<br/><small>Isolated hypothesis/case</small>"]:::branch
        Branch3["Worker ψ_3: Branch C (opt)<br/><small>Isolated hypothesis/case</small>"]:::branch
    end
    
    ReduceWorker["REDUCE Adjudicator ψ_reduce<br/><small>Tests branches against GUARDS • Discards falsified branches • Synthesizes valid answer</small>"]:::reduce
    
    GuardCheck{"Runtime GUARD Verification<br/><small>Are all falsification tests passed?</small>"}:::kernel
    FinalAns["Final Answer R"]:::finalAns
    ReEntry["Bounded Re-Entry Loop<br/><small>Pass candidate + violated guard back to Executor (Fuel: max 2)</small>"]:::retry

    Q --> Compiler
    Compiler --> KernelValidate
    KernelValidate -- "Invalid" --> Compiler
    KernelValidate -- "Valid Z_Q" --> Decision
    
    Decision -- "No FAN step" --> DirectExec
    Decision -- "Contains FAN step" --> FanOut
    
    Branch1 --> ReduceWorker
    Branch2 --> ReduceWorker
    Branch3 --> ReduceWorker
    
    DirectExec --> GuardCheck
    ReduceWorker --> GuardCheck
    
    GuardCheck -- "Passed" --> FinalAns
    GuardCheck -- "Failed (Fuel > 0)" --> ReEntry
    ReEntry --> DirectExec
    GuardCheck -- "Failed (Fuel = 0)" --> FinalAns
```

---

## Proposed Code Changes

### Component 1: Schema Updates ([schema.py](file:///g:/Github/CuteCurry/schema.py))

#### [MODIFY] [schema.py](file:///g:/Github/CuteCurry/schema.py)
* Update `Step` to support explicit branch declarations when `op == "FAN"`:
  ```python
  class Step(BaseModel):
      op: Literal["SEQ", "FAN", "REDUCE", "GUARD"] = Field(
          description="The algebraic operation type: SEQ, FAN, REDUCE, or GUARD."
      )
      action: str = Field(
          description="Action description. DO NOT calculate or state candidate answers."
      )
      branches: Optional[List[str]] = Field(
          default=None,
          description="If op is FAN: 2-3 distinct, mutually exclusive hypotheses or sub-cases to evaluate concurrently."
      )
  ```
* Add a `VerificationResult` schema for deterministic/LLM guard checking:
  ```python
  class GuardCheckResult(BaseModel):
      guard: str
      passed: bool
      reason: str
  ```

---

### Component 2: Core Combinator Runtime ([pipeline.py](file:///g:/Github/CuteCurry/pipeline.py))

#### [MODIFY] [pipeline.py](file:///g:/Github/CuteCurry/pipeline.py)

1. **Implement `execute_branch_worker(query, branch_action, contract, model_name, api_key)`**:
   * Evaluates a single branch in complete isolation.
   * Prompts the worker to evaluate *only* this specific sub-case or hypothesis, preventing cross-branch cognitive contamination.

2. **Implement `execute_fan_out(query, fan_step, contract, model_name, api_key)`**:
   * Uses `concurrent.futures.ThreadPoolExecutor(max_workers=3)` to execute the branches concurrently.
   * Collects results safely with error handling and token tracking.

3. **Implement `execute_reduce(query, branch_results, contract, model_name, api_key)`**:
   * Prompts a dedicated `REDUCE` adjudicator LLM.
   * **System Instruction**:
     ```text
     You are an algebraic REDUCE operator in a category-theoretic reasoning runtime.
     You are given the user query Q, the contract's correctness GUARDS, and independent candidate evaluations from parallel branches.
     Your task:
     1. Test each branch's claims against the contract's GUARDS and conservation laws.
     2. Discard any branch that violates an invariant or contains false assumptions.
     3. If branches evaluate complementary sub-cases, synthesize them into a unified proof.
     4. Return the definitive, un-hallucinated final answer adhering strictly to the contract's render format.
     Do not narrate your thinking; return only the best final answer.
     ```
   * Message layout:
     ```
     user: {query}
     assistant: <execution_specification>{contract_json}</execution_specification>
     user: <branch_evaluations>
     Branch 1: {result_1}
     Branch 2: {result_2}
     </branch_evaluations>
     Synthesize the final answer by testing against the guards.
     ```

4. **Implement `verify_against_guards(query, candidate_answer, contract, model_name, api_key)`**:
   * Verifies if `candidate_answer` satisfies every guard in `contract.guards`.
   * Returns `(all_passed: bool, failed_guards: List[str])`.

5. **Implement Bounded Re-entry in `execute_combinator_machine`**:
   * Initial `fuel = 2`.
   * If `verify_against_guards` discovers a failed invariant and `fuel > 0`:
     * Re-prompt the executor with:
       ```
       [GUARD VIOLATION - RE-ENTRY]:
       Your candidate answer failed the following contract invariant:
       {failed_guard_explanation}
       Repair the deduction while preserving the user query's constraints.
       ```
     * Decrement `fuel = fuel - 1` and re-evaluate.

6. **Integrate into `run_dual_pipeline` / `run_combinator_pipeline`**:
   * Ensure backwards compatibility with `run_vanilla`.
   * Return rich telemetry: `branch_outputs`, `reduce_adjudication`, `guard_evaluations`, `reentry_count`, total latency, and tokens.

---

### Component 3: Streamlit Interactive UI ([app.py](file:///g:/Github/CuteCurry/app.py))

#### [MODIFY] [app.py](file:///g:/Github/CuteCurry/app.py)
* Add a visual inspector for:
  1. **Parallel Branches**: Display Branch 1 and Branch 2 in side-by-side expandable cards.
  2. **REDUCE Adjudication**: Show how the `REDUCE` step resolved discrepancies between branches.
  3. **Guard Verification & Re-Entry**: Display green badges for passed guards, and show any re-entry iterations if a guard was triggered.

---

## Verification Plan

### Automated Verification
* Create `test_combinator_runtime.py` in the workspace root.
* Test against:
  1. **Direct Sequential Problem**: Verifies `SEQ` steps execute cleanly without triggering unneeded `FAN`.
  2. **4-Door Monty Hall Variant** ([benchmark_data.py:L14](file:///g:/Github/CuteCurry/benchmark_data.py#L14)):
     * Branch A: Stay math ($P = 1/4$).
     * Branch B: Switch math ($P = 3/8$ per door).
     * Verify that `REDUCE` rejects the 50/50 intuition trap and selects the Bayesian invariant.
  3. **Re-Entry Injection Test**: Intentionally introduce an invalid candidate to confirm that the runtime re-enters and terminates when fuel reaches 0.

### Manual UI Verification
* Run the Streamlit app:
  ```powershell
  python -m streamlit run app.py
  ```
* Open Tab 1 ("Interactive Side-by-Side Playground") and execute a test query with divergent hypotheses.
* Confirm that branch cards, `REDUCE` adjudication, and guard badges render without errors.
