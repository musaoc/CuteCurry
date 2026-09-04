# Project Handover — Two-LLM Correctness Contract Engine

## 1. Who I am and my current situation

I am Muhammad Musa Khan, a Data Scientist / AI Engineer from Pakistan.

I recently graduated with a BS in Computer Science from UET Lahore in June 2026.

My background includes:
- Python
- Machine Learning / Deep Learning
- Computer Vision
- NLP / LLMs
- RAG
- Data Science
- Kaggle Master, Top 1% globally
- Professional experience as a Data Scientist / AI/ML Engineer
- Freelance Data Science experience

I am currently looking for AI/ML opportunities.

I contacted David Budden, who is a former Director at Google DeepMind, regarding an internship opportunity.

David had previously given me an LLM-related challenge, and this current research idea may potentially become a formal internship project if I can demonstrate meaningful results.

---

# 2. What David originally proposed

David's basic setup was:

R' = LLM1(Q, prompt1)

R = LLM2(Q, R', prompt2)

Where:

- Q = the original user question
- LLM1 = first model
- R' = intermediate output from the first model
- LLM2 = second model
- R = final answer

In plain English:

```text
User question
      ↓
   LLM 1
      ↓
intermediate representation
      ↓
   LLM 2
      ↓
final answer
```

David's hypothesis is NOT simply:

> "Two LLMs are better than one."

That would be a relatively ordinary multi-stage or multi-agent idea.

His more specific hypothesis is that **the interaction between two LLMs, when structured correctly, may cause useful mathematical/structural reasoning behavior to emerge without explicitly programming every reasoning operation.**

---

# 3. What "emerge" means here

"Emergence" means that we don't explicitly tell the system:

> "Do typing, then indexing, then recursion, then check invariants."

Instead, we provide an architecture and interaction pattern from which these useful behaviors may naturally arise.

The analogy is:

Instead of manually programming every reasoning rule, we create a system whose structure encourages those rules to appear.

The research question is therefore roughly:

> Can a particular interaction between two LLMs produce structured reasoning capabilities that aren't explicitly programmed into the system, and can this produce a general improvement over a normal single LLM?

---

# 4. What David means by "inductive bias"

An **inductive bias** is a built-in preference or structural constraint that makes some kinds of solutions more likely than others.

For example, if a model/system is designed in a way that naturally favors compositional solutions, it has an inductive bias toward compositional reasoning.

David's idea is that concepts from functional/category theory could provide these structural biases.

Instead of manually saying:

> "Always use this reasoning strategy."

the architecture itself would encourage certain forms of reasoning.

---

# 5. What functional programming/category theory have to do with it

This is one of the parts I currently understand less deeply.

David mentioned that:

> Functional/category theory gives a mathematical formalism whereby concepts like typing, indexing, recursion, etc. emerge rather than needing to be hardcoded.

The important point is NOT simply that the code is written in a functional programming language.

Rather, David is interested in mathematical structures such as:

- composition
- transformations
- typing
- indexing
- recursion
- relationships between operations

and whether these structures can be reflected in how two LLMs interact.

I previously thought this might just be similar to ordinary functional programming / ML pipelines, where data passes through functions:

```text
input → transform → transform → output
```

There is certainly overlap, but David's proposal is more theoretical than simply using functional-style Python.

Do not assume that "functional programming" here just means writing Python with `map()` and `filter()`.

---

# 6. My initial reaction

My first reaction to David's idea was:

> Isn't it intuitive that two LLMs could perform better than one?

For example:

```text
LLM 1 → think/plan
LLM 2 → execute/check
```

This resembles:
- planning
- agent systems
- multi-agent systems
- planner/executor architectures
- critique/revision pipelines

I pointed this out because I am trying to understand what is genuinely novel about David's proposal.

A generic two-stage system could improve simply because it gets another reasoning stage.

Therefore, the important scientific question is:

> Is the improvement coming merely from having two reasoning stages, or is David's specific mathematical/functional/category-theoretic structure responsible for the improvement?

This distinction is central to the experiment.

---

# 7. The later, more concrete architecture

The project handover describes a more specific architecture than the original simple equation.

The current proposed architecture is:

```text
                  USER QUERY Q
                       │
                       ▼
              ┌──────────────────┐
              │     MODEL A      │
              │ Reasoning        │
              │ Compiler         │
              └────────┬─────────┘
                       │
                       ▼
                  Z_Q CONTRACT
                       │
                       ▼
              ┌──────────────────┐
              │ Deterministic    │
              │ Kernel           │
              └────────┬─────────┘
                       │
                       ▼
              ┌──────────────────┐
              │     MODEL B      │
              │ Executor         │
              └────────┬─────────┘
                       │
                       ▼
                 FINAL ANSWER R
```

The equation given in the handover is:

R = Exec_B(Compile_A(Q), Q)

The names `A` and `B` are essentially the two LLMs.

---

# 8. Model A — the Reasoning Compiler

Model A should NOT solve the problem.

This is extremely important.

Model A receives:

```text
Q
```

and produces:

```text
Z_Q
```

where `Z_Q` is a **query-specific reasoning contract**.

A reasoning contract is essentially:

> A compact description of what must be true for the eventual answer to be considered correct.

Think of it as defining the **rules for correctness**, rather than producing the answer.

For example, given a difficult probability problem, Model A might identify:

```text
GIVENS:
- Sampling is without replacement.

TRAPS:
- Do not assume independence.

GUARDS:
- Verify probability is between 0 and 1.
- Verify conditional dependencies.
```

Model A should NOT say:

```text
The answer is 37/128.
```

It should instead tell Model B:

> "Here are the conditions and failure modes you need to respect while solving."

---

# 9. What "loss function, not optimum" means

This is one of the most important ideas in the project.

An **optimum** is the solution itself.

A **loss function / correctness criterion** describes how we judge whether a solution is good or bad.

David's concept is:

> Model A specifies the correctness criteria rather than finding the answer.

So:

### Traditional planner

```text
Q
 ↓
Plan
 ↓
Step 1
 ↓
Step 2
 ↓
Step 3
 ↓
Answer
```

The planner is trying to tell the executor what to do.

### David's proposed contract system

```text
Q
 ↓
What must be true?
 ↓
Correctness contract Z_Q
 ↓
Executor searches for answer
```

The contract does not prescribe the solution.

It constrains the solution space.

This distinction is very important to the research hypothesis.

---

# 10. Model B — the Executor

Model B receives:

```text
Q + Z_Q
```

It then performs the actual reasoning and produces:

```text
R
```

The executor should be the stronger model.

David specifically suggested using:

> a low-temperature constructor and the strongest available executor.

So the likely setup is:

```text
Model A:
relatively constrained / low temperature
        ↓
Model B:
strong frontier-level reasoning model
```

---

# 11. The deterministic kernel

There is a Python component between Model A and Model B.

It is NOT an LLM.

It should enforce structural rules.

Its job includes:

- validating the contract format
- checking that Model A produced a valid contract
- enforcing token limits
- managing retries
- preventing malformed intermediate states from reaching Model B
- enforcing the allowed reasoning operations

The kernel should NOT secretly solve the problem.

Otherwise the experiment becomes contaminated.

Its role is closer to an operating system / runtime / validator.

---

# 12. The four allowed reasoning combinators

The current design restricts Model A's reasoning program to four operations.

## SEQ

Sequential reasoning.

```text
A → B → C
```

Meaning:

> Perform one dependent step after another.

---

## FAN

Branching.

```text
       ┌→ hypothesis A
Q →────┤
       └→ hypothesis B
```

Meaning:

> Consider multiple possibilities or interpretations.

---

## REDUCE

Collapse multiple possibilities.

```text
A ─┐
B ─┼→ selected/synthesized result
C ─┘
```

Meaning:

> Compare/synthesize alternatives and reduce them to a useful result.

---

## GUARD

Check an invariant or possible failure.

```text
candidate
    ↓
check condition
    ↓
valid? → continue
invalid? → reject/correct
```

A **guard** is essentially a sanity check or falsification test.

Example:

> "If the calculated probability is greater than 1, something is wrong."

The most interesting combinator for this experiment may be `GUARD`, because it gives us a concrete way to test whether the contract architecture prevents characteristic reasoning errors.

---

# 13. What an invariant is

An invariant is a condition that must remain true.

Examples:

For probabilities:

```text
0 ≤ probability ≤ 1
```

For a valid triangle:

```text
sum of any two sides > third side
```

For a scheduling problem:

```text
Task B cannot start before Task A finishes.
```

For accounting:

```text
total = sum of components
```

The contract can tell Model B:

> "Make sure this property remains true."

---

# 14. What "falsification" means here

Instead of only asking:

> "Can I prove my answer is correct?"

the system can ask:

> "What would prove that my current answer is wrong?"

For example:

```text
Candidate answer
       ↓
Does it violate an invariant?
       ↓
YES → reject/reconsider
NO  → continue
```

This is important because many LLM errors are plausible-looking answers that violate some hidden constraint.

---

# 15. Current observed result

Initial testing was performed using lightweight/Flash-tier models.

The two-stage architecture initially performed **worse than the vanilla single-LLM baseline**.

This is important.

The experiment has NOT yet demonstrated that David's hypothesis works.

The current result is negative.

Possible causes identified in the handover:

### A. Capacity threshold

Model A has to perform abstract meta-reasoning:

> "What are the correctness conditions for this problem?"

That may be harder than simply solving the problem.

A lightweight model may not be capable enough.

### B. Prompt bloat

The initial contract representation was very verbose and involved heavy Pydantic/JSON structures.

This means Model B receives a lot of extra information.

Instead of helping it, the contract may distract it.

This is called an **attention tax** here.

In simple terms:

> We gave the model so much extra stuff that it had less useful attention available for the actual problem.

---

# 16. The current hypothesis after the negative result

The negative result does NOT necessarily mean the architecture is wrong.

Possible interpretation:

```text
weak constructor
       ↓
bad/noisy contract
       ↓
weak executor
       ↓
worse than vanilla
```

Therefore the next test should investigate whether the architecture works when:

- Model A is capable enough to construct useful contracts
- Model B is very strong
- contracts are concise
- unnecessary schema/prompt overhead is removed

However, this must be tested rather than assumed.

---

# 17. The proposed simplification

Instead of huge Pydantic structures, the contract should be compact.

A useful conceptual structure is:

```text
GIVENS
TRAPS
GUARDS
```

For example:

```text
GIVENS
- X and Y are conditionally dependent.

TRAPS
- Do not assume independence.

GUARDS
- Verify the dependency before multiplying probabilities.
- Verify final probability is within [0,1].
```

The actual final format can be decided experimentally.

The principle is:

> The contract should be a compact correctness specification, not a bureaucratic document.

---

# 18. The central experimental problem

We need to distinguish three possibilities:

### Possibility 1

Two LLMs are simply better than one because there is an additional reasoning stage.

### Possibility 2

The specific contract architecture is better than a generic two-stage system.

### Possibility 3

The architecture does not actually help.

The experiment needs to distinguish these.

---

# 19. Minimum experimental baselines

I would compare at least these systems.

## Baseline A — Vanilla LLM

```text
Q → LLM → R
```

No intermediate reasoning system.

---

## Baseline B — Better-prompt vanilla

```text
Q → LLM → R
```

but with a strong reasoning prompt.

This controls for the possibility that our architecture simply has a better prompt.

---

## Baseline C — Generic two-stage reasoning

```text
Q → LLM1 → intermediate reasoning → LLM2 → R
```

LLM1 can produce a normal plan/reasoning representation.

This tests whether merely adding a second stage helps.

---

## Experimental system — Contract architecture

```text
Q
 ↓
Model A
 ↓
Z_Q correctness contract
 ↓
deterministic kernel
 ↓
Model B
 ↓
R
```

The experimental architecture should use the SEQ/FAN/REDUCE/GUARD structure.

---

# 20. An especially important additional comparison

Compare:

### Generic planner

```text
Q
 ↓
Model A
 ↓
"Here is how to solve the problem..."
 ↓
Model B
```

against:

### Correctness contract

```text
Q
 ↓
Model A
 ↓
"Here is what must be true for the answer to be correct..."
 ↓
Model B
```

This directly tests David's:

> "Loss function, not optimum."

If the contract system substantially beats the planner system, that would be much more interesting than merely beating a vanilla LLM.

---

# 21. What we should NOT claim

Do not claim:

> "Two LLMs are better than one."

That's too broad.

Do not claim:

> "Category theory makes LLMs smarter."

We don't have evidence for that.

Do not claim:

> "The architecture produces emergent reasoning."

until the experiment demonstrates something that justifies that claim.

The safer research question is:

> Does the proposed contract-based interaction produce systematic improvements over appropriate baselines, particularly on the types of reasoning failures that the contract is theoretically intended to prevent?

---

# 22. Benchmark strategy

The hardest possible benchmark is not necessarily the best benchmark.

We need problems where:

1. the baseline model can sometimes solve the problem;
2. the model also makes meaningful reasoning mistakes;
3. those mistakes could plausibly be caught by a correctness contract;
4. answers can be evaluated reliably.

A benchmark where every model gets 0% isn't useful for this experiment.

---

# 23. Recommended benchmark families

## GPQA Diamond

Graduate-level science questions.

Useful because questions require difficult scientific reasoning rather than simple retrieval.

Good for testing:

- hidden assumptions
- multi-step reasoning
- competing interpretations
- scientific constraints

---

## AIME

Competition mathematics.

Extremely useful because answers are objectively verifiable.

For example:

```text
Question
 ↓
architecture
 ↓
numeric answer
 ↓
exact-match verification
```

This avoids relying entirely on an LLM judge.

---

## FrontierMath

Extreme mathematical difficulty.

This should be treated as a stress test rather than the only benchmark.

If the architecture helps on very difficult mathematics, that is interesting.

But if all systems fail, the result doesn't tell us much about the architecture.

---

## Humanity's Last Exam

Very difficult questions across many academic domains.

Useful for asking:

> Does the architecture generalize beyond mathematics?

---

## ARC-AGI-2

Interesting because it focuses heavily on:

- abstract reasoning
- compositional reasoning
- contextual rule application
- discovering rules from examples

This has conceptual overlap with the project's interest in structured reasoning.

However, ARC-AGI-2 needs a carefully designed interface because it is not just a normal text QA benchmark.

---

# 24. Custom adversarial benchmark

This may actually become the most important part of the experiment.

Create a dataset specifically designed around reasoning failures.

Possible categories:

### Hidden assumptions

The obvious assumption is wrong.

### Dependency

Two variables appear independent but aren't.

### Circular dependencies

A depends on B, B depends on C, C depends on A.

### Ambiguous interpretation

Two interpretations appear plausible.

### Contradictory constraints

The correct answer is that the constraints cannot simultaneously be satisfied.

### Boundary conditions

A rule works normally but fails at an edge case.

### Distractors

Large quantities of irrelevant information.

### Multi-constraint problems

Several rules must simultaneously be satisfied.

### Self-consistency

Two independent derivations should produce the same result.

The purpose is NOT to create questions where we know the contract will win.

The purpose is to test a **prediction** derived from the theory.

---

# 25. Example of what a successful result would look like

Suppose:

| Problem type | Vanilla | Generic 2-stage | Contract |
|---|---:|---:|---:|
| Simple reasoning | 85% | 87% | 88% |
| Hidden assumptions | 40% | 45% | 70% |
| Dependencies | 35% | 43% | 68% |
| Boundary conditions | 52% | 55% | 75% |
| Distractors | 60% | 65% | 67% |

This would be much more interesting than simply saying:

> "Contract architecture scored 10% higher."

Because it would show that the architecture improves specifically on the failure modes it was intended to address.

---

# 26. Metrics to collect

Don't measure only accuracy.

Collect:

### Performance

- accuracy
- exact match where possible
- pass@1 / pass@k where appropriate

### Cost

- input tokens
- output tokens
- total tokens
- API cost
- latency

### Contract statistics

- contract length
- number of SEQ operations
- number of FAN operations
- number of REDUCE operations
- number of GUARD operations
- invalid contract rate
- Model A retry rate

### Failure analysis

Most importantly:

> What did vanilla get wrong that the contract system got right?

And:

> Did a GUARD actually catch the mistake?

---

# 27. The Streamlit viewer

A useful final deliverable could be a Streamlit application showing individual cases.

Conceptually:

```text
Problem #37

QUESTION
[original problem]

────────────────────────────

VANILLA

Answer: 42

Result: WRONG

Failure:
Assumed X and Y were independent.

────────────────────────────

MODEL A — CONTRACT

GIVENS
...

TRAPS
- X and Y are dependent.

GUARDS
- Verify independence assumption.
- Check conditional dependency.

────────────────────────────

MODEL B

Initial reasoning
...

GUARD
⚠ Independence assumption violated

Corrected reasoning
...

FINAL ANSWER: 37

Result: CORRECT

────────────────────────────

TOKEN COST

Vanilla: 1,240
Contract: 2,010
```

This makes the research result easy to inspect rather than just presenting a table of numbers.

---

# 28. Important experimental principle: control for extra compute

This is extremely important.

A two-LLM system naturally uses more computation than a single LLM.

Therefore, if:

```text
Vanilla = 1 model call
Contract = 2 model calls
```

and Contract wins, someone can reasonably say:

> "Of course. You gave it more inference compute."

Therefore we need fair controls where possible.

For example:

```text
Vanilla
Generic two-stage
Contract two-stage
```

and ideally account for:

- token usage
- model calls
- latency
- model strength
- inference cost

The key comparison is not simply:

> "Did Contract beat Vanilla?"

but also:

> "Did Contract beat a generic system receiving a comparable amount of reasoning/computation?"

---

# 29. Another important principle: try to falsify the idea

Do not approach this as:

> "I need to prove David's architecture works."

Approach it as:

> "I need to find out whether it works."

Before running the final experiment, write predictions such as:

> The contract architecture should produce the largest gains on multi-constraint problems, hidden assumptions, dependency errors, and invariant violations.

Then test those predictions.

Possible outcomes:

### Strong positive

Contract substantially beats both baselines, especially on predicted failure categories.

### Narrow positive

It helps on particular task classes but not generally.

### Neutral

It performs similarly to generic two-stage reasoning.

### Negative

It consistently loses.

All of these are legitimate research results.

---

# 30. Suggested development roadmap

## Phase 0 — Understand and sanity-check

Implement:

```text
Q → A → ZQ → B → R
```

with a tiny contract.

Use cheap models.

Purpose:

> Make sure the pipeline works.

Do not draw major scientific conclusions yet.

---

## Phase 1 — Controlled experiment

Run:

```text
Vanilla
Generic two-stage
Contract architecture
```

on roughly 100–300 problems.

---

## Phase 2 — Failure analysis

Inspect where Contract wins and loses.

Categorize the errors.

---

## Phase 3 — Adversarial benchmark

Create a benchmark specifically targeting the theoretically predicted failure modes.

Ideally lock the benchmark and prompts before final evaluation to avoid accidentally optimizing against the test set.

---

## Phase 4 — Generalization

Test on external benchmarks such as:

- GPQA Diamond
- AIME
- HLE
- ARC-AGI-2

---

## Phase 5 — Extreme stress test

Use FrontierMath.

---

# 31. What I should do right now

I should NOT immediately build a giant production system.

The immediate tasks are:

### 1. Clarify the experiment with David

Ask him whether the intended comparison is essentially:

```text
Vanilla
vs
Generic two-stage
vs
Contract-based two-stage
```

and whether he agrees that the goal is to distinguish the benefit of the specific architecture from the generic benefit of an extra reasoning stage.

### 2. Confirm model allocation

Ask/confirm whether:

```text
Model A = low-temperature constructor
Model B = strongest available executor
```

### 3. Build a minimal prototype

Avoid huge schemas.

Start with:

```text
Q
 ↓
Model A
 ↓
small ZQ
 ↓
Model B
 ↓
R
```

### 4. Test ~30 problems

Use this as a debugging/sanity-check stage.

### 5. Only then build the larger evaluation harness.

---

# 32. The single most important research question

The project should ultimately answer:

> **Does generating a compact, query-specific correctness contract before execution produce a systematic advantage over both a vanilla LLM and a generic two-stage reasoning system, particularly on reasoning problems involving hidden assumptions, interacting constraints, invariants, and falsification?**

That is a much more meaningful question than:

> "Are two LLMs better than one?"

---

# 33. Vocabulary cheat sheet

### LLM
Large Language Model, such as GPT, Claude, Gemini, etc.

### Constructor
The first model that constructs the intermediate representation/contract.

### Executor
The second model that actually solves the original problem.

### Contract
A set of conditions that define what a correct solution must satisfy.

### Invariant
A property that must remain true.

### Guard
A check designed to detect an invalid assumption, state, or solution.

### Combinator
A predefined way of composing reasoning operations.

### SEQ
Sequential composition.

### FAN
Branch into alternatives.

### REDUCE
Collapse alternatives into a result.

### Emergence
A useful behavior appearing from the interaction/structure rather than being explicitly programmed.

### Inductive bias
A structural preference that makes certain solutions/reasoning patterns more likely.

### Planner
A system that tries to determine how to solve a problem.

### Executor
A system that carries out the solution.

### Declarative
Describe what must be true, rather than exactly how to achieve it.

### Procedural
Describe the steps to perform.

### Falsification
Trying to find evidence that a proposed answer/assumption is wrong.

### Attention tax
Extra context consuming the model's limited attention and potentially distracting it.

### Frontier model
A very capable current-generation model.

### Baseline
A comparison system used to determine whether the proposed approach actually improves performance.

### Benchmark
A standardized collection of problems used to measure model performance.

---

# 34. IMPORTANT: How the later handover differs from David's original proposal

There IS a meaningful difference.

David's original proposal, as initially communicated to me, was relatively abstract:

```text
R' = LLM1(Q, prompt1)
R  = LLM2(Q, R', prompt2)
```

The original emphasis was:

> Two LLMs connected in sequence, with prompts informed by functional/category theory, may cause mathematically structured reasoning behavior to emerge.

The later project handover is much more concrete and prescriptive.

It specifies:

```text
Model A
 ↓
Reasoning Contract ZQ
 ↓
Deterministic Python Kernel
 ↓
Model B
```

and specifically says:

- Model A should NOT solve the problem.
- Model A constructs a correctness contract.
- The contract represents a loss/correctness criterion rather than an optimum.
- There are exactly four reasoning combinators: SEQ, FAN, REDUCE, GUARD.
- A deterministic kernel validates and controls the intermediate representation.
- Model B is the executor.
- The executor should be stronger than the constructor.
- The contract should be compact.
- The initial lightweight-model experiment performed worse than vanilla.
- The proposed explanation is that lightweight models struggle with meta-specification and verbose contracts create attention overhead.
- The proposed next step is stronger executor models and leaner contracts.
- The proposed benchmark strategy focuses on deceptive/multi-constraint reasoning problems.

So the later handover is **not merely a restatement** of the original idea.

It appears to be a **more concrete implementation/design of the original theoretical idea**.

However, there is an important thing I should NOT assume:

The original material I was given does not establish whether David himself formally changed the project specification to this exact `SEQ/FAN/REDUCE/GUARD + deterministic kernel + Givens/Traps/Guards` architecture, or whether this later handover is an interpretation/refinement made during our discussion.

Therefore, before treating every detail of the later handover as David's definitive requirement, I should verify the exact intended specification with David.

The biggest thing to clarify is:

> **Is the "correctness contract + deterministic kernel + four combinators" architecture explicitly David's intended implementation, or is it our current interpretation of how to operationalize his original functional/category-theoretic idea?**

That distinction matters before I lock the architecture and benchmark around it.