"""
schema.py - Pydantic v2 Intermediate Representation Models (Z_Q)

Defines strict schema contracts for the Category-Theoretic proposal-check-execute
two-stage reasoning pipeline inspired by David Budden's architecture.
"""

from typing import List, Literal, Optional
from pydantic import BaseModel, Field


class Goal(BaseModel):
    """The overarching reasoning goal and decisive acceptance criterion."""
    answer_type: Literal["decision", "proof", "explanation", "calculation", "plan"] = Field(
        description="Target category of the answer: decision, proof, explanation, calculation, or plan."
    )
    success: str = Field(
        description="What the answer must establish (the acceptance criterion or loss function)."
    )


class GuardCheckResult(BaseModel):
    """Result of evaluating a single guard/invariant against a candidate answer."""
    guard: str = Field(description="The guard or invariant test that was evaluated.")
    passed: bool = Field(description="True if the candidate answer satisfies this guard, False otherwise.")
    reason: str = Field(description="Mathematical or logical rationale for the pass/fail verdict.")


class VerificationReport(BaseModel):
    """Aggregated verification report evaluating all contract guards against an answer."""
    all_passed: bool = Field(description="True if ALL guards passed, False if any guard was violated.")
    results: List[GuardCheckResult] = Field(description="Individual evaluations for each guard.")
    falsified_guards: List[str] = Field(default_factory=list, description="List of descriptions of failed guards.")


class Step(BaseModel):
    """
    An individual algebraic reasoning step in the proposed execution plan.
    Operations follow category-theoretic combinators:
    - SEQ: Dependent sequential step / morphism
    - FAN: Divergent parallel hypotheses or case branch
    - REDUCE: Synthesis or comparison across branches
    - GUARD: Invariant check or decisive falsification test
    """
    op: Literal["SEQ", "FAN", "REDUCE", "GUARD"] = Field(
        description="The algebraic operation type: SEQ, FAN, REDUCE, or GUARD."
    )
    action: str = Field(
        description="Action description. DO NOT calculate or state candidate answers."
    )
    branches: Optional[List[str]] = Field(
        default=None,
        description="If op is FAN: 2-3 distinct, mutually exclusive hypotheses or sub-cases to evaluate concurrently in isolated worker calls."
    )


class ReasoningContract(BaseModel):
    """
    Typed intermediate reasoning contract Z_Q produced by Compiler Model A (phi).
    Defines the structural typing, explicit constraints, material unknowns,
    and program operations required to solve query Q without leaking conclusions.
    """
    goal: Goal = Field(
        description="Target category and decisive success condition."
    )
    givens: List[str] = Field(
        description="Facts and constraints explicitly supplied by the user."
    )
    unknowns: List[str] = Field(
        description="Missing quantities or assumptions that materially matter."
    )
    program: List[Step] = Field(
        max_length=5,
        description="At most 5 necessary algebraic steps using SEQ, FAN, REDUCE, GUARD."
    )
    guards: List[str] = Field(
        description="Decisive correctness or falsification tests."
    )
    render: str = Field(
        description="Required form of the final answer."
    )

    @property
    def answer_type(self) -> str:
        """Backward compatibility for existing callers."""
        return self.goal.answer_type

    @property
    def render_format(self) -> str:
        """Backward compatibility for existing callers."""
        return self.render
