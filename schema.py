"""
schema.py - Pydantic v2 Intermediate Representation Models (Z_Q)

Defines strict schema contracts for the Category-Theoretic proposal-check-execute
two-stage reasoning pipeline inspired by David Budden's architecture.
"""

from typing import List, Literal
from pydantic import BaseModel, Field


class Goal(BaseModel):
    """The overarching reasoning goal and decisive acceptance criterion."""
    answer_type: Literal["decision", "proof", "explanation", "calculation", "plan"] = Field(
        description="Target category of the answer: decision, proof, explanation, calculation, or plan."
    )
    success: str = Field(
        description="What the answer must establish (the acceptance criterion or loss function)."
    )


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
