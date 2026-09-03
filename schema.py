"""
schema.py - Pydantic v2 Intermediate Representation Models (Z_Q)

Defines strict schema contracts for the Category-Theoretic proposal-check-execute
two-stage reasoning pipeline inspired by David Budden's architecture.
"""

from typing import List, Literal
from pydantic import BaseModel, Field


class Step(BaseModel):
    """
    An individual algebraic reasoning step in the proposed execution plan.
    Operations follow category-theoretic combinators:
    - SEQ: Dependent sequential reasoning step
    - FAN: Divergent hypothesis or parallel decomposition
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
    Defines the structural typing, explicit constraints, latent invariant guards,
    and program operations required to solve query Q without leaking conclusions.
    """
    answer_type: Literal["decision", "proof", "explanation", "calculation", "plan"] = Field(
        description="Target category of the answer."
    )
    givens: List[str] = Field(
        description="Explicit constraints, variables, and ground truths supplied by user."
    )
    unknowns: List[str] = Field(
        description="Latent variables, trap assumptions, or edge invariants."
    )
    program: List[Step] = Field(
        max_length=5,
        description="At most 5 algebraic steps using SEQ, FAN, REDUCE, GUARD."
    )
    guards: List[str] = Field(
        description="Decisive falsification tests or invariant sanity checks."
    )
    render_format: str = Field(
        description="Required format of final answer."
    )
