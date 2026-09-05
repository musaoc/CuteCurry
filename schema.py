"""
schema.py - Pydantic v2 Intermediate Representation Models (Z_Q)

Defines strict schema contracts for the Category-Theoretic proposal-check-execute
two-stage reasoning pipeline inspired by David Budden's architecture.
"""

from typing import Any, List, Literal, Optional, Union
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
    failed_component: Optional[str] = Field(
        default=None,
        description="The specific branch (e.g. 'Branch 1', 'Branch 2') or 'Synthesis/Reduce' where the invariant was violated, if identifiable."
    )


class Step(BaseModel):
    """
    An individual algebraic reasoning step in the proposed execution plan.
    Operations follow category-theoretic combinators:
    - SEQ: Dependent sequential morphism / canonical representation transformation (e.g. formalize constraints, map AST)
    - FAN: Divergent parallel hypotheses or mutually exclusive case analysis (evaluated concurrently in isolated workers)
    - REDUCE: Synthesis or adjudication across divergent branches against contract guards
    - GUARD: Invariant check or decisive falsification test
    """
    op: Literal["SEQ", "FAN", "REDUCE", "GUARD"] = Field(
        description="The algebraic operation type: SEQ (representation transformation), FAN (divergent hypotheses/cases), REDUCE (synthesis/adjudication), or GUARD (invariant check)."
    )
    action: str = Field(
        description="Algebraic morphism, hypothesis specification, or invariant condition. Do NOT write imperative procedural instructions (e.g. 'read question', 'calculate step 1'). Focus on structural transformations and mathematical constraints."
    )
    branches: Optional[List[str]] = Field(
        default=None,
        description="If op is FAN: 2-3 distinct, mutually exclusive hypotheses or sub-cases (e.g. 'Case 1: n is even', 'Case 2: n is odd'). MUST NOT be used for procedural task-splitting."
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
        description="Missing quantities, trap assumptions, or edge invariants."
    )
    program: List[Step] = Field(
        max_length=5,
        description="At most 5 necessary algebraic combinators: SEQ for representation transformations, FAN for divergent hypotheses/cases, REDUCE for synthesis, GUARD for invariants. Do NOT provide an imperative solving recipe."
    )
    guards: List[str] = Field(
        description="Decisive correctness, conservation laws, or falsification tests. Do not duplicate identical text from program steps."
    )
    render: str = Field(
        description="Required form of the final answer."
    )

    def to_algebraic_spec(self) -> str:
        """
        Renders Z_Q as a compact, human-readable algebraic specification.
        Eliminates JSON syntax overhead ('attention tax') for Model B in static execution
        while preserving all category-theoretic combinators (SEQ, FAN, REDUCE, GUARD).
        """
        sections = []
        
        if self.givens:
            givens_text = "\n".join([f"- {g}" for g in self.givens])
            sections.append(f"GIVENS & CONSTRAINTS:\n{givens_text}")
            
        if self.unknowns:
            unknowns_text = "\n".join([f"- {u}" for u in self.unknowns])
            sections.append(f"MATERIAL UNKNOWNS & TRAP ASSUMPTIONS:\n{unknowns_text}")
            
        if self.program:
            prog_lines = []
            for s in self.program:
                if s.op == "FAN" and s.branches:
                    branch_str = " | ".join([f"Case {i+1}: {b}" for i, b in enumerate(s.branches)])
                    prog_lines.append(f"- FAN: {s.action} [{branch_str}]")
                else:
                    prog_lines.append(f"- {s.op}: {s.action}")
            sections.append("ALGEBRAIC REASONING PROGRAM:\n" + "\n".join(prog_lines))
            
        if self.guards:
            guards_text = "\n".join([f"- {g}" for g in self.guards])
            sections.append(f"CORRECTNESS GUARDS & CONSERVATION LAWS:\n{guards_text}")
            
        if hasattr(self, "goal") and getattr(self.goal, "success", None):
            sections.append(f"SUCCESS CRITERION (LOSS FUNCTION):\n- {self.goal.success}")
            
        return "\n\n".join(sections)

    @property
    def answer_type(self) -> str:
        """Backward compatibility for existing callers."""
        return self.goal.answer_type

    @property
    def render_format(self) -> str:
        """Backward compatibility for existing callers."""
        return self.render


class StaticContract(BaseModel):
    """
    Tier 1 Minimal Reasoning Contract (Z_Q) for Static Two-Stage Execution.
    Directly implements David Budden's original constructor specification:
    - Required output: categorical/mathematical type and format
    - Essential transformations: canonical token mappings and structural representations
    - Constraints, traps, & checks: failure modes to avoid and decisive invariant guards.
    Zero procedural program steps.
    """
    output_type: str = Field(
        description="Target mathematical or categorical type (e.g., integer, boolean, probability in [0, 1])."
    )
    transformations: List[str] = Field(
        default_factory=list,
        description="Essential canonical transformations (e.g. word numbers to digits, coordinate frames, AST representations)."
    )
    traps_and_unknowns: List[str] = Field(
        default_factory=list,
        description="Material unknowns, non-commutativity traps, piecewise condition boundaries, and fallacies to avoid."
    )
    guards: List[str] = Field(
        description="Decisive correctness invariants, conservation laws, or domain rules that falsify invalid answers."
    )
    render: str = Field(
        description="Strict formatting directive for the terminal answer."
    )

    def to_algebraic_spec(self) -> str:
        """
        Renders Z_Q as a compact specification for Model B in static execution.
        """
        sections = []
        if self.output_type:
            sections.append(f"REQUIRED OUTPUT TYPE:\n- {self.output_type}")
        if self.transformations:
            t_lines = "\n".join([f"- {t}" for t in self.transformations])
            sections.append(f"ESSENTIAL TRANSFORMATIONS:\n{t_lines}")
        if self.traps_and_unknowns:
            u_lines = "\n".join([f"- {u}" for u in self.traps_and_unknowns])
            sections.append(f"CONSTRAINTS, TRAPS & UNKNOWNS TO AVOID:\n{u_lines}")
        if self.guards:
            g_lines = "\n".join([f"- {g}" for g in self.guards])
            sections.append(f"CORRECTNESS GUARDS & INVARIANTS:\n{g_lines}")
        if self.render:
            sections.append(f"RENDER FORMAT:\n- {self.render}")
        return "\n\n".join(sections)

    @property
    def answer_type(self) -> str:
        """Backward compatibility for existing callers."""
        return self.output_type

    @property
    def render_format(self) -> str:
        """Backward compatibility for existing callers."""
        return self.render

    @property
    def unknowns(self) -> List[str]:
        """Backward compatibility for existing callers."""
        return self.traps_and_unknowns

    @property
    def givens(self) -> List[str]:
        """Backward compatibility for existing callers."""
        return self.transformations

    @property
    def program(self) -> List[Any]:
        """Backward compatibility: static contract has no procedural program."""
        return []


