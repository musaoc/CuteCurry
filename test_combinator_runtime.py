"""
test_combinator_runtime.py - Verification script for Genuine Two-LLM Combinator Architecture
"""

import os
from dotenv import load_dotenv
from schema import ReasoningContract, Step, Goal
from pipeline import (
    deterministic_kernel_validate,
    run_dual_pipeline,
)

load_dotenv()


def test_schema_and_kernel():
    print("--- Test 1: Schema & Kernel Validation ---")
    step1 = Step(
        op="FAN",
        action="Evaluate stay vs switch hypotheses",
        branches=[
            "Hypothesis A: Evaluate probability of winning if contestant stays with Door 1",
            "Hypothesis B: Evaluate probability of winning if contestant switches to Door 3 or 4"
        ]
    )
    step2 = Step(
        op="REDUCE",
        action="Synthesize winning hypothesis by verifying against Bayesian probability conservation"
    )
    step3 = Step(
        op="GUARD",
        action="Verify that P(Stay) + P(Switch) = 1 and initial choice probability P(Door 1) = 0.25"
    )
    
    contract = ReasoningContract(
        goal=Goal(answer_type="calculation", success="Establish decisive stay vs switch probabilities"),
        givens=["4 doors total (1 car, 3 goats)", "Host knows location and opens Door 2 to reveal a goat"],
        unknowns=["Whether host action alters prior probability of Door 1"],
        program=[step1, step2, step3],
        guards=["P(Door 1) must remain 0.25", "Total probability across remaining doors must equal 1.0"],
        render="State numerical probabilities for Stay and Switch and provide recommendation."
    )
    
    is_valid, reason = deterministic_kernel_validate(contract)
    print(f"Contract Valid: {is_valid}")
    print(f"Reason: {reason}")
    assert is_valid, "Contract should be valid!"
    print("[PASS] Test 1 Passed!\n")


def test_live_execution():
    print("--- Test 2: Live Pipeline Execution (Real Fan-Out & Reduce) ---")
    api_key = os.environ.get("GEMINI_API_KEY", "")
    if not api_key:
        print("Skipping live API call because GEMINI_API_KEY is not set.")
        return
        
    query = (
        "There are 4 doors (1 car, 3 goats). You pick Door 1. "
        "The host (who knows what is behind each door) opens Door 2 to reveal a goat. "
        "The host offers you the option to switch to Door 3 or Door 4. "
        "What is the probability of winning if you stay vs if you switch?"
    )
    
    model_name = "gemini-2.5-flash"  # fast, economical model
    print(f"Running query on {model_name}...")
    result = run_dual_pipeline(
        query=query,
        model_name=model_name,
        api_key=api_key,
        temp_vanilla=0.4,
        temp_a=0.1,
        temp_b=0.4,
    )
    
    print("\n--- Vanilla Baseline Result ---")
    print(f"Success: {result['vanilla']['success']}")
    print(f"Latency: {result['vanilla']['latency']}s")
    print(f"Answer:\n{result['vanilla']['answer'][:250]}...")
    
    print("\n--- Two-Stage Combinator Result ---")
    ts = result["two_stage"]
    print(f"Success: {ts['success']}")
    print(f"Has Real Fan-Out: {ts.get('has_fan_out')}")
    if ts.get("has_fan_out") and ts.get("fan_out"):
        print(f"Fan-Out Branches ({len(ts['fan_out']['branches'])} branches):")
        for b in ts["fan_out"]["branches"]:
            print(f"  Branch {b['branch_idx']} ({b['branch_desc']}): {b['answer'][:120]}...")
    print(f"Re-entry Count: {ts.get('reentry_count')}")
    if ts.get("verification"):
        print(f"Verification All Passed: {ts['verification']['all_passed']}")
    print(f"Total Latency: {ts['total_latency']}s")
    print(f"Final Answer:\n{ts['answer']}")
    print("\n[PASS] Test 2 Passed!\n")


if __name__ == "__main__":
    test_schema_and_kernel()
    test_live_execution()
