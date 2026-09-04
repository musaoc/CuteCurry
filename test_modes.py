"""
test_modes.py - Verification script for both engine modes (Full Combinator vs Static Two-Stage)
"""

import os
import sys
from dotenv import load_dotenv

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
from schema import StaticContract, ReasoningContract, Step, Goal
from pipeline import run_dual_pipeline, deterministic_kernel_validate

load_dotenv()


def test_static_kernel_validation():
    print("=== Testing StaticContract Deterministic Kernel Validation ===")
    valid_static = StaticContract(
        output_type="currency in dollars",
        transformations=["Represent total cost as B + (B + 1.00) = 1.10"],
        traps_and_unknowns=["Do not assume the bat is $1.00 and ball is $0.10"],
        guards=["Ball cost must be strictly positive", "Total must sum to $1.10"],
        render="Return dollar amount directly"
    )
    is_valid, reason = deterministic_kernel_validate(valid_static)
    assert is_valid, f"Expected valid, got: {reason}"
    print("[PASS] Valid StaticContract passed kernel check.")

    # Test leak rejection
    leaky_static = StaticContract(
        output_type="currency",
        transformations=["The answer is 0.05"],
        traps_and_unknowns=[],
        guards=["Check sum"],
        render="Number"
    )
    is_valid, reason = deterministic_kernel_validate(leaky_static)
    assert not is_valid, "Expected leak to be rejected!"
    print(f"[PASS] Leaky StaticContract rejected: {reason}")

    # Test procedural recipe rejection
    procedural_static = StaticContract(
        output_type="currency",
        transformations=["Step 1: subtract 1 from 1.10", "Step 2: divide by 2"],
        traps_and_unknowns=[],
        guards=["Check sum"],
        render="Number"
    )
    is_valid, reason = deterministic_kernel_validate(procedural_static)
    assert not is_valid, "Expected procedural recipe to be rejected!"
    print(f"[PASS] Procedural StaticContract rejected: {reason}")


def test_both_modes():
    test_static_kernel_validation()

    api_key = os.environ.get("GEMINI_API_KEY", "")
    if not api_key:
        print("Skipping live test: GEMINI_API_KEY not set.")
        return
        
    query = "If a bat and a ball cost $1.10 in total, and the bat costs $1.00 more than the ball, how much does the ball cost?"
    model_name = "gemini-2.5-flash-lite"
    
    print("\n=== Testing Mode 1: Static Two-Stage (Single-Pass Contract) ===")
    res_static = run_dual_pipeline(
        query=query,
        model_name=model_name,
        api_key=api_key,
        engine_mode="static_two_stage",
        status_callback=lambda msg: print(f"  [Static] {msg}", flush=True),
    )
    print(f"Success: {res_static['two_stage']['success']}")
    print(f"Engine Mode: {res_static['two_stage']['engine_mode']}")
    print(f"Contract Type: {type(res_static['stage_a']['contract']).__name__}")
    print(f"Has Fan-Out: {res_static['two_stage']['has_fan_out']}")
    print(f"Re-entry Count: {res_static['two_stage']['reentry_count']}")
    print(f"Latency: {res_static['two_stage']['total_latency']}s")
    print(f"Answer: {res_static['two_stage']['answer'][:150]}...")
    assert res_static['two_stage']['engine_mode'] == "static_two_stage"
    assert res_static['two_stage']['has_fan_out'] is False
    assert isinstance(res_static['stage_a']['contract'], StaticContract)
    assert len(res_static['stage_a']['contract'].program) == 0
    
    print("\n=== Testing Mode 2: Full Combinator (Real Fan-Out & Re-entry) ===")
    res_comb = run_dual_pipeline(
        query=query,
        model_name=model_name,
        api_key=api_key,
        engine_mode="full_combinator",
        status_callback=lambda msg: print(f"  [Comb] {msg}", flush=True),
    )
    print(f"Success: {res_comb['two_stage']['success']}")
    print(f"Engine Mode: {res_comb['two_stage']['engine_mode']}")
    print(f"Contract Type: {type(res_comb['stage_a']['contract']).__name__}")
    print(f"Has Fan-Out: {res_comb['two_stage']['has_fan_out']}")
    print(f"Re-entry Count: {res_comb['two_stage']['reentry_count']}")
    print(f"Latency: {res_comb['two_stage']['total_latency']}s")
    print(f"Answer: {res_comb['two_stage']['answer'][:150]}...")
    assert res_comb['two_stage']['engine_mode'] == "full_combinator"
    assert isinstance(res_comb['stage_a']['contract'], ReasoningContract)
    assert len(res_comb['stage_a']['contract'].program) >= 1
    
    print("\n[ALL TESTS PASSED]: Both architecture modes are fully functional and isolated!")

if __name__ == "__main__":
    test_both_modes()

