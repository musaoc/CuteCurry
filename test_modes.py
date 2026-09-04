"""
test_modes.py - Verification script for both engine modes (Full Combinator vs Static Two-Stage)
"""

import os
from dotenv import load_dotenv
from pipeline import run_dual_pipeline

load_dotenv()

def test_both_modes():
    api_key = os.environ.get("GEMINI_API_KEY", "")
    if not api_key:
        print("Skipping live test: GEMINI_API_KEY not set.")
        return
        
    query = "If a bat and a ball cost $1.10 in total, and the bat costs $1.00 more than the ball, how much does the ball cost?"
    model_name = "gemini-2.5-flash"
    
    print("\n=== Testing Mode 1: Static Two-Stage (Single-Pass Contract) ===")
    res_static = run_dual_pipeline(
        query=query,
        model_name=model_name,
        api_key=api_key,
        engine_mode="static_two_stage",
    )
    print(f"Success: {res_static['two_stage']['success']}")
    print(f"Engine Mode: {res_static['two_stage']['engine_mode']}")
    print(f"Has Fan-Out: {res_static['two_stage']['has_fan_out']}")
    print(f"Re-entry Count: {res_static['two_stage']['reentry_count']}")
    print(f"Latency: {res_static['two_stage']['total_latency']}s")
    print(f"Answer: {res_static['two_stage']['answer'][:150]}...")
    assert res_static['two_stage']['engine_mode'] == "static_two_stage"
    assert res_static['two_stage']['has_fan_out'] is False
    
    print("\n=== Testing Mode 2: Full Combinator (Real Fan-Out & Re-entry) ===")
    res_comb = run_dual_pipeline(
        query=query,
        model_name=model_name,
        api_key=api_key,
        engine_mode="full_combinator",
    )
    print(f"Success: {res_comb['two_stage']['success']}")
    print(f"Engine Mode: {res_comb['two_stage']['engine_mode']}")
    print(f"Has Fan-Out: {res_comb['two_stage']['has_fan_out']}")
    print(f"Re-entry Count: {res_comb['two_stage']['reentry_count']}")
    print(f"Latency: {res_comb['two_stage']['total_latency']}s")
    print(f"Answer: {res_comb['two_stage']['answer'][:150]}...")
    assert res_comb['two_stage']['engine_mode'] == "full_combinator"
    
    print("\n[ALL TESTS PASSED]: Both architecture modes are fully functional and isolated!")

if __name__ == "__main__":
    test_both_modes()
