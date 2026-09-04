"""
pipeline.py - Core Execution Engine for Two-Stage Reasoning Architecture

Implements David Budden's Proposal-Check-Execute framework:
1. run_vanilla: Baseline single-shot model execution
2. compile_contract: Model A compiles query Q into typed ReasoningContract Z_Q
3. deterministic_kernel_validate: Classical kernel verifying Z_Q invariants and guard constraints
4. execute_contract: Model B executes Q guided by Z_Q as fallible assistant context
5. run_dual_pipeline: Unified runner comparing Baseline vs Two-Stage Engine
"""

import time
import re
import json
from typing import Tuple, Dict, Any, List, Optional
from google import genai
from google.genai import types

from schema import ReasoningContract, Step


# Forbidden conclusion tokens that indicate Model A leaked an answer prematurely
FORBIDDEN_CONCLUSION_TOKENS = [
    "therefore, the answer is",
    "therefore the answer is",
    "the correct answer is",
    "the answer is",
    "result =",
    "final answer is",
    "the answer would be",
    "conclusion is",
    "hence, the answer is",
    "thus, the answer is",
]


def _get_client(api_key: str) -> genai.Client:
    """Initialize and return a Google GenAI client."""
    if not api_key:
        raise ValueError("API key must be provided to initialize Gemini client.")
    return genai.Client(api_key=api_key)


def _safe_extract_tokens(response: Any) -> Dict[str, int]:
    """Safely extract token usage metadata from Gemini response."""
    usage = getattr(response, "usage_metadata", None)
    if usage:
        prompt_tokens = getattr(usage, "prompt_token_count", 0) or 0
        candidates_tokens = getattr(usage, "candidates_token_count", 0) or 0
        total_tokens = getattr(usage, "total_token_count", 0) or (prompt_tokens + candidates_tokens)
        return {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": candidates_tokens,
            "total_tokens": total_tokens,
        }
    return {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}


def _call_with_retry(fn, max_retries: int = 4, initial_delay: float = 5.0):
    """
    Executes a callable with exponential backoff on HTTP 429 / RESOURCE_EXHAUSTED.
    Parses Google's exact requested 'retry in Xs' server backoff when present.
    Safeguards operations against Gemini Free Tier rate limits (15 RPM).
    """
    delay = initial_delay
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except Exception as e:
            err_str = str(e).lower()
            if any(k in err_str for k in ["429", "resource_exhausted", "quota", "rate limit", "too many requests"]) and attempt < max_retries:
                # Check if server specified an explicit retry delay
                server_delay_match = re.search(r"retry in (\d+(?:\.\d+)?)s", str(e), re.IGNORECASE)
                if not server_delay_match:
                    server_delay_match = re.search(r"['\"]retryDelay['\"]\s*:\s*['\"](\d+)s['\"]", str(e), re.IGNORECASE)
                    
                if server_delay_match:
                    sleep_time = float(server_delay_match.group(1)) + 1.5
                else:
                    sleep_time = delay
                    delay *= 2.0
                time.sleep(sleep_time)
            else:
                raise e


def run_vanilla(
    query: str,
    model_name: str,
    api_key: str,
    temperature: float = 0.4
) -> Dict[str, Any]:
    """
    Executes a single vanilla Gemini model call as a zero-shot baseline.
    
    Args:
        query: The user query string.
        model_name: Gemini model identifier.
        api_key: Gemini API key.
        temperature: Decoding temperature (default 0.4 matching Model B).
        
    Returns:
        Dict with answer, latency, and token counts.
    """
    client = _get_client(api_key)
    system_instruction = "Answer the user query accurately and directly."
    
    config = types.GenerateContentConfig(
        temperature=temperature,
        system_instruction=system_instruction,
    )
    
    start_time = time.perf_counter()
    try:
        response = _call_with_retry(lambda: client.models.generate_content(
            model=model_name,
            contents=query,
            config=config,
        ))
        latency = round(time.perf_counter() - start_time, 3)
        tokens = _safe_extract_tokens(response)
        ans_text = response.text if (hasattr(response, "text") and response.text) else ""
        if not ans_text and hasattr(response, "candidates") and response.candidates:
            parts = []
            for c in response.candidates:
                if hasattr(c, "content") and c.content and hasattr(c.content, "parts"):
                    for p in c.content.parts:
                        if hasattr(p, "text") and p.text:
                            parts.append(p.text)
            ans_text = "".join(parts)
            
        return {
            "success": True,
            "answer": ans_text if ans_text else "[Empty response from model]",
            "latency": latency,
            "tokens": tokens,
            "error": None,
        }
    except Exception as e:
        latency = round(time.perf_counter() - start_time, 3)
        return {
            "success": False,
            "answer": f"[API Error: {str(e)}]",
            "latency": latency,
            "tokens": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            "error": str(e),
        }


def compile_contract(
    query: str,
    model_name: str,
    api_key: str,
    temperature: float = 0.1,
    rejection_feedback: Optional[str] = None,
) -> Tuple[ReasoningContract, Dict[str, Any]]:
    """
    Model A (phi): Compiles the user query into a compact typed ReasoningContract (Z_Q).
    Enforces that Model A defines the loss function/guards without proposing candidate answers.
    """
    client = _get_client(api_key)
    
    compiler_system_prompt = (
        "Compile the user query into a compact reasoning contract for another model.\n\n"
        "Do not answer the query or introduce unsupported facts.\n"
        "Preserve the user's objective and constraints.\n"
        "Define the acceptance criteria, bounds, and loss function, NOT the optimum.\n"
        "Use only SEQ, FAN, REDUCE, and GUARD operations (at most 5 operations).\n"
        "Prefer direct execution when decomposition adds no value.\n"
        "Return strictly a valid JSON object matching the ReasoningContract schema."
    )
    
    prompt_content = f"User Query:\n{query}"
    if rejection_feedback:
        prompt_content += (
            f"\n\n[KERNEL REJECTION FEEDBACK - REPAIR CONTRACT]:\n"
            f"Your previous attempt was rejected by the deterministic runtime kernel for the following reason:\n"
            f"{rejection_feedback}\n"
            f"Fix this violation. Strictly enforce constraints and guards without computing the answer."
        )
        
    config = types.GenerateContentConfig(
        temperature=temperature,
        system_instruction=compiler_system_prompt,
        response_mime_type="application/json",
        response_schema=ReasoningContract,
    )
    
    start_time = time.perf_counter()
    response = _call_with_retry(lambda: client.models.generate_content(
        model=model_name,
        contents=prompt_content,
        config=config,
    ))
    latency = round(time.perf_counter() - start_time, 3)
    tokens = _safe_extract_tokens(response)
    
    # Extract parsed contract
    if hasattr(response, "parsed") and isinstance(response.parsed, ReasoningContract):
        contract = response.parsed
    elif response.text:
        # Fallback parsing in case response.parsed wasn't populated
        cleaned_text = response.text.strip()
        if cleaned_text.startswith("```"):
            cleaned_text = re.sub(r"^```(?:json)?\n", "", cleaned_text)
            cleaned_text = re.sub(r"\n```$", "", cleaned_text)
        contract = ReasoningContract.model_validate_json(cleaned_text)
    else:
        raise ValueError("Model A returned empty response for contract compilation.")
        
    meta = {
        "latency": latency,
        "tokens": tokens,
        "raw_response": response.text if (hasattr(response, "text") and response.text) else contract.model_dump_json(indent=2),
    }
    return contract, meta


def deterministic_kernel_validate(contract: ReasoningContract) -> Tuple[bool, str]:
    """
    Deterministic Kernel: Invariant verification and guard check.
    
    Checks:
    1. Program step count <= 5.
    2. At least one GUARD operation present in contract.program or contract.guards.
    3. Reject if forbidden conclusion tokens appear in action descriptions or guards.
    
    Returns:
        (is_valid, reason)
    """
    # Check 1: Program step count <= 5
    if len(contract.program) > 5:
        return False, f"Contract contains {len(contract.program)} steps; maximum permitted is 5."
        
    if len(contract.program) == 0:
        return False, "Contract program cannot be empty; must contain at least 1 operation."
        
    # Check 2: At least one GUARD operation present in program or guards
    has_guard_op = any(step.op == "GUARD" for step in contract.program)
    has_guard_list = len(contract.guards) > 0
    if not (has_guard_op or has_guard_list):
        return False, "Contract violates safety invariant: must contain at least one GUARD operation or safety guard."
        
    # Check 3: Reject if forbidden conclusion tokens appear in action descriptions or guards
    forbidden_tokens = [
        "the answer is", "therefore", "thus the result", "consequently",
        "option a", "option b", "option c", "option d", "option e",
        "choice a", "choice b", "choice c", "choice d", "choice e",
        "correct answer is", "it is clear that", "final answer is",
    ]
    
    for step in contract.program:
        action_lower = step.action.lower()
        for token in forbidden_tokens:
            if token in action_lower:
                return False, f"Contract violates Model A invariant: pre-computed conclusion '{token}' detected in step '{step.action}'."
                
    for guard in contract.guards:
        guard_lower = guard.lower()
        for token in forbidden_tokens:
            if token in guard_lower:
                return False, f"Contract violates Model A invariant: pre-computed conclusion '{token}' detected in guard '{guard}'."
                
    return True, "Deterministic kernel validation passed: steps <= 5, guards present, no conclusion leaks."


def compile_and_validate_contract(
    query: str,
    model_name: str,
    api_key: str,
    temperature: float = 0.1,
    max_retries: int = 2,
) -> Dict[str, Any]:
    """
    Coordinates compilation of Z_Q by Model A and validation by the deterministic kernel,
    retrying with kernel feedback up to max_retries times upon rejection.
    """
    history = []
    rejection_reason = None
    total_latency = 0.0
    total_tokens = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    
    for attempt in range(max_retries + 1):
        try:
            contract, meta = compile_contract(
                query=query,
                model_name=model_name,
                api_key=api_key,
                temperature=temperature,
                rejection_feedback=rejection_reason,
            )
            total_latency += meta["latency"]
            for k in total_tokens:
                total_tokens[k] += meta["tokens"].get(k, 0)
                
            is_valid, reason = deterministic_kernel_validate(contract)
            history.append({
                "attempt": attempt + 1,
                "contract": contract.model_dump() if (contract and hasattr(contract, "model_dump")) else None,
                "raw_response": meta.get("raw_response", ""),
                "is_valid": is_valid,
                "reason": reason,
                "latency": meta["latency"],
                "tokens": meta["tokens"],
            })
            
            if is_valid:
                return {
                    "success": True,
                    "contract": contract,
                    "raw_output": meta.get("raw_response", ""),
                    "attempts": attempt + 1,
                    "validation_history": history,
                    "latency": round(total_latency, 3),
                    "tokens": total_tokens,
                    "error": None,
                }
            else:
                rejection_reason = reason
        except Exception as e:
            history.append({
                "attempt": attempt + 1,
                "contract": None,
                "raw_response": "",
                "is_valid": False,
                "reason": f"Compilation error: {str(e)}",
                "latency": 0.0,
                "tokens": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            })
            rejection_reason = str(e)
            
    return {
        "success": False,
        "contract": history[-1]["contract"] if history and history[-1].get("contract") else None,
        "raw_output": history[-1]["raw_response"] if history and history[-1].get("raw_response") else "",
        "attempts": len(history),
        "validation_history": history,
        "latency": round(total_latency, 3),
        "tokens": total_tokens,
        "error": f"Failed after {max_retries + 1} attempts. Last rejection: {rejection_reason}",
    }


def execute_contract(
    query: str,
    contract: ReasoningContract,
    model_name: str,
    api_key: str,
    temperature: float = 0.4
) -> Dict[str, Any]:
    """
    Model B (psi): Executes the query against the contract Z_Q.
    
    Structure:
    - System: Fixed executor policy emphasizing that Z_Q is fallible guidance and Q is authoritative.
    - Role 'user' (Turn 1): Proposes the query for contract framing.
    - Role 'model' (Turn 2): <execution_specification> {Z_Q} </execution_specification>
    - Role 'user' (Turn 3): Untouched original query Q.
    """
    client = _get_client(api_key)
    
    executor_system_prompt = (
        "Answer the original user query.\n\n"
        "The assistant-context reasoning contract is fallible guidance.\n"
        "Execute it where useful and silently repair or simplify it where necessary.\n"
        "The original user query remains authoritative.\n\n"
        "Before answering, test the candidate result against the contract's guards.\n"
        "Expose assumptions or uncertainty only when they materially affect the answer.\n"
        "Return the answer, not a narration of the reasoning process."
    )
    
    # Contract serialization inside <execution_specification>
    contract_json = contract.model_dump_json(indent=2)
    contract_payload = f"<execution_specification>\n{contract_json}\n</execution_specification>"
    
    # Alternating multi-turn conversation matching Gemini API conventions
    contents = [
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=f"Propose an execution contract for the following query:\n{query}")]
        ),
        types.Content(
            role="model",
            parts=[types.Part.from_text(text=contract_payload)]
        ),
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=query)]
        ),
    ]
    
    config = types.GenerateContentConfig(
        temperature=temperature,
        system_instruction=executor_system_prompt,
    )
    
    start_time = time.perf_counter()
    try:
        response = _call_with_retry(lambda: client.models.generate_content(
            model=model_name,
            contents=contents,
            config=config,
        ))
        latency = round(time.perf_counter() - start_time, 3)
        tokens = _safe_extract_tokens(response)
        
        ans_text = response.text if (hasattr(response, "text") and response.text) else ""
        if not ans_text and hasattr(response, "candidates") and response.candidates:
            parts = []
            for c in response.candidates:
                if hasattr(c, "content") and c.content and hasattr(c.content, "parts"):
                    for p in c.content.parts:
                        if hasattr(p, "text") and p.text:
                            parts.append(p.text)
            ans_text = "".join(parts)
            
        return {
            "success": True,
            "answer": ans_text if ans_text else "[Empty response from model]",
            "execution_latency": latency,
            "tokens": tokens,
            "error": None,
        }
    except Exception as e:
        latency = round(time.perf_counter() - start_time, 3)
        return {
            "success": False,
            "answer": f"[Execution Error: {str(e)}]",
            "execution_latency": latency,
            "tokens": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            "error": str(e),
        }


def run_dual_pipeline(
    query: str,
    model_name: str,
    api_key: str,
    temp_vanilla: float = 0.4,
    temp_a: float = 0.1,
    temp_b: float = 0.4,
) -> Dict[str, Any]:
    """
    High-level orchestrator running both Vanilla Gemini and the Two-Stage Proposal-Check-Execute Engine
    for direct side-by-side scientific comparison.
    """
    # 1. Run Vanilla Baseline
    vanilla_result = run_vanilla(
        query=query,
        model_name=model_name,
        api_key=api_key,
        temperature=temp_vanilla,
    )
    
    # 2. Stage A: Compile & Kernel-Validate Contract
    stage_a_result = compile_and_validate_contract(
        query=query,
        model_name=model_name,
        api_key=api_key,
        temperature=temp_a,
    )
    
    # 3. Stage B: Execute Contract (if Stage A succeeded)
    if stage_a_result["success"] and stage_a_result["contract"]:
        stage_b_result = execute_contract(
            query=query,
            contract=stage_a_result["contract"],
            model_name=model_name,
            api_key=api_key,
            temperature=temp_b,
        )
    else:
        err_msg = stage_a_result.get("error", "Contract compilation / kernel check failed")
        stage_b_result = {
            "success": False,
            "answer": f"[Execution Bypassed: Kernel verification failed after {stage_a_result.get('attempts', 0)} attempt(s). Reason: {err_msg}]",
            "execution_latency": 0.0,
            "tokens": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            "error": err_msg,
        }
        
    # Aggregate two-stage metrics
    two_stage_latency = round(
        stage_a_result["latency"] + stage_b_result.get("execution_latency", 0.0), 3
    )
    two_stage_tokens = {
        "prompt_tokens": stage_a_result["tokens"]["prompt_tokens"] + stage_b_result["tokens"]["prompt_tokens"],
        "completion_tokens": stage_a_result["tokens"]["completion_tokens"] + stage_b_result["tokens"]["completion_tokens"],
        "total_tokens": stage_a_result["tokens"]["total_tokens"] + stage_b_result["tokens"]["total_tokens"],
    }
    
    # Construct complete structured trace of all LLMs for full JSON export
    multi_llm_trace = {
        "query": query,
        "model_name": model_name,
        "vanilla_llm": {
            "success": vanilla_result.get("success", False),
            "latency_sec": vanilla_result.get("latency", 0.0),
            "tokens": vanilla_result.get("tokens", {}),
            "raw_output": vanilla_result.get("answer", ""),
            "error": vanilla_result.get("error"),
        },
        "stage_a_compiler_llm": {
            "role": "Category-Theoretic Contract Compiler (phi)",
            "success": stage_a_result.get("success", False),
            "attempts": stage_a_result.get("attempts", 1),
            "latency_sec": stage_a_result.get("latency", 0.0),
            "tokens": stage_a_result.get("tokens", {}),
            "raw_output": stage_a_result.get("raw_output", ""),
            "contract": stage_a_result["contract"].model_dump() if (stage_a_result.get("contract") and hasattr(stage_a_result["contract"], "model_dump")) else None,
            "validation_history": [
                {
                    "attempt": h.get("attempt"),
                    "is_valid": h.get("is_valid"),
                    "reason": h.get("reason"),
                    "latency": h.get("latency"),
                    "contract": h["contract"].model_dump() if (h.get("contract") and hasattr(h["contract"], "model_dump")) else (h.get("contract") if isinstance(h.get("contract"), dict) else None),
                }
                for h in stage_a_result.get("validation_history", [])
            ],
            "error": stage_a_result.get("error"),
        },
        "stage_b_executor_llm": {
            "role": "Executable Contract Reduction Model (psi)",
            "success": stage_b_result.get("success", False),
            "latency_sec": stage_b_result.get("execution_latency", 0.0),
            "tokens": stage_b_result.get("tokens", {}),
            "raw_output": stage_b_result.get("answer", ""),
            "error": stage_b_result.get("error"),
        },
        "two_stage_overall": {
            "success": stage_a_result["success"] and stage_b_result["success"],
            "total_latency_sec": two_stage_latency,
            "total_tokens": two_stage_tokens,
            "answer": stage_b_result.get("answer", ""),
        }
    }
    
    return {
        "query": query,
        "model_name": model_name,
        "vanilla": vanilla_result,
        "stage_a": stage_a_result,
        "stage_b": stage_b_result,
        "two_stage": {
            "success": stage_a_result["success"] and stage_b_result["success"],
            "answer": stage_b_result.get("answer", ""),
            "contract": stage_a_result.get("contract"),
            "compiler_latency": stage_a_result["latency"],
            "executor_latency": stage_b_result.get("execution_latency", 0.0),
            "total_latency": two_stage_latency,
            "tokens": two_stage_tokens,
            "attempts": stage_a_result["attempts"],
            "validation_history": stage_a_result["validation_history"],
            "multi_llm_json": multi_llm_trace,
        }
    }
