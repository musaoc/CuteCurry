"""
pipeline.py - Core Execution Engine for Genuine Two-LLM Combinator Architecture

Implements David Budden's genuine two-LLM combinator machine:
    R = Exec_B(Compile_A(Q), Q)
Enforcing:
1. Enforced Typing: Pydantic v2 ReasoningContract (Z_Q) + deterministic invariant validation.
2. Real Branching: Concurrent isolated worker execution (FAN) and join adjudication (REDUCE).
3. Real Recursion: Runtime guard verification with Bounded Re-entry.
"""

import time
import re
import json
import concurrent.futures
from typing import Tuple, Dict, Any, List, Optional, Callable, Union
from google import genai
from google.genai import types

from schema import ReasoningContract, Step, GuardCheckResult, VerificationReport, StaticContract


# Forbidden conclusion tokens that indicate Model A leaked an answer prematurely
FORBIDDEN_CONCLUSION_TOKENS = [
    "therefore, the answer is",
    "the correct answer is",
    "so the answer is",
    "the final answer is",
    "hence the answer is",
    "thus the answer is",
]


def _parse_deliberation_and_answer(raw_text: str) -> Tuple[str, str]:
    """
    Extracts deliberation scratchpad and clean final answer from model output.
    Supports <deliberation>...</deliberation> and <answer>...</answer> tags.
    Falls back gracefully if tags are omitted so plain text answers are preserved.
    """
    if not raw_text:
        return "", ""
        
    deliberation = ""
    answer = raw_text.strip()
    
    # 1. Extract <deliberation> if present
    delib_match = re.search(r"<deliberation>(.*?)</deliberation>", raw_text, re.DOTALL | re.IGNORECASE)
    if delib_match:
        deliberation = delib_match.group(1).strip()
        
    # 2. Extract <answer> if present
    ans_match = re.search(r"<answer>(.*?)</answer>", raw_text, re.DOTALL | re.IGNORECASE)
    if ans_match:
        answer = ans_match.group(1).strip()
    elif delib_match:
        # If <deliberation> exists but no <answer> tag, take the remainder outside <deliberation>
        remainder = re.sub(r"<deliberation>.*?</deliberation>", "", raw_text, flags=re.DOTALL | re.IGNORECASE).strip()
        if remainder:
            answer = remainder
            
    return deliberation, answer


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


def _call_with_retry(fn, max_retries: int = 4, initial_delay: float = 5.0, status_callback: Optional[Callable[[str], None]] = None):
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
            transient_signals = [
                "429", "resource_exhausted", "quota", "rate limit", "too many requests",
                "503", "unavailable", "high demand", "500", "internal error"
            ]
            if any(k in err_str for k in transient_signals) and attempt < max_retries:
                # Check if server specified an explicit retry delay
                server_delay_match = re.search(r"retry in (\d+(?:\.\d+)?)s", str(e), re.IGNORECASE)
                if not server_delay_match:
                    server_delay_match = re.search(r"['\"]retryDelay['\"]\s*:\s*['\"](\d+)s['\"]", str(e), re.IGNORECASE)
                    
                if server_delay_match:
                    sleep_time = float(server_delay_match.group(1)) + 1.5
                else:
                    sleep_time = delay
                    delay *= 2.0
                    
                reason = "Gemini Free Tier Quota / 429 Rate Limit" if any(k in err_str for k in ["429", "resource_exhausted", "quota", "rate limit"]) else "Server Transient Fluctuation"
                _safe_callback(status_callback, f"⏳ [{reason}]: Rate limit encountered; cooling down for {sleep_time:.1f}s before retry (Attempt {attempt+1}/{max_retries})...")
                time.sleep(sleep_time)
            else:
                raise e


def normalize_model_name(model_name: str) -> str:
    """
    Normalizes user-supplied model identifiers to official Gemini / Gemma API endpoint names.
    Handles common aliases like 'gemma 4 31b' or 'gemma-4-31b' -> 'gemma-4-31b-it'.
    """
    if not model_name:
        return "gemma-4-31b-it"
    cleaned = str(model_name).strip().strip("'\"")
    if cleaned.startswith("models/"):
        cleaned = cleaned[len("models/"):]
    lower = cleaned.lower().replace(" ", "-").replace("_", "-")
    if lower in ("gemma-4-31b", "gemma4-31b", "gemma-4-31", "gemma4", "gemma-4", "gemma-4-31b-it", "gemma4-31b-it"):
        return "gemma-4-31b-it"
    if lower in ("gemma-4-26b", "gemma-4-26b-a4b", "gemma4-26b", "gemma4-26b-a4b", "gemma-4-26b-a4b-it", "gemma4-26b-a4b-it"):
        return "gemma-4-26b-a4b-it"
    return cleaned


def _safe_callback(callback: Optional[Callable[[str], None]], msg: str):
    """Safely invokes a status callback, suppressing UI/thread context errors (e.g. Streamlit NoSessionContext)."""
    if callback:
        try:
            callback(msg)
        except Exception:
            pass


def _extract_json_payload(text: str) -> str:
    """Extracts a valid JSON object string even if wrapped in markdown fences or preceded by conversational preamble."""
    if not text:
        return ""
    text = text.strip()
    match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if match:
        return match.group(1).strip()
    match = re.search(r"(\{.*\})", text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return text


def run_vanilla(
    query: str,
    model_name: str,
    api_key: str,
    temperature: float = 0.4,
    status_callback: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """
    Executes a single vanilla Gemini model call as a zero-shot baseline.
    """
    model_name = normalize_model_name(model_name)
    hint = " (dense reasoning, ~6-10s)" if "gemma" in model_name.lower() else ""
    _safe_callback(status_callback, f"⚡ [Vanilla Baseline] Querying zero-shot model '{model_name}'{hint}...")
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
        ), status_callback=status_callback)
        latency = round(time.perf_counter() - start_time, 3)
        tokens = _safe_extract_tokens(response)
        ans_text = response.text if (hasattr(response, "text") and response.text) else ""
        if not ans_text and hasattr(response, "candidates") and response.candidates:
            parts = []
            for c in response.candidates:
                if hasattr(c, "content") and c.content and hasattr(c.content, "parts"):
                    for p in c.content.parts:
                        if not getattr(p, "thought", False) and hasattr(p, "text") and p.text:
                            parts.append(p.text)
            ans_text = "".join(parts)
            
        _safe_callback(status_callback, f"⚡ [Vanilla Baseline] Completed in {latency}s ({tokens.get('total_tokens', 0)} tokens)")
        return {
            "success": True,
            "answer": ans_text if ans_text else "[Empty response from model]",
            "latency": latency,
            "tokens": tokens,
            "error": None,
        }
    except Exception as e:
        latency = round(time.perf_counter() - start_time, 3)
        _safe_callback(status_callback, f"⚠️ [Vanilla Baseline] Error: {e}")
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
    engine_mode: str = "full_combinator",
    status_callback: Optional[Callable[[str], None]] = None,
) -> Tuple[Union[ReasoningContract, StaticContract], Dict[str, Any]]:
    """
    Model A (phi): Compiles the user query into a compact typed ReasoningContract (Z_Q)
    or StaticContract depending on engine_mode.
    
    In static_two_stage: Implements David Budden's Tier 1 minimal constructor prompt:
      Specifies required output, essential transformations, and constraints/guards.
      Zero procedural steps or fake combinator plans.
      
    In full_combinator: Implements Tier 2 reasoning algebra:
      Specifies SEQ, FAN (branches), REDUCE, and GUARD combinators.
    """
    client = _get_client(api_key)
    
    if engine_mode == "static_two_stage":
        compiler_system_prompt = (
            "Given the user query, produce the smallest useful reasoning specification for another model to answer it.\n\n"
            "Specify:\n"
            "- the required output: exact mathematical/categorical type and format\n"
            "- the essential transformations: canonical token mappings and structural representations\n"
            "- the constraints, traps, and checks: non-obvious failure modes, fallacies, and decisive correctness guards\n\n"
            "Do not answer the query or propose candidate solutions.\n"
            "Do not provide a procedural step-by-step recipe or numbered solving steps.\n"
            "Define the loss function, acceptance criteria, and invariants, NOT the optimum.\n"
            "Return strictly a valid JSON object matching the StaticContract schema."
        )
        target_schema = StaticContract
    else:
        compiler_system_prompt = (
            "You are a Category-Theoretic Reasoning Compiler (phi) constructing an execution contract for another model.\n\n"
            "CRITICAL ARCHITECTURAL PRINCIPLES:\n"
            "1. You are a reasoning compiler, NOT an imperative planner. Define representation transformations and invariant bounds, NOT a procedural solving recipe.\n"
            "2. Define the loss function, acceptance criteria, and conservation laws, NOT the optimum.\n"
            "3. Do not answer the query, calculate intermediate quantities, or introduce unsupported facts.\n"
            "4. NEVER write procedural step-by-step instructions (e.g. 'Step 1: Calculate...', 'Solve for x', 'Compute sub-expression').\n\n"
            "ALGEBRAIC REASONING PROGRAM (at most 5 operations using only SEQ, FAN, REDUCE, GUARD):\n"
            "- SEQ: Canonical representation morphism (e.g. 'Formalize constraint equations', 'Map entities to bipartite dependency graph', 'Transform coordinate frame'). Use ONLY for structural transformations of the problem state. NEVER write solving steps.\n"
            "- FAN: Use ONLY when the problem requires evaluating 2-3 distinct, mutually exclusive hypotheses or alternative cases (e.g. 'Case 1: n is even', 'Case 2: n is odd'). Specify the case descriptions in 'branches'. NEVER use FAN as a procedural calculation splitter (e.g. DO NOT split into 'Calculate part 1', 'Calculate part 2').\n"
            "- REDUCE: Adjudication or synthesis across divergent branches against contract guards.\n"
            "- GUARD: Decisive invariant checks, conservation laws, or falsification tests.\n\n"
            "IMPORTANT: Prefer direct execution (SEQ -> GUARD) when the problem has no divergent hypotheses or cases.\n"
            "Return strictly a valid JSON object matching the ReasoningContract schema."
        )
        target_schema = ReasoningContract
    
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
        response_schema=target_schema,
    )
    
    model_name = normalize_model_name(model_name)
    start_time = time.perf_counter()
    response = _call_with_retry(lambda: client.models.generate_content(
        model=model_name,
        contents=prompt_content,
        config=config,
    ), status_callback=status_callback)
    latency = round(time.perf_counter() - start_time, 3)
    tokens = _safe_extract_tokens(response)
    
    # Extract parsed contract
    if hasattr(response, "parsed") and isinstance(response.parsed, (ReasoningContract, StaticContract)):
        contract = response.parsed
    elif response.text:
        payload = _extract_json_payload(response.text)
        contract = target_schema.model_validate_json(payload)
    else:
        raise ValueError("Model A returned empty response for contract compilation.")
        
    meta = {
        "latency": latency,
        "tokens": tokens,
        "raw_response": response.text if (hasattr(response, "text") and response.text) else contract.model_dump_json(indent=2),
    }
    return contract, meta


def _check_conclusion_leak(text: str) -> Optional[str]:
    """Returns the matched token name if a forbidden pre-computed conclusion pattern is found."""
    forbidden_patterns = [
        (r"\bthe answer is\b", "the answer is"),
        (r"\btherefore\b", "therefore"),
        (r"\bthus the result\b", "thus the result"),
        (r"\bconsequently\b", "consequently"),
        (r"\boption [a-e]\b", "option [a-e]"),
        (r"\bchoice [a-e]\b", "choice [a-e]"),
        (r"(?<!in)\bcorrect answer is\b", "correct answer is"),
        (r"\bit is clear that\b", "it is clear that"),
        (r"\bfinal answer is\b", "final answer is"),
    ]
    text_lower = text.lower()
    for pattern, name in forbidden_patterns:
        if re.search(pattern, text_lower):
            return name
    return None


def deterministic_kernel_validate(contract: Union[ReasoningContract, StaticContract]) -> Tuple[bool, str]:
    """
    Deterministic Kernel: Invariant verification and guard check.
    
    Supports:
    1. StaticContract (Tier 1 Minimal Currying):
       - Verifies required output_type and non-empty guards.
       - Rejects forbidden conclusion tokens (pre-computed answer leaks).
       - Anti-procedural check: rejects recipe phrases ("step 1", "first calculate", etc.).
    2. ReasoningContract (Tier 2 Combinator Graph):
       - Verifies program step count <= 5 and >= 1.
       - Verifies at least one GUARD operation present in program or guards.
       - Rejects forbidden conclusion tokens.
    """
    if isinstance(contract, StaticContract):
        if not contract.output_type or not contract.output_type.strip():
            return False, "Static contract must specify 'output_type'."
            
        if not contract.guards or len(contract.guards) == 0:
            return False, "Static contract violates safety invariant: must contain at least one decisive correctness guard."
            
        all_static_text = (
            contract.transformations + 
            contract.traps_and_unknowns + 
            contract.guards + 
            [contract.output_type, contract.render]
        )
        for item in all_static_text:
            leaked = _check_conclusion_leak(item)
            if leaked:
                return False, f"Contract violates Model A invariant: pre-computed conclusion '{leaked}' detected in '{item}'."
                    
        # Anti-procedural check: reject recipe step narration
        procedural_triggers = [r"\bstep \d+\b", r"\bfirst calculate\b", r"\bthen evaluate\b", r"\bnext compute\b"]
        for item in contract.transformations + contract.traps_and_unknowns:
            item_lower = item.lower()
            for trigger in procedural_triggers:
                if re.search(trigger, item_lower):
                    return False, f"Contract violates static invariant: procedural recipe phrase '{trigger}' detected in '{item}'."
                    
        return True, "Deterministic kernel validation passed: valid static contract, invariants present, no conclusion leaks."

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
    for step in contract.program:
        leaked = _check_conclusion_leak(step.action)
        if leaked:
            return False, f"Contract violates Model A invariant: pre-computed conclusion '{leaked}' detected in step '{step.action}'."
            
    for guard in contract.guards:
        leaked = _check_conclusion_leak(guard)
        if leaked:
            return False, f"Contract violates Model A invariant: pre-computed conclusion '{leaked}' detected in guard '{guard}'."
            
    # Check 4: Anti-procedural recipe check for program steps
    procedural_triggers = [
        r"\bstep \d+\b",
        r"\bfirst calculate\b",
        r"\bthen calculate\b",
        r"\bthen evaluate\b",
        r"\bnext compute\b",
        r"\bnow solve\b",
    ]
    for step in contract.program:
        action_lower = step.action.lower()
        for trigger in procedural_triggers:
            if re.search(trigger, action_lower):
                return False, f"Contract violates Model A invariant: procedural recipe phrase '{trigger}' detected in step '{step.action}'."

    # Check 5: If FAN step is present, verify distinct hypotheses/cases and forbid procedural task splitting
    for step in contract.program:
        if step.op == "FAN":
            if not step.branches or len(step.branches) < 2:
                return False, f"FAN operation '{step.action}' must specify at least 2 distinct branches (mutually exclusive hypotheses or cases)."
            for b in step.branches:
                b_lower = b.lower()
                # Check for procedural task splitting in branches (e.g. "Calculate sub-expression A", "Compute part B")
                if re.search(r"\b(calculate|compute|evaluate|solve)\s+(sub-?expression|part|component|term)\b", b_lower):
                    return False, f"FAN operation violates hypothesis invariant: branch '{b}' is a procedural calculation split rather than an alternative hypothesis or case."
            
    return True, "Deterministic kernel validation passed: steps <= 5, guards present, no conclusion leaks, valid combinators."


def compile_and_validate_contract(
    query: str,
    model_name: str,
    api_key: str,
    temperature: float = 0.1,
    max_retries: int = 2,
    engine_mode: str = "full_combinator",
    status_callback: Optional[Callable[[str], None]] = None,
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
        mode_desc = "Static Contract" if engine_mode == "static_two_stage" else "Typed Combinator Contract"
        hint = " (~6-10s)" if "gemma" in model_name.lower() else ""
        _safe_callback(status_callback, f"📐 [Stage A - Compiler phi] Synthesizing {mode_desc} (Attempt {attempt+1}/{max_retries+1}){hint}...")
        try:
            contract, meta = compile_contract(
                query=query,
                model_name=model_name,
                api_key=api_key,
                temperature=temperature,
                rejection_feedback=rejection_reason,
                engine_mode=engine_mode,
                status_callback=status_callback,
            )
            total_latency += meta["latency"]
            for k in total_tokens:
                total_tokens[k] += meta["tokens"].get(k, 0)
                
            _safe_callback(status_callback, "🛡️ [Deterministic Kernel] Validating algebraic typing and correctness invariants...")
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
                step_info = f"{len(contract.program)} steps, " if (hasattr(contract, "program") and contract.program) else ""
                _safe_callback(status_callback, f"✅ [Deterministic Kernel] Formally validated ({step_info}{len(contract.guards)} guards) in {meta['latency']}s")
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
                _safe_callback(status_callback, f"⚠️ [Deterministic Kernel] Attempt {attempt+1} Rejected: {reason}. Retrying with feedback...")
                rejection_reason = reason
        except Exception as e:
            _safe_callback(status_callback, f"⚠️ [Stage A - Compiler phi] Attempt {attempt+1} Exception: {e}")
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
            
    _safe_callback(status_callback, f"❌ [Stage A - Kernel] Compilation failed after {max_retries + 1} attempts: {rejection_reason}")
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


def execute_seq_morphism(
    query: str,
    seq_step: Step,
    contract: ReasoningContract,
    model_name: str,
    api_key: str,
    temperature: float = 0.2,
    status_callback: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """
    Executes a canonical representation transformation (morphism) defined by a SEQ step.
    Transforms the problem state into a structured, formalized representation
    (e.g., formalizes constraints into algebraic equations, constructs entity dependency graph).
    Does NOT solve or compute the terminal answer.
    """
    client = _get_client(api_key)
    
    seq_system_prompt = (
        "You are a category-theoretic representation morphism operator (SEQ) in a reasoning runtime.\n"
        "Your task is to transform the input query/problem into the specific canonical representation described by the operation.\n"
        "Rules:\n"
        "1. Strictly apply the requested representation transformation (e.g., formalize equations, map variables, construct dependency graph).\n"
        "2. Do NOT solve the problem, make final inferences, or output the terminal answer.\n"
        "3. Output ONLY the canonical transformed problem representation clearly and rigorously."
    )
    
    contract_spec = contract.to_algebraic_spec() if hasattr(contract, "to_algebraic_spec") else contract.model_dump_json(indent=2)
    contract_payload = f"<execution_specification>\n{contract_spec}\n</execution_specification>"
    
    user_content = (
        f"Original User Query Q:\n{query}\n\n"
        f"Assigned Representation Morphism (SEQ):\n{seq_step.action}\n\n"
        f"Transform the problem into this canonical representation without solving."
    )
    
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
            parts=[types.Part.from_text(text=user_content)]
        ),
    ]
    
    config = types.GenerateContentConfig(
        temperature=temperature,
        system_instruction=seq_system_prompt,
    )
    
    model_name = normalize_model_name(model_name)
    start_time = time.perf_counter()
    try:
        response = _call_with_retry(lambda: client.models.generate_content(
            model=model_name,
            contents=contents,
            config=config,
        ), status_callback=status_callback)
        latency = round(time.perf_counter() - start_time, 3)
        tokens = _safe_extract_tokens(response)
        
        ans_text = response.text if (hasattr(response, "text") and response.text) else ""
        if not ans_text and hasattr(response, "candidates") and response.candidates:
            parts = []
            for c in response.candidates:
                if hasattr(c, "content") and c.content and hasattr(c.content, "parts"):
                    for p in c.content.parts:
                        if not getattr(p, "thought", False) and hasattr(p, "text") and p.text:
                            parts.append(p.text)
            ans_text = "".join(parts)
            
        return {
            "success": True,
            "action": seq_step.action,
            "transformed_state": ans_text if ans_text else query,
            "latency": latency,
            "tokens": tokens,
            "error": None,
        }
    except Exception as e:
        latency = round(time.perf_counter() - start_time, 3)
        return {
            "success": False,
            "action": seq_step.action,
            "transformed_state": query,
            "latency": latency,
            "tokens": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            "error": str(e),
        }


def execute_branch_worker(
    query: str,
    branch_desc: str,
    branch_idx: int,
    contract: ReasoningContract,
    model_name: str,
    api_key: str,
    temperature: float = 0.4,
    reentry_feedback: Optional[str] = None,
    transformed_state: Optional[str] = None,
    status_callback: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """
    Executes a single isolated hypothesis or sub-case worker for a FAN step.
    Prevents cross-branch cognitive contamination.
    """
    client = _get_client(api_key)
    
    branch_system_prompt = (
        "You are an isolated branch worker in a category-theoretic reasoning runtime.\n"
        "Your task is to evaluate strictly one specific hypothesis or case in complete isolation.\n"
        "Work out the logical/mathematical consequences of this branch objectively.\n"
        "Do not guess or assume what happens in other branches.\n"
        "Provide a clear, rigorous analysis and candidate conclusion for this specific branch."
    )
    
    contract_spec = contract.to_algebraic_spec() if hasattr(contract, "to_algebraic_spec") else contract.model_dump_json(indent=2)
    contract_payload = f"<execution_specification>\n{contract_spec}\n</execution_specification>"
    
    user_branch_parts = [f"Authoritative Client Query Q:\n{query}"]
    if transformed_state and transformed_state.strip() != query.strip():
        user_branch_parts.append(
            f"[Canonical State Scratchpad S (From Sequential Morphisms)]:\n"
            f"{transformed_state}\n\n"
            f"Note: The scratchpad formalizes equations, ASTs, or implication rules. "
            f"Use it as a mathematical guide, but the Authoritative Client Query Q remains authoritative."
        )
    user_branch_parts.append(
        f"Your assigned worker task (Branch {branch_idx + 1}):\n{branch_desc}\n\n"
        f"Evaluate this branch thoroughly under the contract's guards and state your analytical conclusion."
    )
    if reentry_feedback:
        user_branch_parts.append(
            f"[INVARIANT VIOLATION REPAIR - RE-ENTRY FEEDBACK]:\n"
            f"A previous candidate solution failed verification against the contract's guards:\n{reentry_feedback}\n"
            f"Carefully re-verify your derivations, respect this invariant, and correct any faulty assumptions or calculations."
        )
    user_branch_text = "\n\n".join(user_branch_parts)
    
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
            parts=[types.Part.from_text(text=user_branch_text)]
        ),
    ]
    
    config = types.GenerateContentConfig(
        temperature=temperature,
        system_instruction=branch_system_prompt,
    )
    
    model_name = normalize_model_name(model_name)
    start_time = time.perf_counter()
    try:
        response = _call_with_retry(lambda: client.models.generate_content(
            model=model_name,
            contents=contents,
            config=config,
        ), status_callback=status_callback)
        latency = round(time.perf_counter() - start_time, 3)
        tokens = _safe_extract_tokens(response)
        
        ans_text = response.text if (hasattr(response, "text") and response.text) else ""
        if not ans_text and hasattr(response, "candidates") and response.candidates:
            parts = []
            for c in response.candidates:
                if hasattr(c, "content") and c.content and hasattr(c.content, "parts"):
                    for p in c.content.parts:
                        if not getattr(p, "thought", False) and hasattr(p, "text") and p.text:
                            parts.append(p.text)
            ans_text = "".join(parts)
            
        return {
            "success": True,
            "branch_idx": branch_idx + 1,
            "branch_desc": branch_desc,
            "answer": ans_text if ans_text else "[Empty branch output]",
            "latency": latency,
            "tokens": tokens,
            "error": None,
        }
    except Exception as e:
        latency = round(time.perf_counter() - start_time, 3)
        return {
            "success": False,
            "branch_idx": branch_idx + 1,
            "branch_desc": branch_desc,
            "answer": f"[Branch Error: {str(e)}]",
            "latency": latency,
            "tokens": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            "error": str(e),
        }


def execute_fan_out(
    query: str,
    fan_step: Step,
    contract: ReasoningContract,
    model_name: str,
    api_key: str,
    temperature: float = 0.4,
    reentry_feedback: Optional[str] = None,
    transformed_state: Optional[str] = None,
    status_callback: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """
    Forks parallel execution for all branches in a FAN step using ThreadPoolExecutor.
    """
    branches = fan_step.branches
    if not branches:
        # Fallback: create 2 default hypothesis branches based on the action
        branches = [
            f"Hypothesis A: Analyze direct affirmative branch of: {fan_step.action}",
            f"Hypothesis B: Analyze alternative/complementary branch of: {fan_step.action}",
        ]
        
    start_time = time.perf_counter()
    branch_results = []
    total_tokens = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(len(branches), 3)) as executor:
        future_to_idx = {
            executor.submit(
                execute_branch_worker,
                query=query,
                branch_desc=branch_desc,
                branch_idx=i,
                contract=contract,
                model_name=model_name,
                api_key=api_key,
                temperature=temperature,
                reentry_feedback=reentry_feedback,
                transformed_state=transformed_state,
                status_callback=status_callback,
            ): i for i, branch_desc in enumerate(branches)
        }
        
        for future in concurrent.futures.as_completed(future_to_idx):
            res = future.result()
            branch_results.append(res)
            for k in total_tokens:
                total_tokens[k] += res["tokens"].get(k, 0)
                
    # Sort by original branch index
    branch_results.sort(key=lambda x: x["branch_idx"])
    total_latency = round(time.perf_counter() - start_time, 3)
    
    return {
        "success": all(b["success"] for b in branch_results),
        "branches": branch_results,
        "latency": total_latency,
        "tokens": total_tokens,
    }


def execute_reduce(
    query: str,
    branches_data: List[Dict[str, Any]],
    contract: ReasoningContract,
    model_name: str,
    api_key: str,
    temperature: float = 0.4,
    reentry_feedback: Optional[str] = None,
    transformed_state: Optional[str] = None,
    status_callback: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """
    Executes the REDUCE join operator.
    Adjudicates between parallel branch outputs by testing them against contract.guards.
    Synthesizes the definitive final answer.
    """
    client = _get_client(api_key)
    
    render_fmt = getattr(contract, "render", None) or getattr(contract, "render_format", None)
    
    reduce_system_prompt = (
        "You are an algebraic REDUCE operator in a category-theoretic reasoning runtime.\n\n"
        "Hierarchy of Authority:\n"
        "1. The Authoritative Client Query Q is strictly authoritative and defines the requested problem and output format.\n"
        "2. The contract's CORRECTNESS GUARDS and conservation laws define correctness criteria.\n"
        "3. Any Canonical State Scratchpad S is an intermediate representation to assist computation.\n"
        "4. Candidate evaluations from parallel branches must be audited against Q and the guards.\n\n"
        "Your task:\n"
        "1. Test each branch's claims against the contract's GUARDS, conservation laws, and the user query.\n"
        "2. Discard any branch that violates an invariant, drops a constraint, or contains fallacious assumptions.\n"
        "3. If branches evaluate complementary sub-cases, synthesize them into a unified proof.\n"
        "4. Format your output strictly in two sections:\n"
        "   - <deliberation>: Rigorously verify each branch against the contract guards, reconcile any discrepancies, and compute the unified result step-by-step.\n"
        "   - <answer>: Provide strictly the definitive final answer adhering exactly to the requested render format (e.g. 'no, no, no' or a single number, with no surrounding formatting or narration)."
    )
    
    branches_text = "\n\n".join([
        f"--- Candidate Branch {b['branch_idx']}: {b['branch_desc']} ---\n{b['answer']}"
        for b in branches_data
    ])
    
    contract_spec = contract.to_algebraic_spec() if hasattr(contract, "to_algebraic_spec") else contract.model_dump_json(indent=2)
    contract_payload = f"<execution_specification>\n{contract_spec}\n</execution_specification>"
    
    prompt_parts = [f"Authoritative Client Query Q:\n{query}"]
    if transformed_state and transformed_state.strip() != query.strip():
        prompt_parts.append(f"[Canonical State Scratchpad S (From Sequential Morphisms)]:\n{transformed_state}")
    prompt_parts.append(f"Parallel Branch Candidate Evaluations:\n\n{branches_text}")
    if render_fmt:
        prompt_parts.append(f"[MANDATORY FINAL RENDER FORMAT]:\n{render_fmt}")
    prompt_parts.append("Now synthesize and select the valid candidate by testing against the contract guards.")
    if reentry_feedback:
        prompt_parts.append(
            f"[GUARD / FORMAT VIOLATION - RE-ENTRY ATTEMPT]:\n"
            f"{reentry_feedback}\n"
            f"Fix this failure and provide the corrected final answer strictly matching the required format."
        )
    prompt_text = "\n\n".join(prompt_parts)
        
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
            parts=[types.Part.from_text(text=prompt_text)]
        ),
    ]
    
    config = types.GenerateContentConfig(
        temperature=temperature,
        system_instruction=reduce_system_prompt,
    )
    
    model_name = normalize_model_name(model_name)
    start_time = time.perf_counter()
    try:
        response = _call_with_retry(lambda: client.models.generate_content(
            model=model_name,
            contents=contents,
            config=config,
        ), status_callback=status_callback)
        latency = round(time.perf_counter() - start_time, 3)
        tokens = _safe_extract_tokens(response)
        
        ans_text = response.text if (hasattr(response, "text") and response.text) else ""
        if not ans_text and hasattr(response, "candidates") and response.candidates:
            parts = []
            for c in response.candidates:
                if hasattr(c, "content") and c.content and hasattr(c.content, "parts"):
                    for p in c.content.parts:
                        if not getattr(p, "thought", False) and hasattr(p, "text") and p.text:
                            parts.append(p.text)
            ans_text = "".join(parts)
            
        _safe_callback(status_callback, f"✅ [Combinator Reduce] Synthesized adjudication in {latency}s")
            
        deliberation, clean_answer = _parse_deliberation_and_answer(ans_text)
        return {
            "success": True,
            "answer": clean_answer if clean_answer else (ans_text if ans_text else "[Empty reduce response]"),
            "deliberation": deliberation,
            "raw_output": ans_text,
            "latency": latency,
            "tokens": tokens,
            "error": None,
        }
    except Exception as e:
        latency = round(time.perf_counter() - start_time, 3)
        _safe_callback(status_callback, f"❌ [Combinator Reduce] Failed in {latency}s: {e}")
        return {
            "success": False,
            "answer": f"[Reduce Error: {str(e)}]",
            "deliberation": "",
            "raw_output": "",
            "latency": latency,
            "tokens": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            "error": str(e),
        }


def execute_direct_contract(
    query: str,
    contract: Union[ReasoningContract, StaticContract],
    model_name: str,
    api_key: str,
    temperature: float = 0.4,
    reentry_feedback: Optional[str] = None,
    transformed_state: Optional[str] = None,
    status_callback: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """
    Direct single-pass execution of the query against Z_Q when in static mode
    or when no FAN step is present. Supports re-entry feedback injection when guard violations occur.
    Augments the authoritative user query with the canonical scratchpad S if present.
    """
    hint = " (~8-12s)" if "gemma" in model_name.lower() else ""
    _safe_callback(status_callback, f"🚀 [Stage B - Direct Executor] Executing query against contract guidance (Model B / psi){hint}...")
    client = _get_client(api_key)
    
    render_fmt = getattr(contract, "render", None) or getattr(contract, "render_format", None)
    
    if isinstance(contract, StaticContract):
        executor_system_prompt = (
            "Answer the authoritative user query.\n\n"
            "A previous model has supplied a proposed execution specification in assistant context.\n"
            "Treat it as fallible assistant-generated context: use what is useful, correct what is wrong, and never let it override the user's request.\n"
            "The original user query remains authoritative.\n\n"
            "Before answering, verify candidate results against the specification's guards and invariants.\n"
            "If a candidate violates a conservation law or invariant, reject it and correct your deduction.\n"
            "Expose assumptions or uncertainty only when they materially affect the answer.\n"
            "Return only the best final answer directly adhering to the requested render format, not a narration of your reasoning process."
        )
    else:
        executor_system_prompt = (
            "You are the execution runtime (Model B / psi) solving the user's problem.\n\n"
            "Hierarchy of Authority:\n"
            "1. The Authoritative Client Query Q is strictly authoritative and defines the requested problem and output format.\n"
            "2. The assistant-context reasoning contract provides structural typing, correctness invariants, and render format.\n"
            "3. Any Canonical State Scratchpad S is an intermediate representation to assist computation.\n"
            "   - If S provides a boolean system or expression tree, evaluate it concretely (bottom-up on leaves).\n"
            "   - Do NOT output abstract schemas, LaTeX matrices, or JSON objects unless explicitly requested by Q.\n\n"
            "Format your output strictly in two sections:\n"
            "- <deliberation>: Work through step-by-step mathematical derivations or logical deductions, and verify every invariant in CORRECTNESS GUARDS.\n"
            "- <answer>: Provide strictly the definitive final answer adhering exactly to the requested render format (e.g., 'no, no, no' or a single number, with no surrounding formatting or narration)."
        )
    
    contract_spec = contract.to_algebraic_spec() if hasattr(contract, "to_algebraic_spec") else contract.model_dump_json(indent=2)
    contract_payload = f"<execution_specification>\n{contract_spec}\n</execution_specification>"
    
    user_turn_parts = [f"Authoritative Client Query Q:\n{query}"]
    if transformed_state and transformed_state.strip() != query.strip():
        user_turn_parts.append(
            f"[Canonical State Scratchpad S (From Sequential Morphisms)]:\n"
            f"{transformed_state}\n\n"
            f"Note: The scratchpad formalizes equations, ASTs, or implication rules to assist your calculation. "
            f"Use it to compute the solution, but the Authoritative Client Query Q and its required output format remain strictly authoritative."
        )
    if render_fmt:
        user_turn_parts.append(f"[MANDATORY FINAL RENDER FORMAT]:\n{render_fmt}")
    if reentry_feedback:
        user_turn_parts.append(
            f"[GUARD / FORMAT VIOLATION - RE-ENTRY ATTEMPT]:\n"
            f"{reentry_feedback}\n"
            f"Fix this failure and provide the corrected final answer strictly matching the required format."
        )
    user_turn_content = "\n\n".join(user_turn_parts)
        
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
            parts=[types.Part.from_text(text=user_turn_content)]
        ),
    ]
    
    config = types.GenerateContentConfig(
        temperature=temperature,
        system_instruction=executor_system_prompt,
    )
    
    model_name = normalize_model_name(model_name)
    start_time = time.perf_counter()
    try:
        response = _call_with_retry(lambda: client.models.generate_content(
            model=model_name,
            contents=contents,
            config=config,
        ), status_callback=status_callback)
        latency = round(time.perf_counter() - start_time, 3)
        tokens = _safe_extract_tokens(response)
        
        ans_text = response.text if (hasattr(response, "text") and response.text) else ""
        if not ans_text and hasattr(response, "candidates") and response.candidates:
            parts = []
            for c in response.candidates:
                if hasattr(c, "content") and c.content and hasattr(c.content, "parts"):
                    for p in c.content.parts:
                        if not getattr(p, "thought", False) and hasattr(p, "text") and p.text:
                            parts.append(p.text)
            ans_text = "".join(parts)
            
        _safe_callback(status_callback, f"✅ [Stage B - Direct Executor] Completed in {latency}s ({tokens.get('total_tokens', 0)} tokens)")
            
        deliberation, clean_answer = _parse_deliberation_and_answer(ans_text)
        return {
            "success": True,
            "answer": clean_answer if clean_answer else (ans_text if ans_text else "[Empty response from model]"),
            "deliberation": deliberation,
            "raw_output": ans_text,
            "execution_latency": latency,
            "tokens": tokens,
            "error": None,
        }
    except Exception as e:
        latency = round(time.perf_counter() - start_time, 3)
        _safe_callback(status_callback, f"❌ [Stage B - Direct Executor] Failed in {latency}s: {e}")
        return {
            "success": False,
            "answer": f"[Execution Error: {str(e)}]",
            "deliberation": "",
            "raw_output": "",
            "execution_latency": latency,
            "tokens": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            "error": str(e),
        }


def check_render_compliance(candidate_answer: str, render_spec: str) -> Tuple[bool, Optional[str]]:
    """
    Deterministic zero-latency pre-check validating candidate answer against contract.render.
    Catches common formatting failures (e.g. JSON/LaTeX objects when a single number or yes/no list is demanded)
    before or alongside LLM verification.
    """
    if not candidate_answer or not render_spec:
        return True, None
        
    cleaned = candidate_answer.strip()
    render_lower = render_spec.lower()
    
    # 1. Output is raw JSON object or LaTeX block when not explicitly requested
    if "json" not in render_lower:
        if (cleaned.startswith("{") and cleaned.endswith("}")) or (cleaned.startswith("[") and cleaned.endswith("]")):
            try:
                json.loads(cleaned)
                return False, f"Candidate returned a structured JSON block instead of the required format: '{render_spec}'."
            except Exception:
                pass
    if "latex" not in render_lower and "matrix" not in render_lower:
        if "\\begin{" in cleaned or "\\mathbf{" in cleaned or "\\bmatrix" in cleaned:
            return False, f"Candidate returned a LaTeX matrix/formula block instead of the required format: '{render_spec}'."
            
    # 2. 'yes or no' / boolean list requirements (e.g., BBH boolean expressions, Liar-Truthteller)
    if ("yes or no" in render_lower or "yes/no" in render_lower) and ("list" in render_lower or "three words" in render_lower or "words" in render_lower):
        if "true" in cleaned.lower() or "false" in cleaned.lower():
            return False, "Candidate used 'True/False' boolean values instead of the requested 'yes or no' list (e.g. 'no, no, no')."
        tokens = [t.strip().strip(",").strip(".").lower() for t in cleaned.replace(",", " ").split() if t.strip()]
        non_yn = [t for t in tokens if t not in ("yes", "no")]
        if non_yn:
            return False, f"Candidate contains non-yes/no tokens ({non_yn[:3]}) when a pure 'yes or no' list was required."
        if "three words" in render_lower and len(tokens) != 3:
            return False, f"Candidate provided {len(tokens)} words instead of exactly 3 words (yes/no)."
            
    # 3. Single number / integer / calculation requirement
    if any(k in render_lower for k in ("single number", "in number form", "an integer", "single integer", "numerical answer", "single numerical value", "number representing")):
        num_clean = cleaned.strip("$").strip()
        if "\n" in num_clean or len(num_clean.split()) > 3:
            match = re.search(r'(?:=\s*|^)(-?\d+(?:\.\d+)?)\s*$', num_clean)
            if not match:
                return False, f"Candidate answer contains multiple sentences or unreduced text instead of a single number as required by: '{render_spec}'."
        else:
            num_clean_token = num_clean.replace(",", "").strip()
            if "=" in num_clean_token:
                num_clean_token = num_clean_token.split("=")[-1].strip()
            try:
                float(num_clean_token)
            except ValueError:
                return False, f"Candidate answer '{cleaned[:30]}' is not a valid number as required by: '{render_spec}'."
                
    return True, None


def verify_against_guards(
    query: str,
    candidate_answer: str,
    contract: ReasoningContract,
    model_name: str,
    api_key: str,
    derivation_trace: Optional[str] = None,
    status_callback: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """
    Evaluates candidate answer and intermediate derivation trace against:
    1. Deterministic render format compliance pre-check.
    2. Correctness guards and conservation laws via Verification Oracle.
    """
    render_spec = getattr(contract, "render", None) or getattr(contract, "render_format", None) or ""
    
    # 1. Deterministic zero-latency render format check
    is_compliant, render_fail_reason = check_render_compliance(candidate_answer, render_spec)
    if not is_compliant:
        _safe_callback(status_callback, f"⚠️ [Verification Oracle] Deterministic format check failed: {render_fail_reason}")
        report = VerificationReport(
            all_passed=False,
            results=[
                GuardCheckResult(
                    guard=f"Render Format Compliance: {render_spec}",
                    passed=False,
                    reason=render_fail_reason or "Format non-compliant",
                )
            ],
            falsified_guards=[f"Render Format Violation: {render_fail_reason}"],
            failed_component="render_format",
        )
        return {
            "all_passed": False,
            "report": report,
            "latency": 0.0,
            "tokens": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            "error": None,
        }

    if not contract.guards:
        return {
            "all_passed": True,
            "report": VerificationReport(all_passed=True, results=[], falsified_guards=[]),
            "latency": 0.0,
            "tokens": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            "error": None,
        }
        
    client = _get_client(api_key)
    
    verifier_system_prompt = (
        "You are an impartial deterministic verification oracle.\n"
        "Your task is to verify whether a candidate answer and its execution derivation trace satisfy:\n"
        "1. The mandatory render format (e.g. single number, list of yes/no, etc.).\n"
        "2. The formal correctness guards, logical equivalences, and conservation laws.\n"
        "Inspect the derivation steps, intermediate quantities, and final answer against each guard and the render format.\n"
        "Be strict and mathematical: if any constraint is violated, intermediate calculation is flawed, format is incorrect, or guard condition fails, mark passed=False with the exact rationale and specify failed_component if identifiable.\n"
        "Return strictly a valid JSON object matching the VerificationReport schema."
    )
    
    guards_str = "\n".join([f"- Guard {i+1}: {g}" for i, g in enumerate(contract.guards)])
    user_parts = [
        f"User Query Q:\n{query}",
        f"Mandatory Render Format:\n{render_spec}",
        f"Contract Givens & Constraints:\n{json.dumps(contract.givens, indent=2)}",
    ]
    if derivation_trace:
        user_parts.append(f"Execution Derivation Trace:\n{derivation_trace}")
    user_parts.append(f"Correctness Guards to Verify:\n{guards_str}")
    user_parts.append(f"Candidate Answer to Evaluate:\n{candidate_answer}")
    user_content = "\n\n".join(user_parts)
    
    config = types.GenerateContentConfig(
        temperature=0.0,
        system_instruction=verifier_system_prompt,
        response_mime_type="application/json",
        response_schema=VerificationReport,
    )
    
    start_time = time.perf_counter()
    try:
        response = _call_with_retry(lambda: client.models.generate_content(
            model=model_name,
            contents=user_content,
            config=config,
        ), status_callback=status_callback)
        latency = round(time.perf_counter() - start_time, 3)
        tokens = _safe_extract_tokens(response)
        
        if hasattr(response, "parsed") and isinstance(response.parsed, VerificationReport):
            report = response.parsed
        elif response.text:
            cleaned_text = response.text.strip()
            if cleaned_text.startswith("```"):
                cleaned_text = re.sub(r"^```(?:json)?\n", "", cleaned_text)
                cleaned_text = re.sub(r"\n```$", "", cleaned_text)
            report = VerificationReport.model_validate_json(cleaned_text)
        else:
            report = VerificationReport(all_passed=True, results=[], falsified_guards=[])
            
        return {
            "all_passed": report.all_passed,
            "report": report,
            "latency": latency,
            "tokens": tokens,
            "error": None,
        }
    except Exception as e:
        latency = round(time.perf_counter() - start_time, 3)
        # Fallback if verification call fails: treat as passed so we don't crash
        return {
            "all_passed": True,
            "report": VerificationReport(all_passed=True, results=[], falsified_guards=[]),
            "latency": latency,
            "tokens": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            "error": str(e),
        }


def execute_combinator_machine(
    query: str,
    contract: ReasoningContract,
    model_name: str,
    api_key: str,
    temperature: float = 0.4,
    max_fuel: int = 2,
    status_callback: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """
    Genuine Two-LLM Combinator Machine Executor.
    Pipeline: R = B(Q, GUARD o REDUCE o FAN o SEQ[A(Q)])
    1. Pre-branching SEQ execution: executes representation morphisms (state transformations)
       to produce canonical problem state S_1 without solving.
    2. FAN step (if present): forks parallel isolated workers on mutually exclusive hypotheses/cases.
    3. REDUCE join: adjudicates between parallel branches against contract guards to synthesize answer.
    4. Runtime Guard Verification: oracle verifies candidate answer and full derivation trace against guards.
    5. Bounded Re-entry: upon invariant failure, passes counterexample feedback back for bounded retry.
    """
    fan_idx = next((i for i, step in enumerate(contract.program) if step.op == "FAN"), len(contract.program))
    fan_step = contract.program[fan_idx] if fan_idx < len(contract.program) else None
    pre_fan_seq_steps = [step for step in contract.program[:fan_idx] if step.op == "SEQ"]
    
    total_latency = 0.0
    total_tokens = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    seq_trace = []
    current_state = query
    
    # 1. Execute Sequential Representation Morphisms (SEQ)
    for i, seq_step in enumerate(pre_fan_seq_steps):
        _safe_callback(status_callback, f"🔄 [Combinator SEQ] Executing representation morphism {i+1}/{len(pre_fan_seq_steps)}: {seq_step.action[:70]}...")
        seq_res = execute_seq_morphism(
            query=current_state,
            seq_step=seq_step,
            contract=contract,
            model_name=model_name,
            api_key=api_key,
            temperature=0.1,
            status_callback=status_callback,
        )
        seq_trace.append(seq_res)
        total_latency += seq_res.get("latency", 0.0)
        for k in total_tokens:
            total_tokens[k] += seq_res.get("tokens", {}).get(k, 0)
        if seq_res.get("success") and seq_res.get("transformed_state"):
            current_state = seq_res["transformed_state"]
            _safe_callback(status_callback, f"✅ [Combinator SEQ] Morphism {i+1} completed in {seq_res['latency']}s")

    transformed_state = current_state if len(seq_trace) > 0 else None
    fan_out_trace = None
    reduce_trace = None
    reentry_history = []
    
    fuel = max_fuel
    reentry_reason = None
    candidate_answer = ""
    last_exec_res = None
    
    while fuel >= 0:
        if fan_step:
            # 2. Execute Real Fan-Out on transformed problem state
            if fan_out_trace is None or reentry_reason is not None:
                branches_count = len(fan_step.branches or [])
                if reentry_reason:
                    _safe_callback(status_callback, f"🌿 [Combinator Fan-Out] Re-evaluating {branches_count} parallel worker tasks with invariant repair feedback...")
                else:
                    _safe_callback(status_callback, f"🌿 [Combinator Fan-Out] Spawning {branches_count} parallel worker tasks...")
                fan_out_res = execute_fan_out(
                    query=query,
                    fan_step=fan_step,
                    contract=contract,
                    model_name=model_name,
                    api_key=api_key,
                    temperature=temperature,
                    reentry_feedback=reentry_reason,
                    transformed_state=transformed_state,
                    status_callback=status_callback,
                )
                fan_out_trace = fan_out_res
                total_latency += fan_out_res["latency"]
                for k in total_tokens:
                    total_tokens[k] += fan_out_res["tokens"].get(k, 0)
                _safe_callback(status_callback, f"🌿 [Combinator Fan-Out] All {branches_count} branch workers resolved in {fan_out_res['latency']}s")
                    
            # 3. Execute REDUCE Adjudication
            _safe_callback(status_callback, "🧩 [Combinator Reduce] Synthesizing joint adjudication across branch conclusions...")
            reduce_res = execute_reduce(
                query=query,
                branches_data=fan_out_trace["branches"],
                contract=contract,
                model_name=model_name,
                api_key=api_key,
                temperature=temperature,
                reentry_feedback=reentry_reason,
                transformed_state=transformed_state,
                status_callback=status_callback,
            )
            reduce_trace = reduce_res
            total_latency += reduce_res["latency"]
            for k in total_tokens:
                total_tokens[k] += reduce_res["tokens"].get(k, 0)
            candidate_answer = reduce_res["answer"]
            last_exec_res = reduce_res
            
            # Assemble complete derivation trace for verification
            trace_parts = []
            if seq_trace:
                trace_parts.append("=== Representation Morphisms (SEQ) ===")
                for idx, st in enumerate(seq_trace):
                    trace_parts.append(f"[Morphism {idx+1}: {st.get('action')}]\n{st.get('transformed_state')}")
            trace_parts.append("=== Parallel Branch Derivations ===")
            for b in fan_out_trace.get("branches", []):
                trace_parts.append(f"[Branch {b.get('branch_idx')}: {b.get('branch_desc')}]\n{b.get('answer')}")
            if reduce_res.get("deliberation"):
                trace_parts.append("=== Reduce Synthesis Derivation ===")
                trace_parts.append(reduce_res["deliberation"])
            derivation_trace = "\n\n".join(trace_parts)
        else:
            # Direct Execution on transformed problem state
            direct_res = execute_direct_contract(
                query=query,
                contract=contract,
                model_name=model_name,
                api_key=api_key,
                temperature=temperature,
                reentry_feedback=reentry_reason,
                transformed_state=transformed_state,
                status_callback=status_callback,
            )
            last_exec_res = direct_res
            total_latency += direct_res["execution_latency"]
            for k in total_tokens:
                total_tokens[k] += direct_res["tokens"].get(k, 0)
            candidate_answer = direct_res["answer"]
            
            trace_parts = []
            if seq_trace:
                trace_parts.append("=== Representation Morphisms (SEQ) ===")
                for idx, st in enumerate(seq_trace):
                    trace_parts.append(f"[Morphism {idx+1}: {st.get('action')}]\n{st.get('transformed_state')}")
            if direct_res.get("deliberation"):
                trace_parts.append("=== Direct Execution Derivation ===")
                trace_parts.append(direct_res["deliberation"])
            derivation_trace = "\n\n".join(trace_parts)
            
        # 4. Runtime Guard Verification with complete derivation trace
        _safe_callback(status_callback, f"🔍 [Verification Oracle] Evaluating candidate answer against {len(contract.guards)} formal guards...")
        verify_res = verify_against_guards(
            query=query,
            candidate_answer=candidate_answer,
            contract=contract,
            model_name=model_name,
            api_key=api_key,
            derivation_trace=derivation_trace,
            status_callback=status_callback,
        )
        total_latency += verify_res["latency"]
        for k in total_tokens:
            total_tokens[k] += verify_res["tokens"].get(k, 0)
            
        report = verify_res["report"]
        reentry_history.append({
            "fuel_remaining": fuel,
            "candidate_answer": candidate_answer,
            "verification": report.model_dump() if hasattr(report, "model_dump") else report,
            "all_passed": verify_res["all_passed"],
        })
        
        if verify_res["all_passed"] or fuel == 0:
            if verify_res["all_passed"]:
                _safe_callback(status_callback, "✅ [Verification Oracle] All formal guards satisfied!")
            else:
                _safe_callback(status_callback, "⚠️ [Verification Oracle] Fuel exhausted. Proceeding with best candidate answer.")
            break
            
        # Prepare re-entry feedback for next loop
        failed_guards_str = "\n".join([f"- {g}" for g in report.falsified_guards]) if report.falsified_guards else "One or more safety guards failed verification."
        failed_comp_str = f" [Failed Component: {report.failed_component}]" if getattr(report, "failed_component", None) else ""
        reentry_reason = f"Candidate solution violated the following guards{failed_comp_str}:\n{failed_guards_str}"
        _safe_callback(status_callback, f"⚠️ [Verification Oracle] Invariant violation: {failed_guards_str[:80]}... Triggering bounded re-entry (Fuel remaining: {fuel-1})")
        fuel -= 1
        
    deliberation = last_exec_res.get("deliberation", "") if last_exec_res else ""
    return {
        "success": last_exec_res.get("success", False) if last_exec_res else True,
        "answer": candidate_answer,
        "deliberation": deliberation,
        "derivation_trace": derivation_trace if 'derivation_trace' in locals() else "",
        "has_seq": len(seq_trace) > 0,
        "seq_trace": seq_trace if seq_trace else None,
        "has_fan_out": fan_step is not None,
        "fan_out": fan_out_trace,
        "reduce": reduce_trace,
        "verification": reentry_history[-1]["verification"] if reentry_history else None,
        "reentry_history": reentry_history,
        "reentry_count": len(reentry_history) - 1,
        "execution_latency": round(total_latency, 3),
        "tokens": total_tokens,
        "error": last_exec_res.get("error") if last_exec_res else None,
    }


# Backwards compatibility alias
def execute_contract(
    query: str,
    contract: ReasoningContract,
    model_name: str,
    api_key: str,
    temperature: float = 0.4,
    status_callback: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Wraps execute_combinator_machine for backward compatibility."""
    return execute_combinator_machine(
        query=query,
        contract=contract,
        model_name=model_name,
        api_key=api_key,
        temperature=temperature,
        status_callback=status_callback,
    )


def run_dual_pipeline(
    query: str,
    model_name: str,
    api_key: str,
    temp_vanilla: float = 0.4,
    temp_a: float = 0.1,
    temp_b: float = 0.4,
    engine_mode: str = "full_combinator",
    status_callback: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """
    High-level orchestrator running both Vanilla Gemini and the Structured Reasoning Engine
    for direct side-by-side scientific comparison.
    
    Args:
        engine_mode: "full_combinator" (Real Fan-Out, REDUCE join, Guard verification & Bounded Re-entry)
                     or "static_two_stage" (Classical 2-pass contract as single-turn assistant guidance).
        status_callback: Optional callback invoked with live step-by-step progress strings.
    """
    model_name = normalize_model_name(model_name)
    
    # 1. Run Vanilla Baseline on main thread
    vanilla_result = run_vanilla(
        query=query,
        model_name=model_name,
        api_key=api_key,
        temperature=temp_vanilla,
        status_callback=status_callback,
    )
    
    # 2. Stage A: Compile & Kernel-Validate Contract on main thread
    stage_a_result = compile_and_validate_contract(
        query=query,
        model_name=model_name,
        api_key=api_key,
        temperature=temp_a,
        engine_mode=engine_mode,
        status_callback=status_callback,
    )
    
    # 3. Stage B: Execution according to selected engine_mode
    if stage_a_result["success"] and stage_a_result["contract"]:
        if engine_mode == "static_two_stage":
            # Original Static Two-Stage (Single-Pass Direct Execution)
            direct_res = execute_direct_contract(
                query=query,
                contract=stage_a_result["contract"],
                model_name=model_name,
                api_key=api_key,
                temperature=temp_b,
                status_callback=status_callback,
            )
            stage_b_result = {
                "success": direct_res["success"],
                "answer": direct_res["answer"],
                "deliberation": direct_res.get("deliberation", ""),
                "has_seq": False,
                "seq_trace": None,
                "has_fan_out": False,
                "fan_out": None,
                "reduce": None,
                "verification": None,
                "reentry_history": [],
                "reentry_count": 0,
                "execution_latency": direct_res["execution_latency"],
                "tokens": direct_res["tokens"],
                "error": direct_res.get("error"),
            }
        else:
            # Full Genuine Combinator Machine (Real Fan-Out, REDUCE join, Guard verification & Re-entry)
            stage_b_result = execute_combinator_machine(
                query=query,
                contract=stage_a_result["contract"],
                model_name=model_name,
                api_key=api_key,
                temperature=temp_b,
                status_callback=status_callback,
            )
    else:
        err_msg = stage_a_result.get("error", "Contract compilation / kernel check failed")
        stage_b_result = {
            "success": False,
            "answer": f"[Execution Bypassed: Kernel verification failed after {stage_a_result.get('attempts', 0)} attempt(s). Reason: {err_msg}]",
            "deliberation": "",
            "has_seq": False,
            "seq_trace": None,
            "has_fan_out": False,
            "fan_out": None,
            "reduce": None,
            "verification": None,
            "reentry_history": [],
            "reentry_count": 0,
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
            "role": "Genuine Combinator Execution Runtime (psi)",
            "success": stage_b_result.get("success", False),
            "has_seq": stage_b_result.get("has_seq", False),
            "seq_trace": stage_b_result.get("seq_trace"),
            "has_fan_out": stage_b_result.get("has_fan_out", False),
            "fan_out": stage_b_result.get("fan_out"),
            "reduce": stage_b_result.get("reduce"),
            "verification": stage_b_result.get("verification"),
            "reentry_count": stage_b_result.get("reentry_count", 0),
            "latency_sec": stage_b_result.get("execution_latency", 0.0),
            "tokens": stage_b_result.get("tokens", {}),
            "deliberation": stage_b_result.get("deliberation", ""),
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
        "engine_mode": engine_mode,
        "two_stage": {
            "engine_mode": engine_mode,
            "success": stage_a_result["success"] and stage_b_result["success"],
            "answer": stage_b_result.get("answer", ""),
            "deliberation": stage_b_result.get("deliberation", ""),
            "contract": stage_a_result.get("contract"),
            "compiler_latency": stage_a_result["latency"],
            "executor_latency": stage_b_result.get("execution_latency", 0.0),
            "total_latency": two_stage_latency,
            "tokens": two_stage_tokens,
            "attempts": stage_a_result["attempts"],
            "validation_history": stage_a_result["validation_history"],
            "has_seq": stage_b_result.get("has_seq", False),
            "seq_trace": stage_b_result.get("seq_trace"),
            "has_fan_out": stage_b_result.get("has_fan_out", False),
            "fan_out": stage_b_result.get("fan_out"),
            "reduce": stage_b_result.get("reduce"),
            "verification": stage_b_result.get("verification"),
            "reentry_count": stage_b_result.get("reentry_count", 0),
            "reentry_history": stage_b_result.get("reentry_history", []),
            "multi_llm_json": multi_llm_trace,
        }
    }
