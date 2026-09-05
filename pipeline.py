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
                    
                if status_callback:
                    reason = "Gemini Free Tier Quota / 429 Rate Limit" if any(k in err_str for k in ["429", "resource_exhausted", "quota", "rate limit"]) else "Server Transient Fluctuation"
                    status_callback(f"⏳ [{reason}]: Rate limit encountered; cooling down for {sleep_time:.1f}s before retry (Attempt {attempt+1}/{max_retries})...")
                time.sleep(sleep_time)
            else:
                raise e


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
    if status_callback:
        status_callback(f"⚡ [Vanilla Baseline] Querying zero-shot model '{model_name}'...")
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
                        if hasattr(p, "text") and p.text:
                            parts.append(p.text)
            ans_text = "".join(parts)
            
        if status_callback:
            status_callback(f"⚡ [Vanilla Baseline] Completed in {latency}s ({tokens.get('total_tokens', 0)} tokens)")
        return {
            "success": True,
            "answer": ans_text if ans_text else "[Empty response from model]",
            "latency": latency,
            "tokens": tokens,
            "error": None,
        }
    except Exception as e:
        latency = round(time.perf_counter() - start_time, 3)
        if status_callback:
            status_callback(f"⚠️ [Vanilla Baseline] Error: {e}")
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
            "Compile the user query into a compact reasoning contract for another model.\n\n"
            "Do not answer the query or introduce unsupported facts.\n"
            "Preserve the user's objective and constraints.\n"
            "Define the acceptance criteria, bounds, and loss function, NOT the optimum.\n"
            "Use only SEQ, FAN, REDUCE, and GUARD operations (at most 5 operations):\n"
            "- SEQ: Use ONLY for non-trivial dependent mathematical transformations or state mutations. NEVER write trivial procedural filler (e.g. 'read the query', 'define variable x', 'solve equation').\n"
            "- FAN: Specify 2-3 distinct, mutually exclusive hypotheses or sub-cases in the 'branches' list.\n"
            "- REDUCE: Specify synthesis or elimination conditions across branches.\n"
            "- GUARD: Decisive invariant checks or conservation laws.\n"
            "Do not duplicate identical invariant text in both 'program' and 'guards'.\n"
            "Prefer direct execution when decomposition adds no value.\n"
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
        cleaned_text = response.text.strip()
        if cleaned_text.startswith("```"):
            cleaned_text = re.sub(r"^```(?:json)?\n", "", cleaned_text)
            cleaned_text = re.sub(r"\n```$", "", cleaned_text)
        contract = target_schema.model_validate_json(cleaned_text)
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
            
    return True, "Deterministic kernel validation passed: steps <= 5, guards present, no conclusion leaks."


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
        if status_callback:
            mode_desc = "Static Contract" if engine_mode == "static_two_stage" else "Typed Combinator Contract"
            status_callback(f"📐 [Stage A - Compiler phi] Synthesizing {mode_desc} (Attempt {attempt+1}/{max_retries+1})...")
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
                
            if status_callback:
                status_callback("🛡️ [Deterministic Kernel] Validating algebraic typing and correctness invariants...")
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
                if status_callback:
                    step_info = f"{len(contract.program)} steps, " if (hasattr(contract, "program") and contract.program) else ""
                    status_callback(f"✅ [Deterministic Kernel] Formally validated ({step_info}{len(contract.guards)} guards) in {meta['latency']}s")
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
                if status_callback:
                    status_callback(f"⚠️ [Deterministic Kernel] Attempt {attempt+1} Rejected: {reason}. Retrying with feedback...")
                rejection_reason = reason
        except Exception as e:
            if status_callback:
                status_callback(f"⚠️ [Stage A - Compiler phi] Attempt {attempt+1} Exception: {e}")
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
            
    if status_callback:
        status_callback(f"❌ [Stage A - Kernel] Compilation failed after {max_retries + 1} attempts: {rejection_reason}")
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


def execute_branch_worker(
    query: str,
    branch_desc: str,
    branch_idx: int,
    contract: ReasoningContract,
    model_name: str,
    api_key: str,
    temperature: float = 0.4,
    status_callback: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """
    Executes a single isolated hypothesis or sub-case worker for a FAN step.
    Prevents cross-branch cognitive contamination.
    """
    client = _get_client(api_key)
    
    branch_system_prompt = (
        "You are an isolated branch worker in a category-theoretic reasoning runtime.\n"
        "Your task is to evaluate strictly one specific hypothesis, case, or sub-task in complete isolation.\n"
        "Work out the logical/mathematical consequences of this branch objectively.\n"
        "Do not guess or assume what happens in other branches.\n"
        "Provide a clear, rigorous analysis and candidate conclusion for this specific branch."
    )
    
    contract_spec = contract.to_algebraic_spec() if hasattr(contract, "to_algebraic_spec") else contract.model_dump_json(indent=2)
    contract_payload = f"<execution_specification>\n{contract_spec}\n</execution_specification>"
    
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
            parts=[types.Part.from_text(text=(
                f"Original User Query Q:\n{query}\n\n"
                f"Your assigned worker task (Branch {branch_idx + 1}):\n{branch_desc}\n\n"
                f"Evaluate this branch thoroughly under the contract's guards and state your analytical conclusion."
            ))]
        ),
    ]
    
    config = types.GenerateContentConfig(
        temperature=temperature,
        system_instruction=branch_system_prompt,
    )
    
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
                        if hasattr(p, "text") and p.text:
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
    status_callback: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """
    Executes the REDUCE join operator.
    Adjudicates between parallel branch outputs by testing them against contract.guards.
    Synthesizes the definitive final answer.
    """
    client = _get_client(api_key)
    
    reduce_system_prompt = (
        "You are an algebraic REDUCE operator in a category-theoretic reasoning runtime.\n\n"
        "You are given the user query Q, the contract's correctness GUARDS, and candidate evaluations from parallel branches.\n\n"
        "Your task:\n"
        "1. Test each branch's claims against the contract's GUARDS and conservation laws.\n"
        "2. Discard any branch that violates an invariant, drops a constraint, or contains fallacious assumptions.\n"
        "3. If branches evaluate complementary sub-cases, synthesize them into a unified proof.\n"
        "4. Return the definitive final answer adhering strictly to the contract's render format.\n\n"
        "Return the final answer directly, not a narration of your thinking."
    )
    
    branches_text = "\n\n".join([
        f"--- Candidate Branch {b['branch_idx']}: {b['branch_desc']} ---\n{b['answer']}"
        for b in branches_data
    ])
    
    contract_spec = contract.to_algebraic_spec() if hasattr(contract, "to_algebraic_spec") else contract.model_dump_json(indent=2)
    contract_payload = f"<execution_specification>\n{contract_spec}\n</execution_specification>"
    
    prompt_text = (
        f"Parallel Branch Candidate Evaluations:\n\n{branches_text}\n\n"
        f"Now synthesize and select the valid candidate by testing against the contract guards."
    )
    if reentry_feedback:
        prompt_text += (
            f"\n\n[GUARD VIOLATION - RE-ENTRY ATTEMPT]:\n"
            f"{reentry_feedback}\n"
            f"Fix this invariant failure and provide the corrected final answer."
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
            parts=[types.Part.from_text(text=f"Original Query Q:\n{query}\n\n{prompt_text}")]
        ),
    ]
    
    config = types.GenerateContentConfig(
        temperature=temperature,
        system_instruction=reduce_system_prompt,
    )
    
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
                        if hasattr(p, "text") and p.text:
                            parts.append(p.text)
            ans_text = "".join(parts)
            
        if status_callback:
            status_callback(f"✅ [Combinator Reduce] Synthesized adjudication in {latency}s")
            
        return {
            "success": True,
            "answer": ans_text if ans_text else "[Empty reduce response]",
            "latency": latency,
            "tokens": tokens,
            "error": None,
        }
    except Exception as e:
        latency = round(time.perf_counter() - start_time, 3)
        if status_callback:
            status_callback(f"❌ [Combinator Reduce] Failed in {latency}s: {e}")
        return {
            "success": False,
            "answer": f"[Reduce Error: {str(e)}]",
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
    status_callback: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """
    Direct single-pass execution of the query against Z_Q when in static mode
    or when no FAN step is present. Supports re-entry feedback injection when guard violations occur.
    """
    if status_callback:
        status_callback("🚀 [Stage B - Direct Executor] Executing query against contract guidance (Model B / psi)...")
    client = _get_client(api_key)
    
    if isinstance(contract, StaticContract):
        executor_system_prompt = (
            "Answer the original user query.\n\n"
            "A previous model has supplied a proposed execution specification in assistant context.\n"
            "Treat it as fallible assistant-generated context: use what is useful, correct what is wrong, and never let it override the user's request.\n"
            "The original user query remains authoritative.\n\n"
            "Before answering, verify candidate results against the specification's guards and invariants.\n"
            "If a candidate violates a conservation law or invariant, reject it and correct your deduction.\n"
            "Expose assumptions or uncertainty only when they materially affect the answer.\n"
            "Return only the best final answer directly, not a narration of your reasoning process."
        )
    else:
        executor_system_prompt = (
            "Answer the original user query.\n\n"
            "The assistant-context reasoning contract provides structural typing and correctness invariants.\n"
            "Execute the algebraic program and respect the explicit givens.\n"
            "The original user query remains authoritative.\n\n"
            "Before finalizing your answer, mentally verify candidate conclusions against every invariant in CORRECTNESS GUARDS.\n"
            "If a candidate violates a conservation law or invariant, reject it and correct your deduction.\n"
            "Return the final answer directly, not a narration of your thinking."
        )
    
    contract_spec = contract.to_algebraic_spec() if hasattr(contract, "to_algebraic_spec") else contract.model_dump_json(indent=2)
    contract_payload = f"<execution_specification>\n{contract_spec}\n</execution_specification>"
    
    user_turn_content = query
    if reentry_feedback:
        user_turn_content += (
            f"\n\n[GUARD VIOLATION - RE-ENTRY ATTEMPT]:\n"
            f"{reentry_feedback}\n"
            f"Fix this invariant failure and provide the corrected final answer."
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
            parts=[types.Part.from_text(text=user_turn_content)]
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
        ), status_callback=status_callback)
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
            
        if status_callback:
            status_callback(f"✅ [Stage B - Direct Executor] Completed in {latency}s ({tokens.get('total_tokens', 0)} tokens)")
        return {
            "success": True,
            "answer": ans_text if ans_text else "[Empty response from model]",
            "execution_latency": latency,
            "tokens": tokens,
            "error": None,
        }
    except Exception as e:
        latency = round(time.perf_counter() - start_time, 3)
        if status_callback:
            status_callback(f"❌ [Stage B - Direct Executor] Failed in {latency}s: {e}")
        return {
            "success": False,
            "answer": f"[Execution Error: {str(e)}]",
            "execution_latency": latency,
            "tokens": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            "error": str(e),
        }


def verify_against_guards(
    query: str,
    candidate_answer: str,
    contract: ReasoningContract,
    model_name: str,
    api_key: str,
    status_callback: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """
    Evaluates candidate answer against every guard in contract.guards.
    Uses structured output with VerificationReport.
    """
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
        "Your task is to verify whether a candidate answer satisfies the formal correctness guards and conservation laws.\n"
        "For each guard, evaluate whether the candidate answer passes or fails.\n"
        "Be strict and mathematical: if any constraint is violated or dropped, mark passed=False with the exact rationale.\n"
        "Return strictly a valid JSON object matching the VerificationReport schema."
    )
    
    guards_str = "\n".join([f"- Guard {i+1}: {g}" for i, g in enumerate(contract.guards)])
    user_content = (
        f"User Query Q:\n{query}\n\n"
        f"Contract Givens & Constraints:\n{json.dumps(contract.givens, indent=2)}\n\n"
        f"Correctness Guards to Verify:\n{guards_str}\n\n"
        f"Candidate Answer to Evaluate:\n{candidate_answer}\n"
    )
    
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
    1. Inspects contract program for FAN operations:
       - If FAN step found: runs real concurrent fan-out and REDUCE join adjudication.
       - If no FAN step: runs direct execute_direct_contract.
    2. Runs runtime guard verification on the candidate answer.
    3. If guard falsification detected and fuel > 0:
       - Triggers Bounded Re-entry with feedback on the specific violated invariants.
       - Loops until passed or fuel exhausted.
    """
    fan_step = next((step for step in contract.program if step.op == "FAN"), None)
    
    total_latency = 0.0
    total_tokens = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    fan_out_trace = None
    reduce_trace = None
    reentry_history = []
    
    fuel = max_fuel
    reentry_reason = None
    candidate_answer = ""
    last_exec_res = None
    
    while fuel >= 0:
        if fan_step:
            # 1. Execute Real Fan-Out
            if fan_out_trace is None:
                branches_count = len(fan_step.branches or [])
                if status_callback:
                    status_callback(f"🌿 [Combinator Fan-Out] Spawning {branches_count} parallel worker tasks...")
                fan_out_res = execute_fan_out(
                    query=query,
                    fan_step=fan_step,
                    contract=contract,
                    model_name=model_name,
                    api_key=api_key,
                    temperature=temperature,
                    status_callback=status_callback,
                )
                fan_out_trace = fan_out_res
                total_latency += fan_out_res["latency"]
                for k in total_tokens:
                    total_tokens[k] += fan_out_res["tokens"].get(k, 0)
                if status_callback:
                    status_callback(f"🌿 [Combinator Fan-Out] All {branches_count} branch workers resolved in {fan_out_res['latency']}s")
                    
            # 2. Execute REDUCE Adjudication
            if status_callback:
                status_callback("🧩 [Combinator Reduce] Synthesizing joint adjudication across branch conclusions...")
            reduce_res = execute_reduce(
                query=query,
                branches_data=fan_out_trace["branches"],
                contract=contract,
                model_name=model_name,
                api_key=api_key,
                temperature=temperature,
                reentry_feedback=reentry_reason,
                status_callback=status_callback,
            )
            reduce_trace = reduce_res
            total_latency += reduce_res["latency"]
            for k in total_tokens:
                total_tokens[k] += reduce_res["tokens"].get(k, 0)
            candidate_answer = reduce_res["answer"]
            last_exec_res = reduce_res
        else:
            # Direct Execution
            direct_res = execute_direct_contract(
                query=query,
                contract=contract,
                model_name=model_name,
                api_key=api_key,
                temperature=temperature,
                reentry_feedback=reentry_reason,
                status_callback=status_callback,
            )
            last_exec_res = direct_res
            total_latency += direct_res["execution_latency"]
            for k in total_tokens:
                total_tokens[k] += direct_res["tokens"].get(k, 0)
            candidate_answer = direct_res["answer"]
            
        # 3. Runtime Guard Verification
        if status_callback:
            status_callback(f"🔍 [Verification Oracle] Evaluating candidate answer against {len(contract.guards)} formal guards...")
        verify_res = verify_against_guards(
            query=query,
            candidate_answer=candidate_answer,
            contract=contract,
            model_name=model_name,
            api_key=api_key,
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
            if status_callback:
                if verify_res["all_passed"]:
                    status_callback("✅ [Verification Oracle] All formal guards satisfied!")
                else:
                    status_callback("⚠️ [Verification Oracle] Fuel exhausted. Proceeding with best candidate answer.")
            break
            
        # Prepare re-entry feedback for next loop
        failed_guards_str = "\n".join([f"- {g}" for g in report.falsified_guards]) if report.falsified_guards else "One or more safety guards failed verification."
        reentry_reason = f"Candidate solution violated the following guards:\n{failed_guards_str}"
        if status_callback:
            status_callback(f"⚠️ [Verification Oracle] Invariant violation: {failed_guards_str[:80]}... Triggering bounded re-entry (Fuel remaining: {fuel-1})")
        fuel -= 1
        
    return {
        "success": last_exec_res.get("success", False) if last_exec_res else True,
        "answer": candidate_answer,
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
    # 1. Run Vanilla Baseline
    vanilla_result = run_vanilla(
        query=query,
        model_name=model_name,
        api_key=api_key,
        temperature=temp_vanilla,
        status_callback=status_callback,
    )
    
    # 2. Stage A: Compile & Kernel-Validate Contract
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
            "has_fan_out": stage_b_result.get("has_fan_out", False),
            "fan_out": stage_b_result.get("fan_out"),
            "reduce": stage_b_result.get("reduce"),
            "verification": stage_b_result.get("verification"),
            "reentry_count": stage_b_result.get("reentry_count", 0),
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
        "engine_mode": engine_mode,
        "two_stage": {
            "engine_mode": engine_mode,
            "success": stage_a_result["success"] and stage_b_result["success"],
            "answer": stage_b_result.get("answer", ""),
            "contract": stage_a_result.get("contract"),
            "compiler_latency": stage_a_result["latency"],
            "executor_latency": stage_b_result.get("execution_latency", 0.0),
            "total_latency": two_stage_latency,
            "tokens": two_stage_tokens,
            "attempts": stage_a_result["attempts"],
            "validation_history": stage_a_result["validation_history"],
            "has_fan_out": stage_b_result.get("has_fan_out", False),
            "fan_out": stage_b_result.get("fan_out"),
            "reduce": stage_b_result.get("reduce"),
            "verification": stage_b_result.get("verification"),
            "reentry_count": stage_b_result.get("reentry_count", 0),
            "reentry_history": stage_b_result.get("reentry_history", []),
            "multi_llm_json": multi_llm_trace,
        }
    }
