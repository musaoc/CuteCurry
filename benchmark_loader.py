"""
benchmark_loader.py - Ingestion, Formatting, and Cumulative Evaluation for Standard Benchmarks

Supports:
1. ARC-Challenge (AI2 Reasoning Challenge) via Hugging Face API
2. BIG-Bench Hard (BBH) tasks from official BIG-Bench repository
3. Robust multiple-choice answer extraction and exact-match evaluation
4. Local disk caching and persistent Pandas accumulator for Gemini Free Tier batching
"""

import os
import re
import json
import time
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import requests
import pandas as pd

CACHE_DIR = Path("data/benchmarks")
RESULTS_CSV = CACHE_DIR / "eval_results.csv"

BBH_TASKS = {
    "logical_deduction_three_objects": {
        "title": "BBH: Logical Deduction (3 Objects)",
        "description": "Deduce spatial/relative positions of 3 objects from consistent logical statements.",
        "url": "https://raw.githubusercontent.com/suzgunmirac/BIG-bench-Hard/main/bbh/logical_deduction_three_objects.json"
    },
    "date_understanding": {
        "title": "BBH: Date Understanding",
        "description": "Infer current or future dates from relative temporal expressions and calendar math.",
        "url": "https://raw.githubusercontent.com/suzgunmirac/BIG-bench-Hard/main/bbh/date_understanding.json"
    },
    "boolean_expressions": {
        "title": "BBH: Boolean Expressions",
        "description": "Evaluate complex nested boolean logic (True/False with NOT, AND, OR).",
        "url": "https://raw.githubusercontent.com/suzgunmirac/BIG-bench-Hard/main/bbh/boolean_expressions.json"
    },
    "tracking_shuffled_objects_three_objects": {
        "title": "BBH: Tracking Shuffled Objects",
        "description": "Track object possession across sequential pairwise swaps.",
        "url": "https://raw.githubusercontent.com/suzgunmirac/BIG-bench-Hard/main/bbh/tracking_shuffled_objects_three_objects.json"
    },
    "formal_fallacies": {
        "title": "BBH: Formal Fallacies",
        "description": "Distinguish deductively valid arguments from formal deductive fallacies.",
        "url": "https://raw.githubusercontent.com/suzgunmirac/BIG-bench-Hard/main/bbh/formal_fallacies.json"
    }
}


def _ensure_cache_dir():
    """Ensure data/benchmarks directory exists."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)


def fetch_arc_challenge(limit: int = 50, offset: int = 0) -> List[Dict[str, Any]]:
    """
    Fetches real ARC-Challenge questions from HuggingFace dataset server API
    and formats them into standardized problem dictionaries. Caches locally.
    """
    _ensure_cache_dir()
    cache_file = CACHE_DIR / f"arc_challenge_{offset}_{limit}.json"
    
    if cache_file.exists():
        try:
            with open(cache_file, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
            
    url = f"https://datasets-server.huggingface.co/rows?dataset=allenai%2Fai2_arc&config=ARC-Challenge&split=test&offset={offset}&limit={limit}"
    response = requests.get(url, timeout=15)
    response.raise_for_status()
    data = response.json()
    
    problems = []
    for item in data.get("rows", []):
        row = item.get("row", {})
        q_id = row.get("id", f"arc_{len(problems)}")
        question = row.get("question", "")
        choices = row.get("choices", {})
        labels = choices.get("label", [])
        texts = choices.get("text", [])
        answer_key = row.get("answerKey", "").strip().upper()
        
        # Format options
        options_formatted = []
        for lbl, txt in zip(labels, texts):
            options_formatted.append(f"{lbl}: {txt}")
            
        formatted_query = (
            f"Question: {question}\n\n"
            f"Options:\n" + "\n".join(options_formatted) + "\n\n"
            f"Answer with the single correct option letter ({', '.join(labels)})."
        )
        
        problems.append({
            "id": q_id,
            "benchmark": "ARC-Challenge",
            "title": f"ARC Question #{q_id}",
            "question_text": question,
            "query": formatted_query,
            "options": dict(zip(labels, texts)),
            "valid_choices": labels,
            "ground_truth": answer_key,
        })
        
    # Write to local cache
    try:
        with open(cache_file, "w", encoding="utf-8") as f:
            json.dump(problems, f, indent=2)
    except Exception:
        pass
        
    return problems


def fetch_bbh_task(task_key: str = "logical_deduction_three_objects", limit: int = 50, offset: int = 0) -> List[Dict[str, Any]]:
    """
    Fetches official BIG-Bench Hard task items from the official GitHub repository.
    Caches the entire task locally.
    """
    _ensure_cache_dir()
    if task_key not in BBH_TASKS:
        raise ValueError(f"Unknown BBH task '{task_key}'. Available: {list(BBH_TASKS.keys())}")
        
    task_info = BBH_TASKS[task_key]
    cache_file = CACHE_DIR / f"bbh_{task_key}.json"
    
    raw_examples = []
    if cache_file.exists():
        try:
            with open(cache_file, "r", encoding="utf-8") as f:
                raw_examples = json.load(f)
        except Exception:
            raw_examples = []
            
    if not raw_examples:
        response = requests.get(task_info["url"], timeout=15)
        response.raise_for_status()
        data = response.json()
        raw_examples = data.get("examples", [])
        try:
            with open(cache_file, "w", encoding="utf-8") as f:
                json.dump(raw_examples, f, indent=2)
        except Exception:
            pass
            
    # Slice batch by offset and limit
    selected_slice = raw_examples[offset : offset + limit]
    problems = []
    
    for idx, item in enumerate(selected_slice):
        prob_id = f"{task_key}_{offset + idx}"
        inp = item.get("input", "")
        target = item.get("target", "").strip()
        
        # Extract ground truth clean choice
        gt_choice = target
        if target.startswith("(") and target.endswith(")"):
            gt_choice = target[1:-1].strip()
            
        formatted_query = (
            f"{inp}\n\n"
            f"Provide the exact correct option or answer directly."
        )
        
        # Deduce possible choice letters if options are listed
        valid_choices = re.findall(r"\(([A-Z])\)", inp)
        if not valid_choices:
            valid_choices = ["True", "False", "valid", "invalid"]
            
        problems.append({
            "id": prob_id,
            "benchmark": task_info["title"],
            "title": f"{task_info['title']} #{offset + idx + 1}",
            "question_text": inp.split("\n")[0] if "\n" in inp else inp[:100],
            "query": formatted_query,
            "valid_choices": valid_choices,
            "ground_truth": gt_choice,
            "raw_target": target,
        })
        
    return problems


CUMULATIVE_COLUMNS = [
    "timestamp",
    "benchmark",
    "problem_id",
    "question",
    "ground_truth",
    "vanilla_status",
    "vanilla_choice",
    "vanilla_full_answer",
    "twostage_status",
    "twostage_choice",
    "stage_a_contract_json",
    "stage_b_full_answer",
    "kernel_status",
    "kernel_attempts",
    "compiler_steps",
    "vanilla_latency_sec",
    "twostage_latency_sec",
    "vanilla_total_tokens",
    "twostage_total_tokens",
    "vanilla_error",
    "twostage_error",
]


def extract_choice(
    model_text: str,
    valid_choices: Optional[List[str]] = None,
    options: Optional[Dict[str, str]] = None,
) -> Optional[str]:
    """
    Extracts the multiple choice letter (A-J) or target word (True/False/valid/invalid)
    from free-form model output. Also matches against option text if the model reproduced
    the answer text without explicitly stating the letter.
    """
    if not model_text or not model_text.strip():
        return None
        
    text = model_text.strip()
    
    # 1. Check for boolean or keyword answers first if applicable
    if valid_choices and any(v.lower() in ["true", "false", "valid", "invalid"] for v in valid_choices):
        for kw in ["valid", "invalid", "true", "false"]:
            match = re.findall(rf"\b{kw}\b", text, re.IGNORECASE)
            if match:
                return match[-1].lower().capitalize()
                
    # 2. Regex patterns for explicit choice letters (A-J)
    patterns = [
        r"(?:the\s+correct\s+answer\s+is|answer\s+is|answer:?|option:?)\s*\(?([A-J])\)?",
        r"\\boxed\{([A-J])\}",
        r"\*\*([A-J])\*\*",
        r"^\s*\(?([A-J])\)?[\.\:\s]*$",
        r"option\s*\(?([A-J])\)?",
        r"\(([A-J])\)",
        r"\b([A-J])\b"
    ]
    
    clean_valid = [c.replace("(", "").replace(")", "").strip().upper() for c in valid_choices] if valid_choices else None
    
    for pat in patterns:
        matches = re.findall(pat, text, re.IGNORECASE)
        if matches:
            cand = matches[-1].upper()
            if clean_valid:
                if cand in clean_valid:
                    return cand
            else:
                return cand
                
    # 3. Fallback: match against option text if the model returned the text of an option
    if options:
        for opt_lbl, opt_txt in options.items():
            clean_txt = opt_txt.strip().rstrip('.').lower()
            if len(clean_txt) > 3 and clean_txt in text.lower():
                clean_lbl = opt_lbl.replace("(", "").replace(")", "").strip().upper()
                if not clean_valid or clean_lbl in clean_valid:
                    return clean_lbl
                    
    return None


def evaluate_prediction(
    model_text: str,
    ground_truth: str,
    valid_choices: Optional[List[str]] = None,
    options: Optional[Dict[str, str]] = None,
) -> Tuple[bool, str]:
    """
    Evaluates model prediction against ground truth.
    Returns (is_correct, extracted_choice_or_status).
    """
    if not model_text or not model_text.strip():
        return False, "Empty Response"
        
    extracted = extract_choice(model_text, valid_choices, options)
    clean_gt = ground_truth.replace("(", "").replace(")", "").strip()
    
    if not extracted:
        # Check if ground truth appears directly in text
        if clean_gt.lower() in model_text.lower():
            return True, clean_gt
        # Return truncated preview of unparsed text rather than bare 'Unparsed'
        preview = model_text.strip().replace("\n", " ")[:30]
        return False, f"Unparsed ('{preview}...')"
        
    is_correct = (extracted.strip().upper() == clean_gt.strip().upper())
    return is_correct, extracted


def load_cumulative_results() -> pd.DataFrame:
    """Loads existing cumulative evaluation results from disk CSV."""
    _ensure_cache_dir()
    if RESULTS_CSV.exists():
        try:
            df = pd.read_csv(RESULTS_CSV)
            # Map legacy columns if present
            if "vanilla_raw" in df.columns and "vanilla_full_answer" not in df.columns:
                df["vanilla_full_answer"] = df["vanilla_raw"]
            if "twostage_raw" in df.columns and "stage_b_full_answer" not in df.columns:
                df["stage_b_full_answer"] = df["twostage_raw"]
            if "question_preview" in df.columns and "question" not in df.columns:
                df["question"] = df["question_preview"]
            if "vanilla_correct" in df.columns and "vanilla_status" not in df.columns:
                df["vanilla_status"] = df["vanilla_correct"].apply(lambda c: "PASS" if c else "FAIL")
            if "twostage_correct" in df.columns and "twostage_status" not in df.columns:
                df["twostage_status"] = df["twostage_correct"].apply(lambda c: "PASS" if c else "FAIL")
                
            # Ensure all standard columns are present
            for col in CUMULATIVE_COLUMNS:
                if col not in df.columns:
                    df[col] = None
            return df
        except Exception:
            pass
    return pd.DataFrame(columns=CUMULATIVE_COLUMNS)


def save_cumulative_results(df: pd.DataFrame):
    """Saves cumulative results DataFrame to disk CSV."""
    _ensure_cache_dir()
    df.to_csv(RESULTS_CSV, index=False)


def clear_cumulative_results():
    """Clears the cumulative CSV file."""
    if RESULTS_CSV.exists():
        RESULTS_CSV.unlink()

