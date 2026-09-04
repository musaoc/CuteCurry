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
    "dyck_languages": {
        "title": "BBH: Dyck Languages (Bracket Matching)",
        "description": "Parse and close nested sequences of brackets, testing pushdown-automaton grammar invariants.",
        "url": "https://raw.githubusercontent.com/suzgunmirac/BIG-bench-Hard/main/bbh/dyck_languages.json"
    },
    "tracking_shuffled_objects_three_objects": {
        "title": "BBH: Tracking Shuffled Objects (3 Objects)",
        "description": "Track object possession across sequential pairwise swaps (3 objects).",
        "url": "https://raw.githubusercontent.com/suzgunmirac/BIG-bench-Hard/main/bbh/tracking_shuffled_objects_three_objects.json"
    },
    "tracking_shuffled_objects_five_objects": {
        "title": "BBH: Tracking Shuffled Objects (5 Objects)",
        "description": "Track object possession across sequential pairwise swaps (5 objects).",
        "url": "https://raw.githubusercontent.com/suzgunmirac/BIG-bench-Hard/main/bbh/tracking_shuffled_objects_five_objects.json"
    },
    "tracking_shuffled_objects_seven_objects": {
        "title": "BBH: Tracking Shuffled Objects (7 Objects)",
        "description": "Track object possession across sequential pairwise swaps (7 objects).",
        "url": "https://raw.githubusercontent.com/suzgunmirac/BIG-bench-Hard/main/bbh/tracking_shuffled_objects_seven_objects.json"
    },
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
        if re.match(r"^\([A-Za-z0-9]\)$", target.strip()):
            gt_choice = target.strip()[1:-1].strip()
            
        if task_key == "dyck_languages":
            valid_choices = [target]
            formatted_query = (
                f"{inp}\n\n"
                f"Provide the exact closing sequence of brackets directly."
            )
        else:
            formatted_query = (
                f"{inp}\n\n"
                f"Provide the exact correct option or answer directly."
            )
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


def fetch_gsm_symbolic(limit: int = 50, offset: int = 0) -> List[Dict[str, Any]]:
    """
    Fetches official GSM-Symbolic questions (Apple ML Research) from Hugging Face
    and formats them with ground-truth target numbers.
    """
    _ensure_cache_dir()
    cache_file = CACHE_DIR / f"gsm_symbolic_{offset}_{limit}.json"
    
    if cache_file.exists():
        try:
            with open(cache_file, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
            
    url = f"https://datasets-server.huggingface.co/rows?dataset=apple%2FGSM-Symbolic&config=p1&split=test&offset={offset}&limit={limit}"
    response = requests.get(url, timeout=15)
    response.raise_for_status()
    data = response.json()
    
    problems = []
    for item in data.get("rows", []):
        row = item.get("row", {})
        q_id = f"gsm_symbolic_{row.get('id', len(problems))}"
        question = row.get("question", "")
        answer_raw = row.get("answer", "")
        
        # Extract numerical ground truth after ####
        gt_match = re.search(r"####\s*(-?[\d,]+(?:\.\d+)?)", answer_raw)
        gt = gt_match.group(1).replace(",", "").strip() if gt_match else ""
        
        formatted_query = (
            f"Question: {question}\n\n"
            f"Solve the math problem step by step, and provide the final numerical answer directly."
        )
        
        problems.append({
            "id": q_id,
            "benchmark": "GSM-Symbolic (Apple ML)",
            "title": f"GSM-Symbolic #{row.get('id', len(problems))}",
            "question_text": question,
            "query": formatted_query,
            "ground_truth": gt,
            "full_solution": answer_raw,
            "valid_choices": [],
        })
        
    try:
        with open(cache_file, "w", encoding="utf-8") as f:
            json.dump(problems, f, indent=2)
    except Exception:
        pass
        
    return problems


def fetch_gsm_noop(limit: int = 50, offset: int = 0) -> List[Dict[str, Any]]:
    """
    Fetches GSM-NoOp problems (GSM8K with injected distractor / No-Op clauses).
    Tests whether the model incorrectly incorporates irrelevant clauses into reasoning.
    """
    _ensure_cache_dir()
    cache_file = CACHE_DIR / "gsm_noop.json"
    
    raw_examples = []
    if cache_file.exists():
        try:
            with open(cache_file, "r", encoding="utf-8") as f:
                raw_examples = json.load(f)
        except Exception:
            raw_examples = []
            
    if not raw_examples:
        url = "https://huggingface.co/datasets/Experimental-Orange/gsm-noop-audited/raw/main/distractors/GSM_noop_100.jsonl"
        response = requests.get(url, timeout=20)
        response.raise_for_status()
        raw_examples = []
        for line in response.text.strip().split("\n"):
            if line.strip():
                try:
                    raw_examples.append(json.loads(line.strip()))
                except Exception:
                    pass
        try:
            with open(cache_file, "w", encoding="utf-8") as f:
                json.dump(raw_examples, f, indent=2)
        except Exception:
            pass
            
    selected_slice = raw_examples[offset : offset + limit]
    problems = []
    for idx, item in enumerate(selected_slice):
        q_id = f"gsm_noop_{offset + idx}"
        question = item.get("question", "")
        gold = item.get("gold_answer")
        if not gold:
            m = re.search(r"####\s*(-?[\d,]+(?:\.\d+)?)", item.get("answer", ""))
            gold = m.group(1).replace(",", "").strip() if m else ""
            
        formatted_query = (
            f"Question: {question}\n\n"
            f"Solve the math problem step by step, and provide the final numerical answer directly."
        )
        
        problems.append({
            "id": q_id,
            "benchmark": "GSM-NoOp (Adversarial Distractors)",
            "title": f"GSM-NoOp #{offset + idx + 1}",
            "question_text": question,
            "query": formatted_query,
            "ground_truth": str(gold).replace(",", "").strip(),
            "full_solution": item.get("answer", ""),
            "added_distractor": item.get("added_clause", ""),
            "why_irrelevant": item.get("why_irrelevant", ""),
            "valid_choices": [],
        })
        
    return problems


def fetch_gpqa_diamond(limit: int = 50, offset: int = 0) -> List[Dict[str, Any]]:
    """
    Fetches GPQA Diamond (Google-Proof Q&A) - widely recognized as the single hardest
    reasoning benchmark for frontier models, featuring PhD-level science problems
    (quantum physics, organic chemistry, molecular genetics).
    """
    _ensure_cache_dir()
    cache_file = CACHE_DIR / "gpqa_diamond.json"
    
    raw_records = []
    if cache_file.exists():
        try:
            with open(cache_file, "r", encoding="utf-8") as f:
                raw_records = json.load(f)
        except Exception:
            raw_records = []
            
    if not raw_records:
        import io
        csv_url = "https://huggingface.co/datasets/aradhye/gpqa_diamond/raw/main/gpqa_diamond.csv"
        try:
            resp = requests.get(csv_url, timeout=20)
            resp.raise_for_status()
            df = pd.read_csv(io.StringIO(resp.text))
            for idx, row in df.iterrows():
                p_text = str(row.get("problem", "")).strip()
                ans = str(row.get("answer", "")).strip().upper()
                if p_text:
                    raw_records.append({"problem": p_text, "answer": ans})
            with open(cache_file, "w", encoding="utf-8") as f:
                json.dump(raw_records, f, indent=2)
        except Exception:
            pass
            
    selected_slice = raw_records[offset : offset + limit]
    problems = []
    for idx, item in enumerate(selected_slice):
        q_id = f"gpqa_diamond_{offset + idx}"
        problem_text = item.get("problem", "").strip()
        answer = item.get("answer", "").strip().upper()
        
        formatted_query = (
            f"{problem_text}\n\n"
            f"Provide the exact correct option letter (A, B, C, or D) directly."
        )
        
        problems.append({
            "id": q_id,
            "benchmark": "GPQA Diamond (Google-Proof PhD Reasoning)",
            "title": f"GPQA Diamond #{offset + idx + 1}",
            "question_text": problem_text.split("\n")[0] if "\n" in problem_text else problem_text[:100],
            "query": formatted_query,
            "valid_choices": ["A", "B", "C", "D"],
            "ground_truth": answer,
        })
        
    return problems


def fetch_mmlu_pro(limit: int = 50, offset: int = 0) -> List[Dict[str, Any]]:
    """
    Fetches MMLU-Pro (June 2024) - modern upgrade to saturated MMLU with 10 options (A-J),
    testing complex multi-step academic reasoning across 14 disciplines.
    """
    _ensure_cache_dir()
    cache_file = CACHE_DIR / f"mmlu_pro_{offset}_{limit}.json"
    
    if cache_file.exists():
        try:
            with open(cache_file, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
            
    url = f"https://datasets-server.huggingface.co/rows?dataset=TIGER-Lab/MMLU-Pro&config=default&split=test&offset={offset}&limit={limit}"
    response = requests.get(url, timeout=15)
    response.raise_for_status()
    data = response.json()
    
    letters = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J"]
    problems = []
    for item in data.get("rows", []):
        row = item.get("row", {})
        q_id = f"mmlu_pro_{row.get('question_id', len(problems) + offset)}"
        question = row.get("question", "")
        options = row.get("options", [])
        answer = str(row.get("answer", "")).strip().upper()
        category = row.get("category", "General")
        
        opt_labels = letters[:len(options)]
        options_formatted = [f"({lbl}) {txt}" for lbl, txt in zip(opt_labels, options)]
        
        formatted_query = (
            f"Category: {category}\n\n"
            f"Question: {question}\n\n"
            f"Options:\n" + "\n".join(options_formatted) + "\n\n"
            f"Provide the exact correct option letter ({', '.join(opt_labels)}) directly."
        )
        
        problems.append({
            "id": q_id,
            "benchmark": f"MMLU-Pro ({category})",
            "title": f"MMLU-Pro [{category.capitalize()}] #{row.get('question_id', len(problems) + offset + 1)}",
            "question_text": question,
            "query": formatted_query,
            "options": dict(zip(opt_labels, options)),
            "valid_choices": opt_labels,
            "ground_truth": answer,
            "category": category,
        })
        
    try:
        with open(cache_file, "w", encoding="utf-8") as f:
            json.dump(problems, f, indent=2)
    except Exception:
        pass
        
    return problems


def fetch_aime(year: int = 2025, limit: int = 30, offset: int = 0) -> List[Dict[str, Any]]:
    """
    Fetches official AIME (American Invitational Mathematics Examination) problems from Allen AI.
    Widely recognized as one of the hardest reasoning benchmarks: standard/weak zero-shot LLMs
    score <15% accuracy without test-time search. Every answer is an integer between 000 and 999.
    """
    _ensure_cache_dir()
    cache_file = CACHE_DIR / f"aime_{year}.json"
    
    problems = []
    if cache_file.exists():
        try:
            with open(cache_file, "r", encoding="utf-8") as f:
                problems = json.load(f)
        except Exception:
            problems = []
            
    if not problems:
        import pandas as pd
        parquet_url = "https://huggingface.co/datasets/allenai/aime-2022-2025/resolve/main/data/train-00000-of-00001.parquet"
        df = pd.read_parquet(parquet_url)
        df_y = df[df["year"] == year]
        for idx, row in df_y.iterrows():
            p_id = f"aime_{year}_{idx}"
            prob_text = str(row["problem"]).strip()
            ans = str(row["answer"]).strip()
            clean_ans = str(int(ans)) if ans.isdigit() else ans
            formatted_query = (
                f"Problem:\n{prob_text}\n\n"
                f"Solve the mathematical problem step by step. The answer is a non-negative integer between 000 and 999. "
                f"Provide the final numerical answer directly."
            )
            problems.append({
                "id": p_id,
                "benchmark": f"AIME {year} (Olympiad)",
                "title": f"AIME {year} #{len(problems) + 1}",
                "question_text": prob_text.split("\n")[0] if "\n" in prob_text else prob_text[:100],
                "query": formatted_query,
                "ground_truth": clean_ans,
                "raw_answer": ans,
                "full_solution": str(row.get("solution", "")),
                "year": year,
                "valid_choices": [],
            })
        try:
            with open(cache_file, "w", encoding="utf-8") as f:
                json.dump(problems, f, indent=2)
        except Exception:
            pass
            
    return problems[offset : offset + limit]


def fetch_math500(level: int = 5, limit: int = 30, offset: int = 0) -> List[Dict[str, Any]]:
    """
    Fetches competition math problems from MATH-500 (OpenAI verified test set).
    Level 5 represents the hardest tier (AMC 12, AIME, and Olympiad difficulty).
    """
    _ensure_cache_dir()
    cache_file = CACHE_DIR / f"math500_level{level}.json"
    
    problems = []
    if cache_file.exists():
        try:
            with open(cache_file, "r", encoding="utf-8") as f:
                problems = json.load(f)
        except Exception:
            problems = []
            
    if not problems:
        url = "https://huggingface.co/datasets/HuggingFaceH4/MATH-500/raw/main/test.jsonl"
        response = requests.get(url, timeout=20)
        response.raise_for_status()
        raw_items = []
        for line in response.text.strip().split("\n"):
            if line.strip():
                try:
                    raw_items.append(json.loads(line.strip()))
                except Exception:
                    pass
                    
        # Filter by level (e.g. Level 5)
        filtered = [item for item in raw_items if item.get("level") == level]
        for idx, item in enumerate(filtered):
            p_id = f"math500_l{level}_{idx}"
            prob_text = str(item.get("problem", "")).strip()
            ans = str(item.get("answer", "")).strip()
            subj = str(item.get("subject", "Mathematics")).strip()
            
            formatted_query = (
                f"Subject: {subj} (Level {level} Competition Math)\n\n"
                f"Problem:\n{prob_text}\n\n"
                f"Solve the mathematical problem step by step, and provide the final answer directly."
            )
            
            problems.append({
                "id": p_id,
                "benchmark": f"MATH-500 [Level {level}]",
                "title": f"MATH-500 [Level {level}] #{idx + 1}: {subj}",
                "question_text": prob_text.split("\n")[0] if "\n" in prob_text else prob_text[:100],
                "query": formatted_query,
                "ground_truth": ans,
                "full_solution": str(item.get("solution", "")),
                "subject": subj,
                "level": level,
                "valid_choices": [],
            })
            
        try:
            with open(cache_file, "w", encoding="utf-8") as f:
                json.dump(problems, f, indent=2)
        except Exception:
            pass
            
    return problems[offset : offset + limit]


CUMULATIVE_COLUMNS = [
    "timestamp",
    "benchmark",
    "problem_id",
    "question",
    "ground_truth",
    "vanilla_status",
    "vanilla_extracted_choice",
    "vanilla_raw_output",
    "twostage_status",
    "twostage_extracted_choice",
    "stage_b_raw_output",
    "twostage_full_json",
    "stage_a_contract_json",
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
    if not model_text or not str(model_text).strip() or str(model_text).lower() == "nan":
        return None
        
    text = str(model_text).strip()
    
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
            clean_txt = str(opt_txt).strip().rstrip('.').lower()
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
    if not model_text or not str(model_text).strip() or str(model_text).lower() in ["nan", "none"]:
        return False, "No Response"
        
    text = str(model_text).strip()
    clean_gt = ground_truth.strip()
    if re.match(r"^\([A-Za-z0-9]\)$", clean_gt):
        clean_gt = clean_gt[1:-1].strip()
        
    # Check for bracket sequences (Dyck language)
    if any(b in clean_gt for b in ["[", "]", "{", "}", "(", ")"]) and not re.match(r"^[A-J]$", clean_gt):
        norm_gt = clean_gt.replace(" ", "")
        norm_text = text.replace(" ", "")
        if norm_gt in norm_text:
            return True, clean_gt
        bracket_cand = "".join(re.findall(r"[\(\)\[\]\{\}]+", text))
        if bracket_cand:
            return False, bracket_cand
        return False, text[:30]
        
    # Check for numerical answers (GSM-Symbolic, GSM-NoOp)
    clean_gt_num = clean_gt.replace(",", "").strip()
    is_numeric = False
    gt_float = 0.0
    try:
        gt_float = float(clean_gt_num)
        is_numeric = True
    except ValueError:
        is_numeric = False
        
    if is_numeric and not re.match(r"^[A-J]$", clean_gt, re.IGNORECASE):
        # 1. Look for #### format
        cand_num = None
        m = re.findall(r"####\s*(-?[\d,]+(?:\.\d+)?)", text)
        if m:
            cand_num = m[-1].replace(",", "").strip()
        # 2. Look for \boxed{...}
        if not cand_num:
            m = re.findall(r"\\boxed\{(-?[\d,]+(?:\.\d+)?)\}", text)
            if m:
                cand_num = m[-1].replace(",", "").strip()
        # 3. Look for 'answer is ...'
        if not cand_num:
            m = re.findall(r"(?:the\s+answer\s+is|answer\s+is|answer:?|total:?|result:?|equals?)\s*[:\$]?\s*(-?[\d,]+(?:\.\d+)?)", text, re.IGNORECASE)
            if m:
                cand_num = m[-1].replace(",", "").strip()
        # 4. Fallback: last number in the response
        if not cand_num:
            nums = re.findall(r"-?[\d,]+(?:\.\d+)?", text)
            if nums:
                valid = [n.replace(",", "").strip() for n in nums if any(c.isdigit() for c in n)]
                if valid:
                    cand_num = valid[-1]
                    
        if cand_num:
            try:
                cand_float = float(cand_num)
                is_correct = (abs(cand_float - gt_float) < 1e-4)
                return is_correct, cand_num
            except ValueError:
                pass
                
        preview = text.replace("\n", " ")[:30]
        return False, f"Unparsed ('{preview}...')"
        
    extracted = extract_choice(text, valid_choices, options)
    
    if not extracted:
        # Check if ground truth appears directly in text
        if clean_gt.lower() in text.lower():
            return True, clean_gt
        # Return preview of output rather than bare 'Unparsed'
        preview = text.replace("\n", " ")[:30]
        return False, f"Unparsed ('{preview}...')"
        
    is_correct = (extracted.strip().upper() == clean_gt.strip().upper())
    return is_correct, extracted


def load_cumulative_results() -> pd.DataFrame:
    """Loads existing cumulative evaluation results from disk CSV with complete sanitization."""
    _ensure_cache_dir()
    if RESULTS_CSV.exists():
        try:
            df = pd.read_csv(RESULTS_CSV)
            # Map legacy columns if present
            if "vanilla_raw" in df.columns and "vanilla_raw_output" not in df.columns:
                df["vanilla_raw_output"] = df["vanilla_raw"]
            if "vanilla_full_answer" in df.columns and "vanilla_raw_output" not in df.columns:
                df["vanilla_raw_output"] = df["vanilla_full_answer"]
                
            if "twostage_raw" in df.columns and "stage_b_raw_output" not in df.columns:
                df["stage_b_raw_output"] = df["twostage_raw"]
            if "stage_b_full_answer" in df.columns and "stage_b_raw_output" not in df.columns:
                df["stage_b_raw_output"] = df["stage_b_full_answer"]
                
            if "vanilla_choice" in df.columns and "vanilla_extracted_choice" not in df.columns:
                df["vanilla_extracted_choice"] = df["vanilla_choice"]
            if "twostage_choice" in df.columns and "twostage_extracted_choice" not in df.columns:
                df["twostage_extracted_choice"] = df["twostage_choice"]
                
            if "question_preview" in df.columns and "question" not in df.columns:
                df["question"] = df["question_preview"]
                
            if "vanilla_correct" in df.columns and "vanilla_status" not in df.columns:
                df["vanilla_status"] = df["vanilla_correct"].apply(lambda c: "PASS" if (c is True or str(c).lower() == "true") else "FAIL")
            if "twostage_correct" in df.columns and "twostage_status" not in df.columns:
                df["twostage_status"] = df["twostage_correct"].apply(lambda c: "PASS" if (c is True or str(c).lower() == "true") else "FAIL")
                
            # Ensure all standard columns are present
            for col in CUMULATIVE_COLUMNS:
                if col not in df.columns:
                    df[col] = None
                    
            # Sanitize NaNs so they never print literal 'nan' on screen
            df = df.fillna({
                "vanilla_raw_output": "[No response recorded]",
                "stage_b_raw_output": "[No response recorded]",
                "vanilla_error": "",
                "twostage_error": "",
                "stage_a_contract_json": "",
                "twostage_full_json": "",
                "vanilla_extracted_choice": "Unparsed",
                "twostage_extracted_choice": "Unparsed",
                "vanilla_status": "FAIL",
                "twostage_status": "FAIL",
                "vanilla_latency_sec": 0.0,
                "twostage_latency_sec": 0.0,
                "vanilla_total_tokens": 0,
                "twostage_total_tokens": 0,
                "kernel_attempts": 1,
                "compiler_steps": 0,
            })
            
            # Ensure twostage_full_json is always populated with a valid structured multi-LLM JSON
            for idx, row in df.iterrows():
                cur_json = str(row.get("twostage_full_json") or "").strip()
                if not cur_json or cur_json == "{}" or cur_json.lower() == "nan":
                    contract_val = None
                    c_str = str(row.get("stage_a_contract_json") or "").strip()
                    if c_str and c_str.startswith("{"):
                        try:
                            contract_val = json.loads(c_str)
                        except Exception:
                            contract_val = c_str
                    synth_json = {
                        "problem_id": row.get("problem_id", ""),
                        "question": row.get("question", ""),
                        "ground_truth": row.get("ground_truth", ""),
                        "vanilla_model": {
                            "extracted_choice": row.get("vanilla_extracted_choice", ""),
                            "status": row.get("vanilla_status", ""),
                            "raw_output": row.get("vanilla_raw_output", ""),
                            "latency_sec": float(row.get("vanilla_latency_sec") or 0.0),
                            "tokens": int(float(row.get("vanilla_total_tokens") or 0)),
                        },
                        "stage_a_compiler": {
                            "role": "Category-Theoretic Contract Compiler (phi)",
                            "contract": contract_val,
                            "kernel_status": row.get("kernel_status", "PASS"),
                            "kernel_attempts": int(row.get("kernel_attempts") or 1),
                        },
                        "stage_b_executor": {
                            "role": "Executable Reduction Model (psi)",
                            "raw_answer": row.get("stage_b_raw_output", ""),
                            "extracted_choice": row.get("twostage_extracted_choice", ""),
                            "status": row.get("twostage_status", ""),
                        },
                        "total_latency_sec": float(row.get("twostage_latency_sec") or 0.0),
                        "total_tokens": int(float(row.get("twostage_total_tokens") or 0)),
                    }
                    df.at[idx, "twostage_full_json"] = json.dumps(synth_json, indent=2)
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

