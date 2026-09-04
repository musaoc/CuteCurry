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
RESULTS_STATIC_CSV = CACHE_DIR / "eval_results_static.csv"
RESULTS_COMBINATOR_CSV = CACHE_DIR / "eval_results_combinator.csv"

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

BBEH_TASKS = {
    "bbeh_zebra_puzzles": {
        "title": "BBEH: Zebra Puzzles (100+ Clue Logic Grid CSP)",
        "description": "Google DeepMind's adversarial constraint satisfaction puzzles with 100+ clues, multiple entities, and zero tolerance for indexing drift.",
        "url": "https://raw.githubusercontent.com/google-deepmind/bbeh/main/bbeh/benchmark_tasks/bbeh_zebra_puzzles/task.json",
        "category_theoretic_tag": "Relational Typing & Invariant Preservation",
    },
    "bbeh_web_of_lies": {
        "title": "BBEH: Web of Lies (Adversarial Truth Propagation)",
        "description": "Adversarial network of interconnected speakers who lie or tell truth, evaluating deep boolean valuation propagation across graph cycles.",
        "url": "https://raw.githubusercontent.com/google-deepmind/bbeh/main/bbeh/benchmark_tasks/bbeh_web_of_lies/task.json",
        "category_theoretic_tag": "Graph Morphisms & Invariants",
    },
    "bbeh_multistep_arithmetic": {
        "title": "BBEH: Multi-Step Arithmetic (Chained Operations)",
        "description": "Deeply nested compositional calculations requiring long-chain algebraic morphism tracking.",
        "url": "https://raw.githubusercontent.com/google-deepmind/bbeh/main/bbeh/benchmark_tasks/bbeh_multistep_arithmetic/task.json",
        "category_theoretic_tag": "Sequential Composition (SEQ)",
    },
    "bbeh_shuffled_objects": {
        "title": "BBEH: Tracking Shuffled Objects (Adversarial Permutations)",
        "description": "Dozens of repeated actions and cyclic permutations across many objects, testing state tracking without attention drift.",
        "url": "https://raw.githubusercontent.com/google-deepmind/bbeh/main/bbeh/benchmark_tasks/bbeh_shuffled_objects/task.json",
        "category_theoretic_tag": "Coordinate Indexing & State Mutation",
    },
    "bbeh_dyck_languages": {
        "title": "BBEH: Dyck Languages (Hard Bracket Recursion)",
        "description": "Deep pushdown-automaton nested brackets testing stack recursion and base-case termination.",
        "url": "https://raw.githubusercontent.com/google-deepmind/bbeh/main/bbeh/benchmark_tasks/bbeh_dyck_languages/task.json",
        "category_theoretic_tag": "Tree Recursion & Stack Morphisms",
    },
    "bbeh_spatial_reasoning": {
        "title": "BBEH: Spatial Reasoning (Multi-Hop Coordinates)",
        "description": "Complex spatial movements on triangular and hexagonal tile maps.",
        "url": "https://raw.githubusercontent.com/google-deepmind/bbeh/main/bbeh/benchmark_tasks/bbeh_spatial_reasoning/task.json",
        "category_theoretic_tag": "Geometric Coordinate Indexing",
    },
    "bbeh_causal_understanding": {
        "title": "BBEH: Causal Understanding (Multi-Hop Causal Graphs)",
        "description": "Causal graph reasoning testing intervention and counterfactual invariant preservation.",
        "url": "https://raw.githubusercontent.com/google-deepmind/bbeh/main/bbeh/benchmark_tasks/bbeh_causal_understanding/task.json",
        "category_theoretic_tag": "DAG Invariants & Guard Filtering",
    },
    "bbeh_boolean_expressions": {
        "title": "BBEH: Boolean Expressions (Adversarial Logic)",
        "description": "Adversarial nested boolean formulas.",
        "url": "https://raw.githubusercontent.com/google-deepmind/bbeh/main/bbeh/benchmark_tasks/bbeh_boolean_expressions/task.json",
        "category_theoretic_tag": "Boolean Algebra & Reduction",
    },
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
    If year is 2026, loads the fresh Feb 2026 competition dataset with zero pretraining contamination.
    Every answer is an integer between 000 and 999.
    """
    if year == 2026:
        return fetch_aime_2026(limit=limit, offset=offset)
        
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


def fetch_bbeh_task(task_key: str = "bbeh_zebra_puzzles", limit: int = 50, offset: int = 0) -> List[Dict[str, Any]]:
    """
    Fetches official BIG-Bench Extra Hard (BBEH) task items from Google DeepMind's repository.
    BBEH is the adversarial 2025 successor to saturated BBH, where frontier models score 10-45%.
    """
    _ensure_cache_dir()
    task_info = BBEH_TASKS.get(task_key, {
        "title": f"BBEH: {task_key.replace('bbeh_', '').replace('_', ' ').title()}",
        "description": "Google DeepMind BIG-Bench Extra Hard task.",
        "url": f"https://raw.githubusercontent.com/google-deepmind/bbeh/main/bbeh/benchmark_tasks/{task_key}/task.json",
        "category_theoretic_tag": "Category-Theoretic Reduction",
    })
    
    cache_file = CACHE_DIR / f"{task_key}.json"
    raw_examples = []
    if cache_file.exists():
        try:
            with open(cache_file, "r", encoding="utf-8") as f:
                raw_examples = json.load(f)
        except Exception:
            raw_examples = []
            
    if not raw_examples:
        url = task_info.get("url") or f"https://raw.githubusercontent.com/google-deepmind/bbeh/main/bbeh/benchmark_tasks/{task_key}/task.json"
        response = requests.get(url, timeout=25)
        response.raise_for_status()
        data = response.json()
        raw_examples = data.get("examples", [])
        try:
            with open(cache_file, "w", encoding="utf-8") as f:
                json.dump(raw_examples, f, indent=2)
        except Exception:
            pass
            
    selected_slice = raw_examples[offset : offset + limit]
    problems = []
    
    for idx, item in enumerate(selected_slice):
        prob_id = f"{task_key}_{offset + idx}"
        inp = item.get("input", "")
        target = str(item.get("target", "")).strip()
        
        # Check for multiple choice options
        valid_choices = re.findall(r"\(([A-Z])\)", inp)
        gt_choice = target
        if re.match(r"^\([A-Za-z0-9]\)$", target.strip()):
            gt_choice = target.strip()[1:-1].strip()
            
        if "dyck" in task_key:
            formatted_query = (
                f"{inp}\n\n"
                f"Provide the exact closing sequence of brackets directly."
            )
        elif valid_choices:
            formatted_query = (
                f"{inp}\n\n"
                f"Provide the exact correct option letter ({', '.join(valid_choices)}) directly."
            )
        elif "arithmetic" in task_key:
            formatted_query = (
                f"{inp}\n\n"
                f"Solve the mathematical calculation step by step, and provide the final numerical answer directly."
            )
        else:
            formatted_query = (
                f"{inp}\n\n"
                f"Provide the exact final answer directly."
            )
            
        problems.append({
            "id": prob_id,
            "benchmark": task_info["title"],
            "title": f"{task_info['title']} #{offset + idx + 1}",
            "question_text": inp.split("\n")[0] if "\n" in inp else inp[:100],
            "query": formatted_query,
            "valid_choices": valid_choices,
            "ground_truth": gt_choice,
            "raw_target": target,
            "category_theoretic_tag": task_info.get("category_theoretic_tag", "Logic & Invariants"),
        })
        
    return problems


def fetch_aime_2026(limit: int = 30, offset: int = 0) -> List[Dict[str, Any]]:
    """
    Fetches brand-new official AIME 2026 (February 2026) problems with 0% pretraining contamination.
    30 Olympiad competition problems with non-negative integer answers between 000 and 999.
    """
    _ensure_cache_dir()
    cache_file = CACHE_DIR / "aime_2026.json"
    
    problems = []
    if cache_file.exists():
        try:
            with open(cache_file, "r", encoding="utf-8") as f:
                problems = json.load(f)
        except Exception:
            problems = []
            
    if not problems:
        parquet_url = "https://huggingface.co/datasets/MathArena/aime_2026/resolve/main/data/train-00000-of-00001.parquet"
        df = pd.read_parquet(parquet_url)
        for idx, row in df.iterrows():
            p_idx = row.get("problem_idx", idx + 1)
            p_id = f"aime_2026_{p_idx}"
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
                "benchmark": "AIME 2026 (Olympiad)",
                "title": f"AIME 2026 #{p_idx}",
                "question_text": prob_text.split("\n")[0] if "\n" in prob_text else prob_text[:100],
                "query": formatted_query,
                "ground_truth": clean_ans,
                "raw_answer": ans,
                "year": 2026,
                "valid_choices": [],
            })
        try:
            with open(cache_file, "w", encoding="utf-8") as f:
                json.dump(problems, f, indent=2)
        except Exception:
            pass
            
    return problems[offset : offset + limit]


def fetch_hmmt_feb_2026(limit: int = 33, offset: int = 0) -> List[Dict[str, Any]]:
    """
    Fetches problems from Harvard-MIT Math Tournament (HMMT February 2026).
    Significantly harder than AIME, with single-digit frontier zero-shot accuracy (<10%).
    Covers advanced Algebra, Combinatorics, Geometry, and Number Theory.
    """
    _ensure_cache_dir()
    cache_file = CACHE_DIR / "hmmt_feb_2026.json"
    
    problems = []
    if cache_file.exists():
        try:
            with open(cache_file, "r", encoding="utf-8") as f:
                problems = json.load(f)
        except Exception:
            problems = []
            
    if not problems:
        parquet_url = "https://huggingface.co/datasets/MathArena/hmmt_feb_2026/resolve/main/data/train-00000-of-00001.parquet"
        df = pd.read_parquet(parquet_url)
        for idx, row in df.iterrows():
            p_idx = row.get("problem_idx", idx + 1)
            p_id = f"hmmt_feb_2026_{p_idx}"
            prob_text = str(row["problem"]).strip()
            ans = str(row["answer"]).strip()
            ptype_raw = row.get("problem_type")
            if isinstance(ptype_raw, (list, tuple)) and len(ptype_raw) > 0:
                ptype = str(ptype_raw[0])
            elif hasattr(ptype_raw, "__iter__") and not isinstance(ptype_raw, str) and len(ptype_raw) > 0:
                ptype = str(list(ptype_raw)[0])
            else:
                ptype = str(ptype_raw or "Mathematics")
                
            formatted_query = (
                f"Subject: {ptype} (Harvard-MIT Mathematics Tournament - February 2026)\n\n"
                f"Problem:\n{prob_text}\n\n"
                f"Solve the mathematical problem step by step, and provide the final answer directly."
            )
            problems.append({
                "id": p_id,
                "benchmark": f"HMMT Feb 2026 ({ptype})",
                "title": f"HMMT Feb 2026 #{p_idx}: {ptype}",
                "question_text": prob_text.split("\n")[0] if "\n" in prob_text else prob_text[:100],
                "query": formatted_query,
                "ground_truth": ans,
                "subject": ptype,
                "year": 2026,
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
    "engine_mode",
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


def normalize_math_str(s: str) -> str:
    """Normalizes LaTeX math expressions and fractions for robust exact-match checking."""
    s = str(s).strip()
    s = re.sub(r'\\boxed\{([^}]+)\}', r'\1', s)
    s = re.sub(r'\\frac\{([^}]+)\}\{([^}]+)\}', r'\1/\2', s)
    s = s.replace('$', '').replace('\\left', '').replace('\\right', '').replace('{', '').replace('}', '').strip()
    s = re.sub(r'\s+', '', s)
    return s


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
    Evaluates model prediction against ground truth across all benchmark modalities:
    - Multiple-choice options (A-J)
    - Bracket sequence parsing (Dyck languages)
    - Pure numerical equivalence (GSM-Symbolic, GSM-NoOp, AIME, BBEH arithmetic)
    - Comma-separated boolean lists (BBEH Web of Lies)
    - LaTeX / Math expressions & fractions (HMMT Feb 2026, MATH-500)
    - Substring / exact entity name matching (BBEH Zebra Puzzles, Spatial Reasoning)
    
    Returns (is_correct, extracted_choice_or_status).
    """
    if not model_text or not str(model_text).strip() or str(model_text).lower() in ["nan", "none"]:
        return False, "No Response"
        
    text = str(model_text).strip()
    clean_gt = str(ground_truth).strip()
    if re.match(r"^\([A-Za-z0-9]\)$", clean_gt):
        clean_gt = clean_gt[1:-1].strip()
        
    # 1. Check for bracket sequences (Dyck language)
    if any(b in clean_gt for b in ["[", "]", "{", "}", "(", ")"]) and not re.match(r"^[A-J]$", clean_gt):
        norm_gt = clean_gt.replace(" ", "")
        norm_text = text.replace(" ", "")
        if norm_gt in norm_text:
            return True, clean_gt
        bracket_cand = "".join(re.findall(r"[\(\)\[\]\{\}]+", text))
        if bracket_cand:
            return False, bracket_cand
        return False, text[:30]
        
    # 2. Check for comma-separated sequences (e.g. 'no, no, no' in BBEH Web of Lies)
    if "," in clean_gt and any(k in clean_gt.lower() for k in ["yes", "no", "true", "false"]):
        gt_tokens = [t.strip().lower() for t in clean_gt.split(",")]
        pred_tokens = [t.strip().lower() for t in re.findall(r"\b(?:yes|no|true|false)\b", text, re.IGNORECASE)]
        if pred_tokens == gt_tokens or (len(pred_tokens) >= len(gt_tokens) and pred_tokens[-len(gt_tokens):] == gt_tokens):
            return True, ", ".join(gt_tokens)
            
    # 3. Check for numerical answers (GSM-Symbolic, GSM-NoOp, AIME, BBEH arithmetic)
    clean_gt_num = clean_gt.replace(",", "").strip()
    is_numeric = False
    gt_float = 0.0
    try:
        gt_float = float(clean_gt_num)
        is_numeric = True
    except ValueError:
        is_numeric = False
        
    if is_numeric and not re.match(r"^[A-J]$", clean_gt, re.IGNORECASE):
        # Look for #### format
        cand_num = None
        m = re.findall(r"####\s*(-?[\d,]+(?:\.\d+)?)", text)
        if m:
            cand_num = m[-1].replace(",", "").strip()
        # Look for \boxed{...}
        if not cand_num:
            m = re.findall(r"\\boxed\{(-?[\d,]+(?:\.\d+)?)\}", text)
            if m:
                cand_num = m[-1].replace(",", "").strip()
        # Look for 'answer is ...' or 'position ...'
        if not cand_num:
            m = re.findall(r"(?:the\s+answer\s+is|answer\s+is|answer:?|total:?|result:?|equals?|position:?|is\s+at\s+position)\s*[:\$]?\s*(-?[\d,]+(?:\.\d+)?)", text, re.IGNORECASE)
            if m:
                cand_num = m[-1].replace(",", "").strip()
        # Fallback: last number in the response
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
        
    # 4. Check for LaTeX / Math strings (HMMT Feb 2026, MATH-500)
    norm_gt_math = normalize_math_str(clean_gt)
    norm_text_math = normalize_math_str(text)
    if norm_gt_math and len(norm_gt_math) > 1 and norm_gt_math.lower() in norm_text_math.lower():
        return True, clean_gt

    # 5. Multiple-choice extraction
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


# -----------------------------------------------------------------------------
# MASTER BENCHMARK REGISTRY & DIFFICULTY RANKING SYSTEM
# -----------------------------------------------------------------------------
BENCHMARK_REGISTRY: Dict[str, Dict[str, Any]] = {
    # =========================================================================
    # TIER 1: 💀 FRONTIER IMPOSSIBLE (<20% Frontier Zero-Shot Accuracy)
    # =========================================================================
    "hmmt_feb_2026": {
        "id": "hmmt_feb_2026",
        "title": "HMMT Feb 2026: Harvard-MIT Math Tournament",
        "display_name": "[#1 • 💀 IMPOSSIBLE] HMMT Feb 2026: Harvard-MIT Math (<10% Frontier Acc)",
        "rank": 1,
        "tier": "💀 Frontier Impossible",
        "tier_badge": "impossible",
        "frontier_accuracy": "< 10%",
        "year": 2026,
        "freshness": "Feb 2026 (Zero Contamination)",
        "category": "Olympiad+ Collegiate Mathematics",
        "mechanism": "Morphism Composition & Invariants",
        "description": "Collegiate/Olympiad math competition problems from Feb 2026. Single-digit accuracy for frontier models without specialized theorem provers.",
        "loader": lambda limit, offset: fetch_hmmt_feb_2026(limit=limit, offset=offset),
        "difficulty_score": 99,
    },
    "bbeh_zebra_puzzles": {
        "id": "bbeh_zebra_puzzles",
        "title": "BBEH: Zebra Puzzles (DeepMind 100+ Clue CSP)",
        "display_name": "[#2 • 💀 IMPOSSIBLE] BBEH: Zebra Puzzles (DeepMind 100+ Clue CSP, 10-25% Acc)",
        "rank": 2,
        "tier": "💀 Frontier Impossible",
        "tier_badge": "impossible",
        "frontier_accuracy": "10 - 25%",
        "year": 2025,
        "freshness": "DeepMind BBEH (Adversarial)",
        "category": "Constraint Satisfaction (CSP)",
        "mechanism": "Relational Typing & Indexing Preservation",
        "description": "Massive 100+ clue relational constraint satisfaction grid puzzles. Demands zero attention drift across dozens of mutually constraining attributes.",
        "loader": lambda limit, offset: fetch_bbeh_task("bbeh_zebra_puzzles", limit=limit, offset=offset),
        "difficulty_score": 97,
    },
    "bbeh_web_of_lies": {
        "id": "bbeh_web_of_lies",
        "title": "BBEH: Web of Lies (DeepMind Truth Propagation)",
        "display_name": "[#3 • 💀 IMPOSSIBLE] BBEH: Web of Lies (DeepMind Truth Propagation, 15-30% Acc)",
        "rank": 3,
        "tier": "💀 Frontier Impossible",
        "tier_badge": "impossible",
        "frontier_accuracy": "15 - 30%",
        "year": 2025,
        "freshness": "DeepMind BBEH (Adversarial)",
        "category": "Boolean Network Traversal",
        "mechanism": "Graph Invariants & Truth Valuation",
        "description": "Adversarial network of truth-tellers and liars. Requires deep graph cycle analysis and invariant propagation across multiple speakers.",
        "loader": lambda limit, offset: fetch_bbeh_task("bbeh_web_of_lies", limit=limit, offset=offset),
        "difficulty_score": 95,
    },
    "bbeh_multistep_arithmetic": {
        "id": "bbeh_multistep_arithmetic",
        "title": "BBEH: Multi-Step Arithmetic (DeepMind Chained Math)",
        "display_name": "[#4 • 💀 IMPOSSIBLE] BBEH: Multi-Step Arithmetic (DeepMind Chained Math, 20-35% Acc)",
        "rank": 4,
        "tier": "💀 Frontier Impossible",
        "tier_badge": "impossible",
        "frontier_accuracy": "20 - 35%",
        "year": 2025,
        "freshness": "DeepMind BBEH (Adversarial)",
        "category": "Long-Chain Arithmetic",
        "mechanism": "Sequential Composition (SEQ)",
        "description": "Deeply nested mathematical calculations requiring strict operator precedence and multi-step composition without arithmetic drift.",
        "loader": lambda limit, offset: fetch_bbeh_task("bbeh_multistep_arithmetic", limit=limit, offset=offset),
        "difficulty_score": 94,
    },
    "bbeh_shuffled_objects": {
        "id": "bbeh_shuffled_objects",
        "title": "BBEH: Tracking Shuffled Objects (DeepMind Adversarial Permutations)",
        "display_name": "[#5 • 💀 IMPOSSIBLE] BBEH: Shuffled Objects (DeepMind Adversarial Permutations, 20-35% Acc)",
        "rank": 5,
        "tier": "💀 Frontier Impossible",
        "tier_badge": "impossible",
        "frontier_accuracy": "20 - 35%",
        "year": 2025,
        "freshness": "DeepMind BBEH (Adversarial)",
        "category": "Adversarial State Tracking",
        "mechanism": "Coordinate Indexing & State Mutation",
        "description": "Dozens of repeated pairwise swaps, distractor discussions, and action repeats testing permutation state tracking across long contexts.",
        "loader": lambda limit, offset: fetch_bbeh_task("bbeh_shuffled_objects", limit=limit, offset=offset),
        "difficulty_score": 93,
    },
    "bbeh_dyck_languages": {
        "id": "bbeh_dyck_languages",
        "title": "BBEH: Dyck Languages (DeepMind Hard Bracket Recursion)",
        "display_name": "[#6 • 💀 IMPOSSIBLE] BBEH: Dyck Languages (DeepMind Hard Bracket Recursion, 25-40% Acc)",
        "rank": 6,
        "tier": "💀 Frontier Impossible",
        "tier_badge": "impossible",
        "frontier_accuracy": "25 - 40%",
        "year": 2025,
        "freshness": "DeepMind BBEH (Adversarial)",
        "category": "Pushdown Automaton Recursion",
        "mechanism": "Tree Recursion & Stack Morphisms",
        "description": "Complex nested bracket structures testing grammar invariants, pushdown stack automata, and recursive balance termination.",
        "loader": lambda limit, offset: fetch_bbeh_task("bbeh_dyck_languages", limit=limit, offset=offset),
        "difficulty_score": 91,
    },
    # =========================================================================
    # TIER 2: 🔥 FRONTIER HARD (20% – 65% Frontier Accuracy)
    # =========================================================================
    "gsm_noop": {
        "id": "gsm_noop",
        "title": "GSM-NoOp: Math Reasoning with Adversarial Distractors",
        "display_name": "[#7 • 🔥 HARD] GSM-NoOp: Math with Adversarial Distractors (40-65% Acc)",
        "rank": 7,
        "tier": "🔥 Frontier Hard",
        "tier_badge": "hard",
        "frontier_accuracy": "40 - 65%",
        "year": 2024,
        "freshness": "Audited Benchmark",
        "category": "Adversarial Math Distractors",
        "mechanism": "Guard Filtering & Invariant Preservation",
        "description": "Injects irrelevant numerical distractors into GSM8K problems. Frontier CoT models frequently drop 20-50% accuracy due to attention hijacking.",
        "loader": lambda limit, offset: fetch_gsm_noop(limit=limit, offset=offset),
        "difficulty_score": 75,
    },
    "gpqa_diamond": {
        "id": "gpqa_diamond",
        "title": "GPQA Diamond: Google-Proof Graduate Science (PhD)",
        "display_name": "[#8 • 🔥 HARD] GPQA Diamond: Google-Proof PhD Science (55-65% Acc)",
        "rank": 8,
        "tier": "🔥 Frontier Hard",
        "tier_badge": "hard",
        "frontier_accuracy": "55 - 65%",
        "year": 2023,
        "freshness": "NYU / Anthropic",
        "category": "PhD-Level Science (Physics, Chem, Bio)",
        "mechanism": "Multi-Domain Relational Typing",
        "description": "Written by domain PhDs in quantum mechanics, organic synthesis, and molecular biology. Non-expert humans achieve 34% with full web access.",
        "loader": lambda limit, offset: fetch_gpqa_diamond(limit=limit, offset=offset),
        "difficulty_score": 70,
    },
    "aime_2026": {
        "id": "aime_2026",
        "title": "AIME 2026: American Invitational Mathematics Examination",
        "display_name": "[#9 • 🔥 HARD] AIME 2026: Olympiad Math (Feb 2026, 0% Contamination, 60-70% Acc)",
        "rank": 9,
        "tier": "🔥 Frontier Hard",
        "tier_badge": "hard",
        "frontier_accuracy": "60 - 70%",
        "year": 2026,
        "freshness": "Feb 2026 (Zero Contamination)",
        "category": "Olympiad High School Math",
        "mechanism": "Combinatorics & Number Theory Morphisms",
        "description": "Brand-new February 2026 competition problems. Exactly zero pretraining data leakage. Answers are 000-999 integers.",
        "loader": lambda limit, offset: fetch_aime_2026(limit=limit, offset=offset),
        "difficulty_score": 68,
    },
    "aime_2025": {
        "id": "aime_2025",
        "title": "AIME 2025: American Invitational Mathematics Examination",
        "display_name": "[#10 • 🔥 HARD] AIME 2025: Olympiad Mathematics (60-73% Acc)",
        "rank": 10,
        "tier": "🔥 Frontier Hard",
        "tier_badge": "hard",
        "frontier_accuracy": "60 - 73%",
        "year": 2025,
        "freshness": "Allen AI / MAA",
        "category": "Olympiad High School Math",
        "mechanism": "Morphism Composition & Invariants",
        "description": "Official 2025 AIME contest problems testing advanced number theory, geometry, and combinatorics.",
        "loader": lambda limit, offset: fetch_aime(year=2025, limit=limit, offset=offset),
        "difficulty_score": 65,
    },
    "math500_l5": {
        "id": "math500_l5",
        "title": "MATH-500 [Level 5]: Olympiad-Tier Competition Math",
        "display_name": "[#11 • 🔥 HARD] MATH-500 [Level 5]: Olympiad Competition Math (65-75% Acc)",
        "rank": 11,
        "tier": "🔥 Frontier Hard",
        "tier_badge": "hard",
        "frontier_accuracy": "65 - 75%",
        "year": 2024,
        "freshness": "OpenAI Verified",
        "category": "Competition Mathematics",
        "mechanism": "Multi-Step Mathematical Proofs",
        "description": "Hardest tier of the OpenAI MATH-500 benchmark, comprising AMC 12 and Olympiad difficulty competition problems.",
        "loader": lambda limit, offset: fetch_math500(level=5, limit=limit, offset=offset),
        "difficulty_score": 62,
    },
    # =========================================================================
    # TIER 3: 🟡 MODERATE / APPROACHING SATURATION (65% – 85% Accuracy)
    # =========================================================================
    "mmlu_pro": {
        "id": "mmlu_pro",
        "title": "MMLU-Pro: Advanced 10-Option Multi-Discipline Reasoning",
        "display_name": "[#12 • 🟡 MODERATE] MMLU-Pro: 10-Option Multi-Discipline (70-80% Acc)",
        "rank": 12,
        "tier": "🟡 Moderate",
        "tier_badge": "moderate",
        "frontier_accuracy": "70 - 80%",
        "year": 2024,
        "freshness": "TIGER-Lab 2024",
        "category": "Academic Multi-Discipline (14 Fields)",
        "mechanism": "Multi-Choice Deductive Typing",
        "description": "Modern upgrade to saturated MMLU with 10 choices (A-J) and multi-step reasoning across 14 academic subjects.",
        "loader": lambda limit, offset: fetch_mmlu_pro(limit=limit, offset=offset),
        "difficulty_score": 45,
    },
    "aime_2024": {
        "id": "aime_2024",
        "title": "AIME 2024: American Invitational Mathematics Examination",
        "display_name": "[#13 • 🟡 MODERATE] AIME 2024: Olympiad Mathematics (70-80% Acc)",
        "rank": 13,
        "tier": "🟡 Moderate",
        "tier_badge": "moderate",
        "frontier_accuracy": "70 - 80%",
        "year": 2024,
        "freshness": "MAA 2024 (Training Contamination)",
        "category": "Olympiad High School Math",
        "mechanism": "Morphism Composition",
        "description": "Official 2024 AIME contest. Frontier models score relatively well due to partial training set contamination.",
        "loader": lambda limit, offset: fetch_aime(year=2024, limit=limit, offset=offset),
        "difficulty_score": 40,
    },
    "gsm_symbolic": {
        "id": "gsm_symbolic",
        "title": "GSM-Symbolic: Apple ML Mathematical Reasoning",
        "display_name": "[#14 • 🟡 MODERATE] GSM-Symbolic: Apple ML Reasoning (85-90% Acc)",
        "rank": 14,
        "tier": "🟡 Moderate",
        "tier_badge": "moderate",
        "frontier_accuracy": "85 - 90%",
        "year": 2024,
        "freshness": "Apple ML Research",
        "category": "Grade School Symbolic Math",
        "mechanism": "Symbolic Substitution & Typing",
        "description": "Symbolically templated variations of GSM8K. Largely solved by 2025/2026 frontier reasoning models.",
        "loader": lambda limit, offset: fetch_gsm_symbolic(limit=limit, offset=offset),
        "difficulty_score": 30,
    },
    # =========================================================================
    # TIER 4: 📦 LEGACY / SATURATED (>85% – 95%+ Accuracy)
    # =========================================================================
    "tracking_shuffled_objects_seven_objects": {
        "id": "tracking_shuffled_objects_seven_objects",
        "title": "BBH: Tracking Shuffled Objects (7 Objects)",
        "display_name": "[#15 • 📦 SATURATED] BBH: Tracking Shuffled Objects (7 Objects, ~80% Acc)",
        "rank": 15,
        "tier": "📦 Legacy Saturated",
        "tier_badge": "saturated",
        "frontier_accuracy": "75 - 85%",
        "year": 2022,
        "freshness": "BIG-Bench 2022",
        "category": "State Tracking",
        "mechanism": "Index Tracking",
        "description": "Swap 7 objects pairwise. Mostly solved by frontier reasoning models.",
        "loader": lambda limit, offset: fetch_bbh_task("tracking_shuffled_objects_seven_objects", limit=limit, offset=offset),
        "difficulty_score": 25,
    },
    "logical_deduction_three_objects": {
        "id": "logical_deduction_three_objects",
        "title": "BBH: Logical Deduction (3 Objects)",
        "display_name": "[#16 • 📦 SATURATED] BBH: Logical Deduction (3 Objects, >85% Acc)",
        "rank": 16,
        "tier": "📦 Legacy Saturated",
        "tier_badge": "saturated",
        "frontier_accuracy": "> 85%",
        "year": 2022,
        "freshness": "BIG-Bench 2022",
        "category": "Spatial Deduction",
        "mechanism": "Positional Indexing",
        "description": "Deduce relative positions of 3 items from consistent clues. Saturated.",
        "loader": lambda limit, offset: fetch_bbh_task("logical_deduction_three_objects", limit=limit, offset=offset),
        "difficulty_score": 20,
    },
    "dyck_languages": {
        "id": "dyck_languages",
        "title": "BBH: Dyck Languages (Standard Brackets)",
        "display_name": "[#17 • 📦 SATURATED] BBH: Dyck Languages (Standard Brackets, >85% Acc)",
        "rank": 17,
        "tier": "📦 Legacy Saturated",
        "tier_badge": "saturated",
        "frontier_accuracy": "> 85%",
        "year": 2022,
        "freshness": "BIG-Bench 2022",
        "category": "Bracket Matching",
        "mechanism": "Pushdown Automaton",
        "description": "Standard bracket closing task from BBH. Saturated.",
        "loader": lambda limit, offset: fetch_bbh_task("dyck_languages", limit=limit, offset=offset),
        "difficulty_score": 18,
    },
    "formal_fallacies": {
        "id": "formal_fallacies",
        "title": "BBH: Formal Fallacies",
        "display_name": "[#18 • 📦 SATURATED] BBH: Formal Fallacies (>85% Acc)",
        "rank": 18,
        "tier": "📦 Legacy Saturated",
        "tier_badge": "saturated",
        "frontier_accuracy": "> 85%",
        "year": 2022,
        "freshness": "BIG-Bench 2022",
        "category": "Formal Deductive Logic",
        "mechanism": "Deductive Proof Invariant",
        "description": "Distinguish valid deductive reasoning from common formal fallacies. Saturated.",
        "loader": lambda limit, offset: fetch_bbh_task("formal_fallacies", limit=limit, offset=offset),
        "difficulty_score": 15,
    },
    "boolean_expressions": {
        "id": "boolean_expressions",
        "title": "BBH: Boolean Expressions",
        "display_name": "[#19 • 📦 SATURATED] BBH: Boolean Expressions (>90% Acc)",
        "rank": 19,
        "tier": "📦 Legacy Saturated",
        "tier_badge": "saturated",
        "frontier_accuracy": "> 90%",
        "year": 2022,
        "freshness": "BIG-Bench 2022",
        "category": "Boolean Logic",
        "mechanism": "Logic Reduction",
        "description": "Nested True/False expressions. Trivial for modern models.",
        "loader": lambda limit, offset: fetch_bbh_task("boolean_expressions", limit=limit, offset=offset),
        "difficulty_score": 12,
    },
    "date_understanding": {
        "id": "date_understanding",
        "title": "BBH: Date Understanding",
        "display_name": "[#20 • 📦 SATURATED] BBH: Date Understanding (>90% Acc)",
        "rank": 20,
        "tier": "📦 Legacy Saturated",
        "tier_badge": "saturated",
        "frontier_accuracy": "> 90%",
        "year": 2022,
        "freshness": "BIG-Bench 2022",
        "category": "Temporal Math",
        "mechanism": "Temporal Calculation",
        "description": "Calendar and relative date reasoning. Saturated.",
        "loader": lambda limit, offset: fetch_bbh_task("date_understanding", limit=limit, offset=offset),
        "difficulty_score": 10,
    },
    "tracking_shuffled_objects_five_objects": {
        "id": "tracking_shuffled_objects_five_objects",
        "title": "BBH: Tracking Shuffled Objects (5 Objects)",
        "display_name": "[#21 • 📦 SATURATED] BBH: Tracking Shuffled Objects (5 Objects, >90% Acc)",
        "rank": 21,
        "tier": "📦 Legacy Saturated",
        "tier_badge": "saturated",
        "frontier_accuracy": "> 90%",
        "year": 2022,
        "freshness": "BIG-Bench 2022",
        "category": "State Tracking",
        "mechanism": "Index Tracking",
        "description": "Swap 5 objects pairwise. Saturated.",
        "loader": lambda limit, offset: fetch_bbh_task("tracking_shuffled_objects_five_objects", limit=limit, offset=offset),
        "difficulty_score": 8,
    },
    "tracking_shuffled_objects_three_objects": {
        "id": "tracking_shuffled_objects_three_objects",
        "title": "BBH: Tracking Shuffled Objects (3 Objects)",
        "display_name": "[#22 • 📦 SATURATED] BBH: Tracking Shuffled Objects (3 Objects, >95% Acc)",
        "rank": 22,
        "tier": "📦 Legacy Saturated",
        "tier_badge": "saturated",
        "frontier_accuracy": "> 95%",
        "year": 2022,
        "freshness": "BIG-Bench 2022",
        "category": "State Tracking",
        "mechanism": "Index Tracking",
        "description": "Swap 3 objects pairwise. Completely saturated.",
        "loader": lambda limit, offset: fetch_bbh_task("tracking_shuffled_objects_three_objects", limit=limit, offset=offset),
        "difficulty_score": 5,
    },
    "ARC-Challenge": {
        "id": "ARC-Challenge",
        "title": "AI2 ARC-Challenge",
        "display_name": "[#23 • 📦 SATURATED] AI2 ARC-Challenge (Grade School Science, >95% Acc)",
        "rank": 23,
        "tier": "📦 Legacy Saturated",
        "tier_badge": "saturated",
        "frontier_accuracy": "> 95%",
        "year": 2018,
        "freshness": "AI2 2018 (Completely Solved)",
        "category": "Grade-School Science",
        "mechanism": "Direct Multiple Choice",
        "description": "Grade-school multiple choice science questions from 2018. Completely solved by all frontier LLMs.",
        "loader": lambda limit, offset: fetch_arc_challenge(limit=limit, offset=offset),
        "difficulty_score": 2,
    },
}


def get_sorted_benchmarks(sort_mode: str = "difficulty", tier_filter: Optional[str] = None) -> List[str]:
    """
    Returns benchmark IDs sorted according to sort_mode:
    - 'difficulty': Hardest first (Rank 1 -> 23)
    - 'difficulty_asc': Easiest first (Rank 23 -> 1)
    - 'newest': Fresh 2026 benchmarks first
    - 'name': Alphabetical by title
    Optionally filters by tier ('impossible', 'hard', 'moderate', 'saturated').
    """
    items = list(BENCHMARK_REGISTRY.values())
    
    if tier_filter and tier_filter != "all":
        items = [b for b in items if b.get("tier_badge") == tier_filter]
        
    if sort_mode == "difficulty":
        items.sort(key=lambda b: b.get("rank", 999))
    elif sort_mode == "difficulty_asc":
        items.sort(key=lambda b: -b.get("rank", 0))
    elif sort_mode == "newest":
        items.sort(key=lambda b: (-b.get("year", 0), b.get("rank", 999)))
    elif sort_mode == "name":
        items.sort(key=lambda b: b.get("title", ""))
        
    return [b["id"] for b in items]


def load_benchmark_problems(bench_key: str, limit: int = 100, offset: int = 0) -> List[Dict[str, Any]]:
    """Dispatches loading for any registered benchmark ID or subtask."""
    if bench_key in BENCHMARK_REGISTRY:
        return BENCHMARK_REGISTRY[bench_key]["loader"](limit, offset)
    elif bench_key in BBEH_TASKS:
        return fetch_bbeh_task(bench_key, limit=limit, offset=offset)
    elif bench_key in BBH_TASKS:
        return fetch_bbh_task(bench_key, limit=limit, offset=offset)
    else:
        raise ValueError(f"Unknown benchmark identifier: '{bench_key}'. Available: {list(BENCHMARK_REGISTRY.keys())}")


def get_results_csv_path(engine_mode: str = "full_combinator") -> Path:
    """Returns the dedicated CSV path for the given engine mode, seeding static CSV from legacy data if needed."""
    _ensure_cache_dir()
    if engine_mode == "static_two_stage":
        if not RESULTS_STATIC_CSV.exists() and RESULTS_CSV.exists():
            try:
                legacy_df = pd.read_csv(RESULTS_CSV)
                if "engine_mode" not in legacy_df.columns:
                    legacy_df.insert(1, "engine_mode", "static_two_stage")
                legacy_df.to_csv(RESULTS_STATIC_CSV, index=False)
            except Exception:
                pass
        return RESULTS_STATIC_CSV
    return RESULTS_COMBINATOR_CSV


def load_cumulative_results(engine_mode: str = "full_combinator") -> pd.DataFrame:
    """Loads existing cumulative evaluation results from mode-specific disk CSV with complete sanitization."""
    _ensure_cache_dir()
    target_csv = get_results_csv_path(engine_mode)
    if target_csv.exists():
        try:
            df = pd.read_csv(target_csv)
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
                    
            if "engine_mode" not in df.columns or df["engine_mode"].isnull().all():
                df["engine_mode"] = engine_mode
                
            # Sanitize NaNs so they never print literal 'nan' on screen
            df = df.fillna({
                "engine_mode": engine_mode,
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
                        "engine_mode": row.get("engine_mode", engine_mode),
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


def save_cumulative_results(df: pd.DataFrame, engine_mode: str = "full_combinator"):
    """Saves cumulative results DataFrame to mode-specific disk CSV."""
    _ensure_cache_dir()
    target_csv = get_results_csv_path(engine_mode)
    df.to_csv(target_csv, index=False)


def clear_cumulative_results(engine_mode: Optional[str] = None):
    """Clears the cumulative CSV file for the given engine mode, or all if None."""
    if engine_mode is not None:
        target_csv = get_results_csv_path(engine_mode)
        if target_csv.exists():
            target_csv.unlink()
    else:
        for p in [RESULTS_COMBINATOR_CSV, RESULTS_STATIC_CSV, RESULTS_CSV]:
            if p.exists():
                p.unlink()

