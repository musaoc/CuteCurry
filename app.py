"""
app.py - Dual-LLM Category-Theoretic Reasoning Workbench

A Streamlit research evaluation workbench implementing David Budden's
proposal-check-execute architecture:
    R = Exec_B(Compile_A(Q), Q)
Decoupling structural typing and verification (A) from execution (B)
via a deterministic intermediate contract (Z_Q) and runtime kernel.
"""

import os
import time
import json
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

import importlib
import schema
try:
    importlib.reload(schema)
except Exception:
    pass
from schema import ReasoningContract, StaticContract

import pipeline
try:
    importlib.reload(pipeline)
except Exception:
    pass
from pipeline import (
    run_vanilla,
    compile_and_validate_contract,
    execute_contract,
    run_dual_pipeline,
    normalize_model_name,
)
from benchmark_data import BENCHMARK_PROBLEMS, get_benchmark_by_id
from benchmark_loader import (
    BBH_TASKS,
    BBEH_TASKS,
    BENCHMARK_REGISTRY,
    get_sorted_benchmarks,
    load_benchmark_problems,
    fetch_arc_challenge,
    fetch_bbh_task,
    fetch_bbeh_task,
    fetch_gsm_symbolic,
    fetch_gsm_noop,
    fetch_gpqa_diamond,
    fetch_mmlu_pro,
    fetch_aime,
    fetch_aime_2026,
    fetch_hmmt_feb_2026,
    fetch_math500,
    evaluate_prediction,
    load_cumulative_results,
    save_cumulative_results,
    clear_cumulative_results,
)

# Load environment variables from .env file
load_dotenv()

# Set page configuration
st.set_page_config(
    page_title="Dual-LLM Category-Theoretic Reasoning Engine",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Styling (Dark theme, sleek glassmorphism, accent badges)
st.markdown(
    """
    <style>
    /* Global styling */
    .stApp {
        background-color: #0d1117;
        color: #c9d1d9;
    }
    
    /* Header card */
    .hero-container {
        background: linear-gradient(135deg, #161b22 0%, #1f242c 100%);
        border: 1px solid #30363d;
        border-radius: 12px;
        padding: 24px 30px;
        margin-bottom: 24px;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.4);
    }
    .hero-title {
        font-size: 2.1rem;
        font-weight: 700;
        background: linear-gradient(90deg, #58a6ff 0%, #bc8cff 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 8px;
    }
    .hero-subtitle {
        color: #8b949e;
        font-size: 1.05rem;
        line-height: 1.5;
    }
    
    /* Metric & result cards */
    .result-card {
        background-color: #161b22;
        border: 1px solid #30363d;
        border-radius: 10px;
        padding: 18px;
        margin-bottom: 16px;
    }
    .result-card-vanilla {
        border-left: 4px solid #f85149;
    }
    .result-card-twostage {
        border-left: 4px solid #58a6ff;
    }
    
    /* Operation Badges */
    .badge {
        display: inline-block;
        padding: 3px 8px;
        font-size: 11px;
        font-weight: 600;
        border-radius: 6px;
        margin-right: 6px;
        margin-bottom: 6px;
    }
    .badge-seq { background-color: #1f6feb33; color: #58a6ff; border: 1px solid #1f6feb; }
    .badge-fan { background-color: #d2992233; color: #f2cc60; border: 1px solid #d29922; }
    .badge-reduce { background-color: #a371f733; color: #bc8cff; border: 1px solid #a371f7; }
    .badge-guard { background-color: #3fb95033; color: #3fb950; border: 1px solid #238636; }
    .badge-kernel { background-color: #238636; color: #ffffff; }
    .badge-tier-impossible { background-color: #f8514933; color: #ff7b72; border: 1px solid #f85149; font-weight: 700; }
    .badge-tier-hard { background-color: #d2992233; color: #f2cc60; border: 1px solid #d29922; font-weight: 600; }
    .badge-tier-moderate { background-color: #1f6feb33; color: #58a6ff; border: 1px solid #1f6feb; }
    .badge-tier-saturated { background-color: #21262d; color: #8b949e; border: 1px solid #30363d; }
    
    /* Invariant & Guard Box */
    .guard-box {
        background-color: #0d1117;
        border: 1px dashed #238636;
        border-radius: 8px;
        padding: 12px 16px;
        margin-top: 10px;
        margin-bottom: 12px;
    }
    .guard-title {
        color: #3fb950;
        font-weight: 600;
        font-size: 0.9rem;
        margin-bottom: 6px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# SIDEBAR CONTROLS
# -----------------------------------------------------------------------------
with st.sidebar:
    st.image(
        "https://raw.githubusercontent.com/google/material-design-icons/master/png/action/account_tree/materialicons/48dp/2x/baseline_account_tree_white_48dp.png",
        width=48,
    )
    st.markdown("### **Engine Configuration**")
    
    # 1. API Key Setup
    env_api_key = os.environ.get("GEMINI_API_KEY", "")
    api_key_input = st.text_input(
        "Gemini API Key",
        value=st.session_state.get("gemini_api_key", env_api_key),
        type="password",
        help="Reads from .env or your input. Never saved outside session.",
    )
    if api_key_input:
        st.session_state["gemini_api_key"] = api_key_input
        st.success("API Key Active", icon="🔑")
    else:
        st.warning("Please provide a Gemini API Key to run experiments.", icon="⚠️")
        
    api_key = st.session_state.get("gemini_api_key", "")
    
    st.divider()
    
    # 2. Model Selection
    st.markdown("#### **Model Selection**")
    available_models = [
        "gemma-4-31b-it",
        "gemma-4-26b-a4b-it",
        "gemini-3.8-flash",
        "gemini-3.7-flash",
        "gemini-3.6-flash",
        "gemini-3.5-flash",
        "gemini-3.5-flash-lite",
        "gemini-2.5-flash",
        "gemini-2.5-flash-lite",
        "gemini-flash-latest",
        "gemini-3.1-pro",
        "Custom Model ID...",
    ]
    
    selected_model_choice = st.selectbox(
        "Select Model Identifier",
        options=available_models,
        index=0,
        help="Gemma 4 open models (31B Dense, 26B MoE) and Frontier Gemini 3/2.5 families. You can also specify a custom ID.",
    )
    
    if selected_model_choice == "Custom Model ID...":
        custom_input = st.text_input("Enter Custom Model ID", value="gemma-4-31b-it", help="E.g. gemma-4-31b-it, gemma-4-26b-a4b-it, etc.")
        model_name = normalize_model_name(custom_input)
    else:
        model_name = normalize_model_name(selected_model_choice)
        
    st.divider()
    
    # 3. Temperature & Hyperparameter Controls
    st.markdown("#### **Decoding Temperatures**")
    temp_a = st.slider(
        "Model A (Compiler) Temp",
        min_value=0.0,
        max_value=1.0,
        value=0.1,
        step=0.05,
        help="Low temperature enforces deterministic specification synthesis without hallucinating answers.",
    )
    
    temp_b = st.slider(
        "Model B (Executor) Temp",
        min_value=0.0,
        max_value=1.0,
        value=0.4,
        step=0.05,
        help="Moderate temperature allows synthesis and execution under contract constraints.",
    )
    
    match_temp = st.checkbox(
        "Match Vanilla Temp to Model B",
        value=True,
        help="Ensures fair, controlled A/B testing so performance gains are strictly architectural.",
    )
    
    if match_temp:
        temp_vanilla = temp_b
        st.caption(f"Vanilla Temp locked to Model B: **{temp_vanilla}**")
    else:
        temp_vanilla = st.slider(
            "Vanilla Baseline Temp",
            min_value=0.0,
            max_value=1.0,
            value=0.4,
            step=0.05,
        )
        
    st.divider()
    
    # 4. Engine Architecture Selection
    st.markdown("#### **Engine Architecture**")
    engine_mode_label = st.radio(
        "Select Reasoning Architecture",
        options=[
            "Full Combinator (Real Fan-Out & Re-entry)",
            "Static Two-Stage (Single-Pass Contract)",
        ],
        index=0,
        help=(
            "• Full Combinator: Real concurrent branch workers (FAN), algebraic join (REDUCE), and runtime guard verification with bounded re-entry.\n\n"
            "• Static Two-Stage: The original proposal-check-execute engine where Model B executes Q guided by contract Z_Q in assistant context in a single pass."
        ),
    )
    engine_mode = "full_combinator" if "Full Combinator" in engine_mode_label else "static_two_stage"

# -----------------------------------------------------------------------------
# HERO HEADER
# -----------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-container">
        <div class="hero-title">Dual-LLM Category-Theoretic Reasoning Engine</div>
        <div class="hero-subtitle">
            A typed recurrent proposal–check–execute workbench implementing David Budden's
            (ex-Google DeepMind) architecture.
            Testing hypothesis: <b>R = Exec<sub>B</sub>(Compile<sub>A</sub>(Q), Q)</b> via a deterministic intermediate contract (Z<sub>Q</sub>) and runtime verification kernel.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# MAIN TABS
# -----------------------------------------------------------------------------
tab_play, tab_standard, tab_bench, tab_theory = st.tabs([
    "🔬 Interactive Dual Playground",
    "🎯 Standard & Frontier Benchmarks (Ranked by Difficulty)",
    "🧩 Deceptive Benchmark Suite (Custom)",
    "📐 Theoretical Foundations & Architecture",
])

# =============================================================================
# TAB 1: INTERACTIVE DUAL PLAYGROUND
# =============================================================================
with tab_play:
    st.markdown("### **Side-by-Side Reasoning Laboratory**")
    st.write(
        "Compare a vanilla single-shot Gemini LLM against the Two-Stage Proposal-Check-Execute engine. "
        "Select a benchmark preset or write your own multi-constraint reasoning task."
    )
    
    # Preset loader
    col_preset, col_clear = st.columns([4, 1])
    with col_preset:
        preset_names = ["-- Select a Benchmark Preset --"] + [f"{p['title']} ({p['category']})" for p in BENCHMARK_PROBLEMS]
        chosen_preset = st.selectbox("Quick Load Preset:", preset_names, index=0)
        
    default_prompt = ""
    if chosen_preset != "-- Select a Benchmark Preset --":
        matched_problem = next(p for p in BENCHMARK_PROBLEMS if f"{p['title']} ({p['category']})" == chosen_preset)
        default_prompt = matched_problem["query"]
        
    user_query = st.text_area(
        "Reasoning Query (Q):",
        value=default_prompt,
        height=170,
        placeholder="Enter a deceptive, multi-constraint, or counter-intuitive reasoning problem...",
    )
    
    run_btn = st.button("🚀 Run Dual Experiment", type="primary", use_container_width=True)
    
    if run_btn:
        if not api_key:
            st.error("Please provide a valid Gemini API Key in the sidebar.", icon="🚫")
        elif not user_query.strip():
            st.warning("Please enter a query before running the experiment.", icon="⚠️")
        else:
            mode_lbl = "Full Combinator" if engine_mode == "full_combinator" else "Static Two-Stage"
            with st.status(f"🚀 Executing Dual Experiment ({mode_lbl})...", expanded=True) as status_box:
                def live_playground_cb(msg: str):
                    try:
                        status_box.write(msg)
                    except Exception:
                        pass
                
                dual_result = run_dual_pipeline(
                    query=user_query,
                    model_name=model_name,
                    api_key=api_key,
                    temp_vanilla=temp_vanilla,
                    temp_a=temp_a,
                    temp_b=temp_b,
                    engine_mode=engine_mode,
                    status_callback=live_playground_cb,
                )
                status_box.update(label=f"✅ Dual Experiment Complete ({mode_lbl})", state="complete", expanded=False)
                
            # Side-by-Side Display
            col_vanilla, col_twostage = st.columns(2)
            
            # ---------------- LEFT COLUMN: VANILLA BASELINE ----------------
            with col_vanilla:
                st.markdown("#### **1. Vanilla Gemini (Single-Shot Baseline)**")
                v_res = dual_result["vanilla"]
                
                if v_res["success"]:
                    st.markdown(
                        f"""
                        <div class="result-card result-card-vanilla">
                            <span class="badge" style="background-color: #f8514933; color: #ff7b72; border: 1px solid #f85149;">Baseline Single-Turn</span>
                            <span class="badge" style="background-color: #21262d; color: #8b949e;">Latency: {v_res['latency']}s</span>
                            <span class="badge" style="background-color: #21262d; color: #8b949e;">Tokens: {v_res['tokens']['total_tokens']}</span>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    st.markdown("**Vanilla Output:**")
                    st.markdown(v_res["answer"])
                else:
                    st.error(f"Vanilla Execution Failed: {v_res['error']}")
                    
            # ---------------- RIGHT COLUMN: TWO-STAGE ENGINE ----------------
            with col_twostage:
                st.markdown("#### **2. Structured Engine (Budden Framework)**")
                ts_res = dual_result["two_stage"]
                stage_a = dual_result.get("stage_a", {})
                stage_b = dual_result.get("stage_b", dual_result.get("two_stage", {}))
                
                if stage_a.get("success", False):
                    contract: ReasoningContract = stage_a["contract"]
                    
                    mode_display = "Full Combinator" if engine_mode == "full_combinator" else "Static Two-Stage"
                    mode_badge = f'<span class="badge" style="background-color: #1f6feb33; color: #58a6ff; border: 1px solid #1f6feb;">Mode: {mode_display}</span>'
                    
                    reentry_count = ts_res.get("reentry_count", 0)
                    reentry_badge = f'<span class="badge" style="background-color: #3fb95033; color: #3fb950; border: 1px solid #238636;">Guard Verified (0 Re-entries)</span>' if reentry_count == 0 else f'<span class="badge" style="background-color: #d2992233; color: #f2cc60; border: 1px solid #d29922;">Bounded Re-entry: {reentry_count}</span>'
                    
                    st.markdown(
                        f"""
                        <div class="result-card result-card-twostage">
                            <span class="badge badge-kernel">Kernel Validated (Attempts: {stage_a['attempts']})</span>
                            {mode_badge}
                            {reentry_badge if engine_mode == 'full_combinator' else ''}
                            <span class="badge" style="background-color: #21262d; color: #8b949e;">Compile: {stage_a['latency']}s</span>
                            <span class="badge" style="background-color: #21262d; color: #8b949e;">Exec: {stage_b.get('execution_latency', 0.0)}s</span>
                            <span class="badge" style="background-color: #21262d; color: #8b949e;">Total: {ts_res['total_latency']}s</span>
                            <span class="badge" style="background-color: #21262d; color: #8b949e;">Tokens: {ts_res['tokens']['total_tokens']}</span>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    
                    # Program Operations Badges or Canonical Transformations
                    if hasattr(contract, "program") and contract.program:
                        st.markdown("**Synthesized Operations Program:**")
                        badge_html = ""
                        for i, step in enumerate(contract.program):
                            op_cls = f"badge-{step.op.lower()}"
                            badge_html += f'<span class="badge {op_cls}">Step {i+1}: {step.op}</span> '
                        st.markdown(badge_html, unsafe_allow_html=True)
                    elif hasattr(contract, "transformations") and contract.transformations:
                        st.markdown("**Essential Canonical Transformations:**")
                        trans_html = "".join([f"<li>{t}</li>" for t in contract.transformations])
                        st.markdown(f'<ul style="margin-bottom: 10px; padding-left: 20px; font-size: 0.9rem; color: #e6edf3;">{trans_html}</ul>', unsafe_allow_html=True)
                    
                    # Guards & Invariants Box
                    guards_list_html = "".join([f"<li>{g}</li>" for g in contract.guards])
                    st.markdown(
                        f"""
                        <div class="guard-box">
                            <div class="guard-title">🛡️ Deterministic Guards & Invariants:</div>
                            <ul style="margin-bottom: 0; padding-left: 20px; font-size: 0.9rem; color: #e6edf3;">
                                {guards_list_html}
                            </ul>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    
                    # Expandable Intermediate Contract Z_Q
                    with st.expander("🔍 Inspect Intermediate Contract (Z_Q JSON)", expanded=False):
                        st.json(contract.model_dump())
                        st.markdown(f"**Target Answer Type:** `{contract.answer_type}`")
                        if hasattr(contract, "goal") and hasattr(contract.goal, "success"):
                            st.markdown(f"**Success Criterion (Loss Function):** *{contract.goal.success}*")
                        st.markdown(f"**Render Format:** `{contract.render_format}`")
                        if hasattr(contract, "transformations") and contract.transformations:
                            st.markdown(f"**Canonical Transformations:** {contract.transformations}")
                        elif hasattr(contract, "givens"):
                            st.markdown(f"**Givens:** {contract.givens}")
                        st.markdown(f"**Identified Unknowns / Traps:** {contract.unknowns}")
                        
                    # Sequential Representation Morphisms (SEQ) Display
                    if ts_res.get("has_seq") and ts_res.get("seq_trace"):
                        seq_data = ts_res["seq_trace"]
                        with st.expander(f"🔄 Inspect Representation Morphisms (SEQ Transformations — {len(seq_data)} step{'s' if len(seq_data) > 1 else ''})", expanded=False):
                            st.caption("State transformations applied to the query representation prior to branching or execution ($Q \\xrightarrow{\\text{SEQ}} S_1$).")
                            for s_idx, s_item in enumerate(seq_data):
                                st.markdown(f"**Step {s_idx + 1}: Morphism `{s_item.get('action')}`**")
                                st.caption(f"Latency: {s_item.get('latency', 0.0)}s | Tokens: {s_item.get('tokens', {}).get('total_tokens', 0)}")
                                st.text_area(f"Transformed State {s_idx + 1}", value=s_item.get("transformed_state", ""), height=120, key=f"seq_state_{s_idx}")
                        
                    # Real Fan-Out & Branching Display
                    if ts_res.get("has_fan_out") and ts_res.get("fan_out"):
                        fan_data = ts_res["fan_out"]
                        with st.expander("🌿 Inspect Real Concurrent Fan-Out Branches (Parallel Workers)", expanded=True):
                            st.caption(f"⚡ Forked {len(fan_data.get('branches', []))} isolated worker calls in parallel ({fan_data.get('latency', 0.0)}s total)")
                            branch_cols = st.columns(len(fan_data.get("branches", [])))
                            for b_i, b_item in enumerate(fan_data.get("branches", [])):
                                with branch_cols[b_i]:
                                    st.markdown(f"**Branch {b_item.get('branch_idx', b_i+1)}: {b_item.get('branch_desc')}**")
                                    st.caption(f"Latency: {b_item.get('latency', 0.0)}s")
                                    st.info(b_item.get("answer", ""))
                                    
                    # Runtime Guard Verification & Bounded Re-entry Report
                    if ts_res.get("verification"):
                        v_rep = ts_res["verification"]
                        with st.expander("✅ Runtime Guard Verification & Invariant Report", expanded=False):
                            all_p = v_rep.get("all_passed", True)
                            if all_p:
                                st.success("All contract guards verified and satisfied.", icon="🛡️")
                            else:
                                st.warning("One or more guards required re-entry repair.", icon="⚠️")
                            for g_res in v_rep.get("results", []):
                                status_icon = "✅ PASS" if g_res.get("passed") else "❌ FAIL"
                                st.markdown(f"- **{status_icon}**: `{g_res.get('guard')}` — *{g_res.get('reason')}*")
                                
                    # Model B / REDUCE Deliberation Scratchpad (if present)
                    delib_text = stage_b.get("deliberation", "")
                    if delib_text:
                        with st.expander("💭 Inspect Internal Deliberation Scratchpad (Model B / REDUCE)", expanded=False):
                            st.markdown(delib_text)
                            
                    # Model B Final Answer
                    st.markdown("**Two-Stage Engine Output (Model B / Combinator Runtime):**")
                    st.markdown(stage_b["answer"])
                else:
                    st.error(f"Stage A Compilation / Kernel Verification Failed: {stage_a.get('error')}")

# =============================================================================
# TAB 2: STANDARD BENCHMARKS (ARC-CHALLENGE & BBH)
# =============================================================================
with tab_standard:
    st.markdown("### **Peer-Reviewed Reasoning Benchmarks (Ranked by Frontier Difficulty)**")
    st.write(
        "Evaluate the Two-Stage Proposal–Check–Execute engine against Vanilla Gemini on "
        "23 standard and frontier evaluation benchmarks, ordered from hardest (frontier impossible) to saturated. "
        "Includes Google DeepMind's **BBEH** (BIG-Bench Extra Hard), **AIME 2026** (Zero Contamination), "
        "and **HMMT February 2026**."
    )
    
    # Initialize session state for cumulative results and offsets
    if "benchmark_offsets" not in st.session_state:
        st.session_state["benchmark_offsets"] = {}
    
    # Difficulty Leaderboard Overview (Expandable Matrix)
    with st.expander("📊 Benchmark Difficulty Matrix & Frontier Sizing (All 23 Datasets)", expanded=False):
        st.markdown(
            """
            | Rank | Difficulty Tier | Benchmark | Year | Frontier Zero-Shot Acc | Core Mathematical / Category Mechanism |
            | :---: | :--- | :--- | :---: | :---: | :--- |
            | **#1** | 💀 **Frontier Impossible** | **HMMT Feb 2026** (Harvard-MIT Math) | 2026 | **< 10%** | Morphism Composition & Invariants |
            | **#2** | 💀 **Frontier Impossible** | **BBEH: Zebra Puzzles** (DeepMind CSP) | 2025 | **10 - 25%** | Relational Typing & Indexing Preservation |
            | **#3** | 💀 **Frontier Impossible** | **BBEH: Web of Lies** (DeepMind Truth Network) | 2025 | **15 - 30%** | Graph Invariants & Truth Valuation |
            | **#4** | 💀 **Frontier Impossible** | **BBEH: Multi-Step Arithmetic** (DeepMind) | 2025 | **20 - 35%** | Sequential Composition (SEQ) |
            | **#5** | 💀 **Frontier Impossible** | **BBEH: Tracking Shuffled Objects** | 2025 | **20 - 35%** | Coordinate Indexing & State Mutation |
            | **#6** | 💀 **Frontier Impossible** | **BBEH: Dyck Languages** (Hard Recursion) | 2025 | **25 - 40%** | Tree Recursion & Stack Morphisms |
            | **#7** | 🔥 **Frontier Hard** | **GSM-NoOp** (Adversarial Distractors) | 2024 | **40 - 65%** | Guard Filtering & Invariant Preservation |
            | **#8** | 🔥 **Frontier Hard** | **GPQA Diamond** (Google-Proof PhD Science) | 2023 | **55 - 65%** | Multi-Domain Relational Typing |
            | **#9** | 🔥 **Frontier Hard** | **AIME 2026** (Olympiad Math - Zero Contamination) | 2026 | **60 - 70%** | Combinatorics & Number Theory Morphisms |
            | **#10** | 🔥 **Frontier Hard** | **AIME 2025** (American Invitational Math) | 2025 | **60 - 73%** | Morphism Composition & Invariants |
            | **#11** | 🔥 **Frontier Hard** | **MATH-500 [Level 5]** (Olympiad Tier) | 2024 | **65 - 75%** | Multi-Step Mathematical Proofs |
            | **#12** | 🟡 **Moderate** | **MMLU-Pro** (10-Choice Reasoning) | 2024 | **70 - 80%** | Multi-Choice Deductive Typing |
            | **#13** | 🟡 **Moderate** | **AIME 2024** (Olympiad Math) | 2024 | **70 - 80%** | Morphism Composition |
            | **#14** | 🟡 **Moderate** | **GSM-Symbolic** (Apple ML Reasoning) | 2024 | **85 - 90%** | Symbolic Substitution & Typing |
            | **#15** | 📦 **Legacy Saturated** | **BBH: Tracking Shuffled Objects (7 Objects)** | 2022 | **75 - 85%** | Positional Indexing |
            | **#16** | 📦 **Legacy Saturated** | **BBH: Logical Deduction (3 Objects)** | 2022 | **> 85%** | Spatial Deduction |
            | **#17** | 📦 **Legacy Saturated** | **BBH: Dyck Languages** | 2022 | **> 85%** | Pushdown Automaton |
            | **#18** | 📦 **Legacy Saturated** | **BBH: Formal Fallacies** | 2022 | **> 85%** | Deductive Proof Invariant |
            | **#19** | 📦 **Legacy Saturated** | **BBH: Boolean Expressions** | 2022 | **> 90%** | Logic Reduction |
            | **#20** | 📦 **Legacy Saturated** | **BBH: Date Understanding** | 2022 | **> 90%** | Temporal Calculation |
            | **#21** | 📦 **Legacy Saturated** | **BBH: Tracking Shuffled Objects (5 Objects)** | 2022 | **> 90%** | Positional Indexing |
            | **#22** | 📦 **Legacy Saturated** | **BBH: Tracking Shuffled Objects (3 Objects)** | 2022 | **> 95%** | Positional Indexing |
            | **#23** | 📦 **Legacy Saturated** | **AI2 ARC-Challenge** (Grade School Science) | 2018 | **> 95%** | Direct Multiple Choice |
            """
        )
    
    # 1. Benchmark Selection & Quota Protection Controls
    st.markdown("#### **1. Benchmark & Free-Tier Batch Configuration**")
    
    col_filter_tier, col_sort_mode = st.columns([1, 1])
    with col_filter_tier:
        tier_filter = st.selectbox(
            "Filter Benchmarks by Tier",
            options=["all", "impossible", "hard", "moderate", "saturated"],
            format_func=lambda t: {
                "all": "🌐 All Difficulty Tiers (23 Benchmarks)",
                "impossible": "💀 Tier 1: Frontier Impossible (<20% Frontier Acc)",
                "hard": "🔥 Tier 2: Frontier Hard (20-65% Frontier Acc)",
                "moderate": "🟡 Tier 3: Moderate (65-85% Acc)",
                "saturated": "📦 Tier 4: Legacy Saturated (>85% Acc)",
            }[t],
            index=0,
            help="Filter between brand-new frontier benchmarks (BBEH, HMMT, AIME) and legacy benchmarks.",
        )
        
    with col_sort_mode:
        sort_mode = st.selectbox(
            "Sort Benchmarks Order",
            options=["difficulty", "newest", "name"],
            format_func=lambda s: {
                "difficulty": "🏆 Difficulty: Hardest First (Rank 1 -> 23)",
                "newest": "📅 Freshness: Newest First (2026 -> 2018)",
                "name": "🔤 Alphabetical by Name",
            }[s],
            index=0,
            help="Sort by difficulty ranking, release freshness, or alphabetical order.",
        )
        
    sorted_bench_keys = get_sorted_benchmarks(sort_mode=sort_mode, tier_filter=tier_filter)
    if not sorted_bench_keys:
        sorted_bench_keys = list(BENCHMARK_REGISTRY.keys())
        
    col_bench_sel, col_mode_sel, col_throttle = st.columns([3, 2, 2])
    
    with col_bench_sel:
        chosen_bench_key = st.selectbox(
            "Select Benchmark Dataset",
            options=sorted_bench_keys,
            format_func=lambda k: BENCHMARK_REGISTRY.get(k, {}).get("display_name", k),
            help="Select benchmark to test. Ranked from hardest frontier problems (HMMT, BBEH, AIME 2026) to legacy tasks.",
        )
        
    with col_mode_sel:
        batch_size = st.slider(
            "Batch Size (Safe for Free Tier)",
            min_value=1,
            max_value=10,
            value=3,
            step=1,
            help="Default of 3-5 problems produces ~9-15 API calls, safely below the 15 RPM free tier ceiling.",
        )
        
    with col_throttle:
        cooldown_delay = st.slider(
            "Inter-Call Throttle (seconds)",
            min_value=0.0,
            max_value=5.0,
            value=2.5,
            step=0.5,
            help="Sleep pause between questions to stay comfortably below 15 RPM.",
        )
        
    # Fetch problem pool for chosen benchmark
    chosen_meta = BENCHMARK_REGISTRY.get(chosen_bench_key, {})
    with st.spinner(f"Loading {chosen_meta.get('title', chosen_bench_key)} questions..."):
        try:
            problem_pool = load_benchmark_problems(chosen_bench_key, limit=100, offset=0)
        except Exception as e:
            st.error(f"Failed to fetch benchmark data: {e}")
            problem_pool = []
            
    bench_offset_key = f"{chosen_bench_key}_{engine_mode}"
    current_offset = st.session_state["benchmark_offsets"].get(bench_offset_key, 0)
    total_available = len(problem_pool)
    remaining = max(0, total_available - current_offset)
    
    # 2. Live Example Query & Ground Truth Preview Card with Difficulty Badges
    st.markdown("#### **2. Live Problem & Ground Truth Preview**")
    if problem_pool and current_offset < total_available:
        next_sample = problem_pool[current_offset]
        preview_title = next_sample.get("title", f"Problem #{current_offset + 1}")
        
        tier_cls = f"badge-tier-{chosen_meta.get('tier_badge', 'hard')}"
        
        with st.container():
            st.markdown(
                f"""
                <div style="background-color: #161b22; border: 1px solid #30363d; border-radius: 8px; padding: 16px; margin-bottom: 16px;">
                    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px; flex-wrap: wrap; gap: 8px;">
                        <span style="font-weight: 700; color: #58a6ff; font-size: 1.05rem;">📋 Next in Queue: {preview_title}</span>
                        <div>
                            <span class="badge {tier_cls}">Rank #{chosen_meta.get('rank', '?')}: {chosen_meta.get('tier', 'Unknown')}</span>
                            <span class="badge" style="background-color: #21262d; color: #f2cc60; border: 1px solid #d29922;">Frontier Acc: {chosen_meta.get('frontier_accuracy', 'N/A')}</span>
                            <span class="badge badge-kernel">Mechanism: {chosen_meta.get('mechanism', 'Category Theory')}</span>
                            <span style="background-color: #1f6feb33; color: #58a6ff; padding: 2px 8px; border-radius: 4px; font-size: 0.85rem; border: 1px solid #1f6feb;">
                                Index {current_offset + 1} of {total_available}
                            </span>
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )
            
            # Highlight injected distractor clause if present (GSM-NoOp)
            if next_sample.get("added_distractor"):
                st.markdown(
                    f"""
                    <div style="background-color: #261c10; border: 1px solid #d29922; border-radius: 6px; padding: 10px 14px; margin-bottom: 14px;">
                        <span style="color: #e3b341; font-weight: 700; font-size: 0.92rem;">⚠️ Injected Adversarial Distractor Clause (No-Op):</span>
                        <div style="color: #f0f6fc; font-style: italic; margin-top: 4px;">"{next_sample['added_distractor']}"</div>
                        <div style="color: #8b949e; font-size: 0.82rem; margin-top: 4px;">ℹ️ <b>Why Mathematically Irrelevant:</b> {next_sample.get('why_irrelevant', '')}</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
            
            col_prev_q, col_prev_gt = st.columns([3, 2])
            with col_prev_q:
                st.markdown("**📨 Exact Formatted Query Sent to LLM:**")
                st.code(next_sample["query"], language="text")
            with col_prev_gt:
                st.markdown("**🎯 Ground Truth & Evaluation Target:**")
                st.markdown(f"- **Expected Ground Truth Target:** `{next_sample['ground_truth']}`")
                if next_sample.get("valid_choices"):
                    st.markdown(f"- **Candidate Options:** `{', '.join(next_sample['valid_choices'])}`")
                if next_sample.get("category"):
                    st.markdown(f"- **Academic Discipline:** `{next_sample['category'].capitalize()}`")
                elif chosen_meta.get("category"):
                    st.markdown(f"- **Problem Domain:** `{chosen_meta['category']}`")
                st.markdown(f"- **Difficulty Tier:** `{chosen_meta.get('tier', 'Standard')}` (Frontier Score: **{chosen_meta.get('frontier_accuracy', 'N/A')}**)")
                st.markdown(f"- **Freshness / Origin:** `{chosen_meta.get('freshness', 'Public')}`")
                
                if "gsm" in chosen_bench_key or "aime" in chosen_bench_key or "math500" in chosen_bench_key or "arithmetic" in chosen_bench_key or "hmmt" in chosen_bench_key:
                    eval_method = "Numerical / LaTeX Symbolic Equivalence"
                elif "dyck" in chosen_bench_key:
                    eval_method = "Bracket Sequence Grammar Matcher"
                elif "web_of_lies" in chosen_bench_key:
                    eval_method = "Comma-Separated Truth Sequence Matcher"
                elif next_sample.get("valid_choices"):
                    eval_method = "Exact Option Letter Regex Extractor"
                else:
                    eval_method = "Direct Exact/Substring Matcher"
                st.markdown(f"- **Evaluation Metric:** `{eval_method}`")
                st.caption("Verbatim outputs of all models are preserved and exported in full JSON.")
    else:
        st.info(f"All {total_available} loaded questions for this benchmark have been evaluated!")
        
    # 3. Action Buttons
    col_act1, col_act2, col_act3, col_act4 = st.columns([2, 2, 2, 2])
    with col_act1:
        run_batch_btn = st.button(
            f"▶ Run Next Batch ({min(batch_size, remaining)} Items)",
            type="primary",
            use_container_width=True,
            disabled=(remaining == 0 or not api_key),
        )
    with col_act2:
        run_all_btn = st.button(
            f"⚡ Run All Remaining ({remaining} Items)",
            use_container_width=True,
            disabled=(remaining == 0 or not api_key),
            help="Runs all remaining questions with throttle pacing.",
        )
    with col_act3:
        if st.button("🔄 Reset Current Benchmark Index", use_container_width=True):
            st.session_state["benchmark_offsets"][bench_offset_key] = 0
            st.rerun()
    with col_act4:
        mode_label_short = "Combinator" if engine_mode == "full_combinator" else "Simple Two-Stage"
        if st.button(f"🗑️ Clear {mode_label_short} Data", use_container_width=True):
            clear_cumulative_results(engine_mode=engine_mode)
            st.session_state["benchmark_offsets"][bench_offset_key] = 0
            st.rerun()

    # 4. Execution Engine
    if run_batch_btn or run_all_btn:
        if not api_key:
            st.error("Please provide a Gemini API Key in the sidebar.", icon="🚫")
        else:
            count_to_run = min(batch_size, remaining) if run_batch_btn else remaining
            batch_slice = problem_pool[current_offset : current_offset + count_to_run]
            
            progress_bar = st.progress(0, text="Initializing batch evaluation...")
            status_text = st.empty()
            mode_lbl = "Combinator" if engine_mode == "full_combinator" else "Simple Two-Stage"
            
            new_rows = []
            for b_idx, prob in enumerate(batch_slice):
                current_prob_num = current_offset + b_idx + 1
                progress_bar.progress(
                    (b_idx) / count_to_run,
                    text=f"Evaluating #{current_prob_num}/{total_available}: {prob['title']}...",
                )
                
                with st.status(
                    f"⚡ Problem #{current_prob_num}/{total_available}: {prob['title']} [{mode_lbl}]",
                    expanded=True,
                ) as prob_status:
                    def live_batch_cb(msg: str):
                        try:
                            prob_status.write(msg)
                        except Exception:
                            pass
                    
                    dual_res = run_dual_pipeline(
                        query=prob["query"],
                        model_name=model_name,
                        api_key=api_key,
                        temp_vanilla=temp_vanilla,
                        temp_a=temp_a,
                        temp_b=temp_b,
                        engine_mode=engine_mode,
                        status_callback=live_batch_cb,
                    )
                    
                    v_ans = dual_res["vanilla"].get("answer", "")
                    ts_ans = dual_res["two_stage"].get("answer", "")
                    v_err = dual_res["vanilla"].get("error")
                    stage_a = dual_res.get("stage_a", {})
                    stage_b = dual_res.get("stage_b", dual_res.get("two_stage", {}))
                    ts_err = stage_a.get("error") or stage_b.get("error")
                    
                    gt = prob["ground_truth"]
                    v_choices = prob.get("valid_choices")
                    options = prob.get("options")
                    
                    v_corr, v_choice = evaluate_prediction(v_ans, gt, v_choices, options)
                    ts_corr, ts_choice = evaluate_prediction(ts_ans, gt, v_choices, options)
                    
                    contract = stage_a.get("contract")
                    steps_count = len(contract.program) if (contract and hasattr(contract, "program")) else (len(contract.steps) if (contract and hasattr(contract, "steps")) else 0)
                    contract_json = contract.model_dump_json(indent=2) if (contract and hasattr(contract, "model_dump_json")) else ""
                    
                    v_status = "PASS" if v_corr else ("ERROR" if (v_err or not v_ans) else "FAIL")
                    ts_status = "PASS" if ts_corr else ("ERROR" if (ts_err or not ts_ans) else "FAIL")
                    
                    if ts_status == "PASS":
                        prob_status.update(
                            label=f"✅ #{current_prob_num}: {prob['title']} — PASS (Vanilla: {v_status}, Two-Stage: {ts_status})",
                            state="complete",
                            expanded=False,
                        )
                    elif ts_status == "FAIL":
                        prob_status.update(
                            label=f"❌ #{current_prob_num}: {prob['title']} — Two-Stage Failed (Vanilla: {v_status})",
                            state="error",
                            expanded=True,
                        )
                    else:
                        prob_status.update(
                            label=f"⚠️ #{current_prob_num}: {prob['title']} — Error: {ts_err}",
                            state="error",
                            expanded=True,
                        )
                
                full_ts_payload = {
                    "stage_a": {
                        "success": stage_a.get("success", False),
                        "attempts": stage_a.get("attempts", 1),
                        "compiler_latency_sec": stage_a.get("latency", 0.0),
                        "compiler_tokens": stage_a.get("tokens", {}),
                        "contract": contract.model_dump() if (contract and hasattr(contract, "model_dump")) else None,
                        "validation_history": stage_a.get("validation_history", []),
                        "error": stage_a.get("error"),
                    },
                    "stage_b": {
                        "success": stage_b.get("success", False),
                        "executor_latency_sec": stage_b.get("execution_latency", 0.0),
                        "executor_tokens": stage_b.get("tokens", {}),
                        "raw_answer": ts_ans,
                        "error": stage_b.get("error"),
                    },
                    "total_latency_sec": dual_res["two_stage"].get("total_latency", 0.0),
                    "total_tokens": dual_res["two_stage"]["tokens"].get("total_tokens", 0),
                    "extracted_choice": ts_choice,
                    "status": ts_status,
                }
                
                new_rows.append({
                    "timestamp": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "engine_mode": engine_mode,
                    "benchmark": chosen_bench_key,
                    "problem_id": prob["id"],
                    "question": prob["query"],
                    "ground_truth": gt,
                    "vanilla_status": v_status,
                    "vanilla_extracted_choice": v_choice,
                    "vanilla_raw_output": v_ans if v_ans else f"[API Error: {v_err}]",
                    "twostage_status": ts_status,
                    "twostage_extracted_choice": ts_choice,
                    "stage_b_raw_output": ts_ans if ts_ans else f"[Execution Error: {ts_err}]",
                    "twostage_full_json": json.dumps(dual_res["two_stage"].get("multi_llm_json", full_ts_payload), default=str, indent=2),
                    "stage_a_contract_json": contract_json,
                    "kernel_status": "PASS" if stage_a.get("success") else "REJECTED",
                    "kernel_attempts": stage_a.get("attempts", 1),
                    "compiler_steps": steps_count,
                    "vanilla_latency_sec": dual_res["vanilla"].get("latency", 0.0),
                    "twostage_latency_sec": dual_res["two_stage"].get("total_latency", 0.0),
                    "vanilla_total_tokens": dual_res["vanilla"]["tokens"].get("total_tokens", 0),
                    "twostage_total_tokens": dual_res["two_stage"]["tokens"].get("total_tokens", 0),
                    "vanilla_error": str(v_err) if v_err else "",
                    "twostage_error": str(ts_err) if ts_err else "",
                })
                
                # Quota Protection: Pacing delay between questions
                if cooldown_delay > 0 and b_idx < len(batch_slice) - 1:
                    status_text.caption(f"⏳ Cooldown pause ({cooldown_delay}s) to safeguard Gemini Free Tier RPM...")
                    time.sleep(cooldown_delay)
                    
            progress_bar.progress(1.0, text="Batch execution completed!")
            status_text.empty()
            
            # Update cumulative results for current engine mode
            new_df = pd.DataFrame(new_rows)
            current_mode_df = load_cumulative_results(engine_mode=engine_mode)
            updated_df = pd.concat([current_mode_df, new_df], ignore_index=True)
            save_cumulative_results(updated_df, engine_mode=engine_mode)
            
            # Update benchmark offset for this benchmark and mode
            st.session_state["benchmark_offsets"][bench_offset_key] = current_offset + count_to_run
            st.success(f"Successfully evaluated {len(new_rows)} problem(s) in {mode_lbl} mode with full answer logging!", icon="✅")
            st.rerun()

    # 5. Cumulative Analytics & Metrics Scorecard (Pandas Powered)
    st.markdown("---")
    st.markdown("#### **3. Cumulative Evaluation Scorecard & Data Viewer**")
    
    col_view_sel, col_view_info = st.columns([3, 4])
    with col_view_sel:
        view_mode_choice = st.selectbox(
            "Select Evaluation Results Dataset to View:",
            options=[
                "Complex Combinator (full_combinator)",
                "Simple Two-Stage (static_two_stage)",
            ],
            index=0 if engine_mode == "full_combinator" else 1,
            help="Switch between Complex Combinator and Simple Two-Stage cumulative records.",
        )
        active_view_mode = "full_combinator" if "full_combinator" in view_mode_choice else "static_two_stage"
        
    cum_df = load_cumulative_results(engine_mode=active_view_mode)
    
    with col_view_info:
        active_csv_name = "eval_results_combinator.csv" if active_view_mode == "full_combinator" else "eval_results_static.csv"
        st.caption(
            f"📁 Showing dataset from `data/benchmarks/{active_csv_name}` ({len(cum_df)} records stored)."
        )
    
    if not cum_df.empty:
        total_evals = len(cum_df)
        
        # Calculate Pass/Fail metrics
        if "vanilla_status" in cum_df.columns:
            v_correct_total = int((cum_df["vanilla_status"].astype(str).str.upper() == "PASS").sum())
        else:
            v_correct_total = int(cum_df.get("vanilla_correct", 0).sum())
            
        if "twostage_status" in cum_df.columns:
            ts_correct_total = int((cum_df["twostage_status"].astype(str).str.upper() == "PASS").sum())
        else:
            ts_correct_total = int(cum_df.get("twostage_correct", 0).sum())
            
        v_acc = (v_correct_total / total_evals) * 100 if total_evals > 0 else 0.0
        ts_acc = (ts_correct_total / total_evals) * 100 if total_evals > 0 else 0.0
        delta_acc = ts_acc - v_acc
        
        lat_col_v = "vanilla_latency_sec" if "vanilla_latency_sec" in cum_df.columns else "vanilla_latency"
        lat_col_ts = "twostage_latency_sec" if "twostage_latency_sec" in cum_df.columns else "twostage_latency"
        avg_v_lat = cum_df[lat_col_v].dropna().replace(0, float('nan')).mean()
        avg_ts_lat = cum_df[lat_col_ts].dropna().replace(0, float('nan')).mean()
        avg_v_lat_str = f"{avg_v_lat:.1f}s" if pd.notna(avg_v_lat) else "N/A"
        avg_ts_lat_str = f"{avg_ts_lat:.1f}s" if pd.notna(avg_ts_lat) else "N/A"
        
        tok_col_v = "vanilla_total_tokens" if "vanilla_total_tokens" in cum_df.columns else "vanilla_tokens"
        tok_col_ts = "twostage_total_tokens" if "twostage_total_tokens" in cum_df.columns else "twostage_tokens"
        avg_v_tok = cum_df[tok_col_v].dropna().replace(0, float('nan')).mean()
        avg_ts_tok = cum_df[tok_col_ts].dropna().replace(0, float('nan')).mean()
        
        m_col1, m_col2, m_col3, m_col4, m_col5 = st.columns(5)
        with m_col1:
            st.metric("Total Questions", f"{total_evals}")
        with m_col2:
            st.metric("Vanilla Accuracy", f"{v_acc:.1f}%", f"{v_correct_total}/{total_evals} correct")
        with m_col3:
            st.metric("Two-Stage Accuracy", f"{ts_acc:.1f}%", f"{ts_correct_total}/{total_evals} correct")
        with m_col4:
            st.metric("Accuracy Advantage (Δ)", f"{delta_acc:+.1f}%", delta_color="normal" if delta_acc >= 0 else "inverse")
        with m_col5:
            st.metric("Latency Ratio", f"{avg_ts_lat_str} vs {avg_v_lat_str}", help="Average Two-Stage latency vs Vanilla latency")
            
        # Display Interactive Cumulative Table with Full Answers
        st.markdown("##### **Cumulative Evaluation Records (Full Answers Included in CSV)**")
        display_cols = [
            "benchmark",
            "problem_id",
            "ground_truth",
            "vanilla_extracted_choice",
            "vanilla_status",
            "twostage_extracted_choice",
            "twostage_status",
            lat_col_v,
            lat_col_ts,
            "vanilla_raw_output",
            "stage_b_raw_output",
        ]
        available_display_cols = [c for c in display_cols if c in cum_df.columns]
        st.dataframe(cum_df[available_display_cols], use_container_width=True)
        
        # CSV Download Option (All detailed columns including Model A JSON contract)
        csv_data = cum_df.to_csv(index=False).encode("utf-8")
        mode_file_suffix = "combinator" if active_view_mode == "full_combinator" else "static"
        mode_btn_label = "Combinator" if active_view_mode == "full_combinator" else "Simple Two-Stage"
        st.download_button(
            label=f"📥 Download {mode_btn_label} CSV (Full Answers & Contracts)",
            data=csv_data,
            file_name=f"gemini_eval_{mode_file_suffix}.csv",
            mime="text/csv",
            help="Exports all columns including complete prompt, ground truth, Vanilla text, Model A contract JSON, and Model B text.",
        )
        
        # Deep Diagnostic Drilldown
        st.markdown("##### **Deep Case-by-Case Inspector**")
        for r_idx, row in cum_df.iterrows():
            v_stat = str(row.get("vanilla_status", "")).strip().upper()
            ts_stat = str(row.get("twostage_status", "")).strip().upper()
            
            v_badge = "✅ PASS" if v_stat == "PASS" else ("⚠️ ERROR" if v_stat == "ERROR" else "❌ FAIL")
            ts_badge = "✅ PASS" if ts_stat == "PASS" else ("⚠️ ERROR" if ts_stat == "ERROR" else "❌ FAIL")
            
            with st.expander(
                f"#{r_idx+1} [{row.get('benchmark', '')}]: {row.get('problem_id', '')} | Vanilla: {v_badge} | Two-Stage: {ts_badge}",
                expanded=False
            ):
                q_text = row.get("question") or row.get("question_preview") or ""
                st.markdown(f"**Question:**\n```text\n{q_text}\n```")
                st.markdown(f"**Ground Truth Target:** `{row.get('ground_truth', '')}`")
                
                col_d_v, col_d_ts = st.columns(2)
                with col_d_v:
                    v_choice = row.get("vanilla_extracted_choice") or row.get("vanilla_choice") or "Unparsed"
                    st.markdown(f"**Vanilla Model Output (Choice: `{v_choice}` | {v_badge})**")
                    
                    ans_v = row.get("vanilla_raw_output") or row.get("vanilla_full_answer") or row.get("vanilla_raw")
                    if pd.isna(ans_v) or str(ans_v).strip() == "" or str(ans_v).lower() == "nan":
                        ans_v = "[No response recorded]"
                    st.code(str(ans_v), language="text")
                    
                    lat_v = row.get("vanilla_latency_sec") if pd.notna(row.get("vanilla_latency_sec")) else row.get("vanilla_latency", 0)
                    lat_v_num = float(lat_v) if (pd.notna(lat_v) and str(lat_v).lower() != "nan" and float(lat_v) > 0) else None
                    lat_v_label = f"{lat_v_num:.2f}s" if lat_v_num is not None else "N/A"
                    
                    tok_v = row.get("vanilla_total_tokens") if pd.notna(row.get("vanilla_total_tokens")) else row.get("vanilla_tokens", 0)
                    tok_v_num = int(float(tok_v)) if (pd.notna(tok_v) and str(tok_v).lower() != "nan" and float(tok_v) > 0) else None
                    tok_v_label = f"{tok_v_num}" if tok_v_num is not None else "N/A"
                    
                    st.caption(f"Latency: {lat_v_label} | Tokens: {tok_v_label}")
                    
                    v_err = row.get("vanilla_error")
                    if pd.notna(v_err) and str(v_err).strip() and str(v_err).lower() not in ["nan", "none"]:
                        st.error(f"Error: {v_err}")
                        
                with col_d_ts:
                    ts_choice = row.get("twostage_extracted_choice") or row.get("twostage_choice") or "Unparsed"
                    st.markdown(f"**Two-Stage Engine Output (Choice: `{ts_choice}` | {ts_badge})**")
                    
                    ans_ts = row.get("stage_b_raw_output") or row.get("stage_b_full_answer") or row.get("twostage_raw")
                    if pd.isna(ans_ts) or str(ans_ts).strip() == "" or str(ans_ts).lower() == "nan":
                        ans_ts = "[No response recorded]"
                    st.code(str(ans_ts), language="text")
                    
                    lat_ts = row.get("twostage_latency_sec") if pd.notna(row.get("twostage_latency_sec")) else row.get("twostage_latency", 0)
                    lat_ts_num = float(lat_ts) if (pd.notna(lat_ts) and str(lat_ts).lower() != "nan" and float(lat_ts) > 0) else None
                    lat_ts_label = f"{lat_ts_num:.2f}s" if lat_ts_num is not None else "N/A"
                    
                    tok_ts = row.get("twostage_total_tokens") if pd.notna(row.get("twostage_total_tokens")) else row.get("twostage_tokens", 0)
                    tok_ts_num = int(float(tok_ts)) if (pd.notna(tok_ts) and str(tok_ts).lower() != "nan" and float(tok_ts) > 0) else None
                    tok_ts_label = f"{tok_ts_num}" if tok_ts_num is not None else "N/A"
                    
                    steps = row.get("compiler_steps", 0)
                    steps_num = int(float(steps)) if (pd.notna(steps) and str(steps).lower() != "nan") else 0
                    
                    st.caption(f"Total Latency: {lat_ts_label} | Total Tokens: {tok_ts_label} | Steps: {steps_num}")
                    
                    ts_err = row.get("twostage_error")
                    if pd.notna(ts_err) and str(ts_err).strip() and str(ts_err).lower() not in ["nan", "none"]:
                        st.error(f"Error: {ts_err}")
                        
                # Model A Reasoning Contract Inspector
                contract_json = row.get("stage_a_contract_json")
                if pd.notna(contract_json) and str(contract_json).strip() and str(contract_json).lower() not in ["nan", "none", "{}"]:
                    with st.expander("🔍 Inspect Model A Reasoning Contract (Z_Q)", expanded=False):
                        k_status = row.get("kernel_status", "PASS")
                        k_att = row.get("kernel_attempts", 1)
                        st.markdown(f"- **Kernel Status:** `{k_status}` ({k_att} attempt(s))")
                        st.code(str(contract_json), language="json")
                        
                # Complete Two-Stage Payload JSON (User explicitly requested!)
                full_json = row.get("twostage_full_json")
                if pd.notna(full_json) and str(full_json).strip() and str(full_json).lower() not in ["nan", "none", "{}"]:
                    with st.expander("📦 Complete Two-Stage Execution JSON (All LLM Outputs & Traces)", expanded=False):
                        st.code(str(full_json), language="json")
    else:
        active_mode_name = "Complex Combinator" if active_view_mode == "full_combinator" else "Simple Two-Stage"
        st.info(f"No evaluated records found yet for **{active_mode_name}**. Select this mode in the sidebar and click 'Run Next Batch' above!")

# =============================================================================
# TAB 3: DECEPTIVE BENCHMARK SUITE (CUSTOM)
# =============================================================================
with tab_bench:
    st.markdown("### **Deceptive Reasoning Benchmark Suite (Custom Handcrafted)**")
    st.write(
        "Five adversarial, multi-constraint problems where single-shot LLMs systematically hallucinate, "
        "drop constraints, or succumb to intuitive traps."
    )
    
    col_bench_btn, col_bench_info = st.columns([2, 4])
    with col_bench_btn:
        run_benchmarks = st.button("⚡ Run Full Benchmark Suite (All 5)", type="primary", use_container_width=True)
        
    # Benchmark Storage in Session State
    if "benchmark_results" not in st.session_state:
        st.session_state["benchmark_results"] = None
        
    if run_benchmarks:
        if not api_key:
            st.error("Please provide a Gemini API Key in the sidebar.", icon="🚫")
        else:
            bench_results = []
            progress_bar = st.progress(0, text="Initializing benchmark runs...")
            
            for idx, problem in enumerate(BENCHMARK_PROBLEMS):
                progress_bar.progress(
                    (idx) / len(BENCHMARK_PROBLEMS),
                    text=f"Evaluating Problem {idx+1}/{len(BENCHMARK_PROBLEMS)}: {problem['title']}...",
                )
                
                with st.status(
                    f"⚡ Problem #{idx+1}/{len(BENCHMARK_PROBLEMS)}: {problem['title']} [{engine_mode}]",
                    expanded=True,
                ) as p_status:
                    def live_tab3_cb(msg: str):
                        try:
                            p_status.write(msg)
                        except Exception:
                            pass
                        
                    dual_res = run_dual_pipeline(
                        query=problem["query"],
                        model_name=model_name,
                        api_key=api_key,
                        temp_vanilla=temp_vanilla,
                        temp_a=temp_a,
                        temp_b=temp_b,
                        engine_mode=engine_mode,
                        status_callback=live_tab3_cb,
                    )
                    p_status.update(label=f"✅ #{idx+1}: {problem['title']} completed", state="complete", expanded=False)
                
                bench_results.append({
                    "problem": problem,
                    "result": dual_res,
                })
                
            progress_bar.progress(1.0, text="All benchmarks completed!")
            st.session_state["benchmark_results"] = bench_results
            st.success("Benchmark evaluation completed!", icon="✅")
            
    # Display Benchmark Cards or Results
    if st.session_state["benchmark_results"] is not None:
        st.markdown("#### **Evaluation Results & Comparison Summary**")
        
        summary_rows = []
        for item in st.session_state["benchmark_results"]:
            prob = item["problem"]
            res = item["result"]
            summary_rows.append({
                "Problem": prob.get("title", ""),
                "Category": prob.get("category", ""),
                "Vanilla Latency": f"{res.get('vanilla', {}).get('latency', 0.0)}s",
                "Two-Stage Latency": f"{res.get('two_stage', {}).get('total_latency', 0.0)}s",
                "Kernel Status": f"Pass ({res.get('stage_a', {}).get('attempts', 1)} att.)",
                "Vanilla Tokens": res.get("vanilla", {}).get("tokens", {}).get("total_tokens", 0),
                "Two-Stage Tokens": res.get("two_stage", {}).get("tokens", {}).get("total_tokens", 0),
            })
        st.dataframe(pd.DataFrame(summary_rows), use_container_width=True)
        
        st.divider()
        st.markdown("#### **Deep Case-by-Case Diagnostic Inspector**")
        
        for idx, item in enumerate(st.session_state["benchmark_results"]):
            prob = item["problem"]
            res = item["result"]
            v_ans = res.get("vanilla", {}).get("answer", "")
            ts_ans = res.get("two_stage", {}).get("answer", "")
            contract = res.get("stage_a", {}).get("contract")
            
            with st.expander(f"📌 Case {idx+1}: {prob['title']} ({prob['category']})", expanded=(idx == 0)):
                st.markdown(f"**Query:**\n{prob['query']}")
                st.markdown(f"**Ground Truth:**\n{prob['ground_truth']}")
                st.info(f"**Trap Analysis:**\n{prob['trap_explanation']}")
                
                col_b_v, col_b_ts = st.columns(2)
                with col_b_v:
                    st.markdown("**Vanilla Output:**")
                    st.markdown(f"```text\n{v_ans}\n```")
                with col_b_ts:
                    st.markdown("**Two-Stage Output (Model B):**")
                    st.markdown(f"```text\n{ts_ans}\n```")
                    if contract:
                        st.markdown("**Guards Enforced by Kernel:**")
                        for g in contract.guards:
                            st.markdown(f"- `{g}`")
    else:
        st.markdown("#### **Benchmark Test Cases Overview**")
        for idx, problem in enumerate(BENCHMARK_PROBLEMS):
            with st.expander(f"Test Case {idx+1}: {problem['title']} — {problem['category']}"):
                st.markdown(f"**Problem Query:**\n{problem['query']}")
                st.markdown(f"**Ground Truth:**\n{problem['ground_truth']}")
                st.caption(f"**Known LLM Failure Mode:** {problem['trap_explanation']}")

# =============================================================================
# TAB 3: THEORETICAL FOUNDATIONS & ARCHITECTURE
# =============================================================================
with tab_theory:
    st.markdown("### **Theoretical Foundations: Budden's Proposal–Check–Execute Architecture**")
    
    st.markdown(
        r"""
        #### **1. Mathematical Formalism**
        $$\begin{aligned}
        Q &\xrightarrow{\text{Compiler } \phi} Z_Q \\
        (Z_Q, Q) &\xrightarrow{\text{Executor } \psi} R \\
        R &= \operatorname{Exec}_{\psi}\bigl(\operatorname{Compile}_{\phi}(Q), Q\bigr)
        \end{aligned}$$
        
        * $Z_Q$ is a **typed reasoning contract**, not a candidate answer.
        * Model A ($\phi$) partially applies the computation by currying the problem's structural typing and invariants.
        * The **Deterministic Kernel** acts as a typechecker and invariant verifier, enforcing:
          * Operation bound: $|\operatorname{Program}| \le 5$
          * Guard obligation: $\exists \, \text{GUARD} \in \operatorname{Program} \lor |\operatorname{Guards}| > 0$
          * Conclusion leakage prevention: $\operatorname{LossFunction}(Q) \text{ defined, NOT } \arg\min$
        * Model B ($\psi$) completes the application against the untouched, authoritative $Q$.
        """
    )
    
    st.divider()
    
    st.markdown("#### **2. Reasoning Algebra Combinators**")
    st.markdown(
        """
        | Combinator | Category-Theoretic Role | Purpose in Reasoning |
        | :--- | :--- | :--- |
        | **`SEQ`** | Dependent morphism | Sequential steps with data dependencies |
        | **`FAN`** | Coproduct / Fork | Parallel hypotheses, piecewise intervals, or candidate branches |
        | **`REDUCE`** | Co-equalizer / Join | Synthesizes across branches, joins intervals, evaluates boundary limits |
        | **`GUARD`** | Predicate / Invariant | Decisive falsification test, conservation law, or cycle check |
        """
    )
    
    st.divider()
    
    st.markdown("#### **3. Why This Generalizes: Canonical Combinator Pipelines**")
    st.markdown(
        """
        | Query Domain | Typical Atoms Chosen by Model A | Canonical Combinator Pipeline |
        | :--- | :--- | :--- |
        | **Mathematics** | formalize, derive, substitute | `SEQ → GUARD` |
        | **Programming** | specify, implement, test | `SEQ → FAN → GUARD` |
        | **Decisions** | enumerate options, score sensitivities | `FAN → REDUCE` |
        | **Causal Questions** | rival hypotheses, predictions, confounders | `FAN → GUARD → REDUCE` |
        | **Research** | claims, evidence needs, source conflicts | `FAN → REDUCE → GUARD` |
        | **Planning** | dependencies, constraints, failure modes | `SEQ → GUARD` |
        """
    )
    
    st.divider()
    
    st.markdown("#### **4. Active Recall Check: Assistant Context vs System Prompt**")
    st.info(
        """
        **Architectural Question:**
        *Notice that Model B receives the intermediate representation (Z_Q) inside an `<execution_specification>` block marked with the role `assistant` (or `model` turn in Gemini), while the original prompt is passed with the role `user`.*
        *What dangerous behavior in Model B are we preventing by setting the role to `assistant` rather than `system`?*
        
        **Answer:**
        If $Z_Q$ were injected into the `system` prompt, it would inherit immutable developer authority.
        If Compiler Model A hallucinated a false constraint, missed an invariant, or introduced an invalid axiom, an executor treating $Z_Q$ as `system` would be forced to follow those flawed instructions over the user's actual question $Q$.
        
        By passing $Z_Q$ as an `assistant` turn, the architecture establishes that $Z_Q$ is a **fallible proposed computation**, subordinate to the authoritative user query $Q$ and developer policy.
        Model B is explicitly instructed to treat it as advisory (*"use what is useful, repair what is flawed"*), allowing Model B to execute the structured steps while retaining the epistemic autonomy to self-correct any flaws in $Z_Q$.
        """
    )
