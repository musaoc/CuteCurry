"""
app.py - Dual-LLM Category-Theoretic Reasoning Workbench

A Streamlit research evaluation workbench implementing David Budden's
proposal-check-execute architecture:
    R = Exec_B(Compile_A(Q), Q)
Decoupling structural typing and verification (A) from execution (B)
via a deterministic intermediate contract (Z_Q) and runtime kernel.
"""

import os
import json
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from schema import ReasoningContract
from pipeline import (
    run_vanilla,
    compile_and_validate_contract,
    execute_contract,
    run_dual_pipeline,
)
from benchmark_data import BENCHMARK_PROBLEMS, get_benchmark_by_id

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
        "gemini-3.8-flash",
        "gemini-3.7-flash",
        "gemini-3.6-flash",
        "gemini-3.5-flash",
        "gemini-3.5-flash-lite",
        "gemini-3.1-pro",
        "gemini-2.5-pro",
        "gemini-2.5-flash",
        "gemini-2.5-flash-lite",
        "Custom Model ID...",
    ]
    
    selected_model_choice = st.selectbox(
        "Select Model Identifier",
        options=available_models,
        index=0,
        help="Frontier Gemini 3 and 2.5 families. You can also specify a custom ID.",
    )
    
    if selected_model_choice == "Custom Model ID...":
        model_name = st.text_input("Enter Custom Model ID", value="gemini-3.8-flash")
    else:
        model_name = selected_model_choice
        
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
tab_play, tab_bench, tab_theory = st.tabs([
    "🔬 Interactive Dual Playground",
    "📊 Deceptive Benchmark Suite",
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
            with st.spinner("Executing Dual Experiment (Vanilla Baseline & Two-Stage Engine)..."):
                dual_result = run_dual_pipeline(
                    query=user_query,
                    model_name=model_name,
                    api_key=api_key,
                    temp_vanilla=temp_vanilla,
                    temp_a=temp_a,
                    temp_b=temp_b,
                )
                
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
                st.markdown("#### **2. Two-Stage Engine (Budden Proposal–Check–Execute)**")
                ts_res = dual_result["two_stage"]
                stage_a = dual_result["stage_a"]
                stage_b = dual_result["stage_b"]
                
                if stage_a["success"]:
                    contract: ReasoningContract = stage_a["contract"]
                    
                    st.markdown(
                        f"""
                        <div class="result-card result-card-twostage">
                            <span class="badge badge-kernel">Kernel Validated (Attempts: {stage_a['attempts']})</span>
                            <span class="badge" style="background-color: #21262d; color: #8b949e;">Compile: {stage_a['latency']}s</span>
                            <span class="badge" style="background-color: #21262d; color: #8b949e;">Exec: {stage_b.get('execution_latency', 0.0)}s</span>
                            <span class="badge" style="background-color: #21262d; color: #8b949e;">Total: {ts_res['total_latency']}s</span>
                            <span class="badge" style="background-color: #21262d; color: #8b949e;">Tokens: {ts_res['tokens']['total_tokens']}</span>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    
                    # Program Operations Badges
                    st.markdown("**Synthesized Operations Program:**")
                    badge_html = ""
                    for i, step in enumerate(contract.program):
                        op_cls = f"badge-{step.op.lower()}"
                        badge_html += f'<span class="badge {op_cls}">Step {i+1}: {step.op}</span> '
                    st.markdown(badge_html, unsafe_allow_html=True)
                    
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
                        st.markdown(f"**Givens:** {contract.givens}")
                        st.markdown(f"**Identified Unknowns / Traps:** {contract.unknowns}")
                        
                    # Model B Final Answer
                    st.markdown("**Two-Stage Engine Output (Model B):**")
                    st.markdown(stage_b["answer"])
                else:
                    st.error(f"Stage A Compilation / Kernel Verification Failed: {stage_a.get('error')}")

# =============================================================================
# TAB 2: DECEPTIVE BENCHMARK SUITE
# =============================================================================
with tab_bench:
    st.markdown("### **Deceptive Reasoning Benchmark Suite**")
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
                
                dual_res = run_dual_pipeline(
                    query=problem["query"],
                    model_name=model_name,
                    api_key=api_key,
                    temp_vanilla=temp_vanilla,
                    temp_a=temp_a,
                    temp_b=temp_b,
                )
                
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
                "Problem": prob["title"],
                "Category": prob["category"],
                "Vanilla Latency": f"{res['vanilla']['latency']}s",
                "Two-Stage Latency": f"{res['two_stage']['total_latency']}s",
                "Kernel Status": f"Pass ({res['stage_a']['attempts']} att.)",
                "Vanilla Tokens": res["vanilla"]["tokens"]["total_tokens"],
                "Two-Stage Tokens": res["two_stage"]["tokens"]["total_tokens"],
            })
        st.dataframe(pd.DataFrame(summary_rows), use_container_width=True)
        
        st.divider()
        st.markdown("#### **Deep Case-by-Case Diagnostic Inspector**")
        
        for idx, item in enumerate(st.session_state["benchmark_results"]):
            prob = item["problem"]
            res = item["result"]
            v_ans = res["vanilla"]["answer"]
            ts_ans = res["two_stage"]["answer"]
            contract: ReasoningContract = res["stage_a"]["contract"]
            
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
