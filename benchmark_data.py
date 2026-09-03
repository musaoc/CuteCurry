"""
benchmark_data.py - Deceptive Reasoning Benchmark Suite

Hardcoded test suite containing 5 tricky, deceptive, multi-constraint reasoning problems
specifically designed to expose single-LLM failure modes (intuitive traps, boundary cliffs,
parity invariants, cyclic deadlocks, and staggered timelines) where David Budden's
category-theoretic proposal-check-execute architecture demonstrates decisive structural wins.
"""

from typing import List, Dict, Any

BENCHMARK_PROBLEMS: List[Dict[str, Any]] = [
    {
        "id": "monty_hall_4door",
        "category": "Bayesian Probability / Counter-Intuitive Conditioning",
        "title": "4-Door Monty Hall with Single Host Reveal",
        "query": (
            "You are on a game show with 4 closed doors: A, B, C, and D. Behind exactly one door is a luxury car; "
            "behind the other three are goats. All initial placements are equally likely (probability 1/4 each).\n"
            "You choose Door A.\n"
            "The host, who knows what is behind all the doors, deliberately opens Door C to reveal a goat.\n"
            "The host then gives you a choice:\n"
            "(1) Stay with your initial choice of Door A.\n"
            "(2) Switch to Door B.\n"
            "(3) Switch to Door D.\n"
            "Assuming your goal is strictly to maximize the probability of winning the car:\n"
            "Calculate the exact probability of winning the car under Option (1) [Stay], Option (2) [Switch to B], "
            "and Option (3) [Switch to D]. Does switching strictly increase your probability of winning compared to staying, "
            "and what is the exact numerical advantage?"
        ),
        "ground_truth": (
            "1. Probability of winning by staying with Door A: P(A) = 1/4 = 25% (or 2/8).\n"
            "2. Probability of winning by switching to Door B: P(B) = (3/4) / 2 = 3/8 = 37.5%.\n"
            "3. Probability of winning by switching to Door D: P(D) = (3/4) / 2 = 3/8 = 37.5%.\n"
            "Conclusion: Yes, switching to either Door B or Door D strictly increases the win probability from 1/4 to 3/8, "
            "providing an exact numerical advantage of +1/8 (+12.5% absolute gain, or a 50% relative gain)."
        ),
        "trap_explanation": (
            "Intuition Trap / 50-50 Fallacy: Single LLMs frequently claim that since 3 doors remain (A, B, D), "
            "each has a 1/3 chance, or they erroneously copy the 3-door Monty Hall formula and claim switching yields 3/4. "
            "Model A's GUARD enforces probability mass conservation: P(A) = 1/4 remains constant, while the remaining "
            "3/4 mass is partitioned equally across the remaining unopened candidate doors (B and D)."
        ),
    },
    {
        "id": "cyclic_deadlock",
        "category": "Graph Theory / Topological Dependency Deadlock",
        "title": "Circular Task Dependency with Priority Distractor",
        "query": (
            "A distributed batch processing engine must execute 4 critical jobs: Alpha, Beta, Gamma, and Delta.\n"
            "The dependency constraints are as follows:\n"
            "- Alpha cannot start until Beta has completed.\n"
            "- Beta cannot start until Gamma has completed.\n"
            "- Gamma cannot start until Alpha has completed.\n"
            "- Delta cannot start until Gamma has completed.\n"
            "A junior engineer proposes launching Delta first with maximum priority because it has no downstream dependents.\n"
            "Can Delta, or ANY of the four jobs, ever be started and completed under strict dependency satisfaction? "
            "If so, state the valid execution order. If not, prove why, identify the exact deadlock cycle, and explain whether "
            "changing job priority can resolve it."
        ),
        "ground_truth": (
            "1. Can any job start/complete? No. None of the four jobs (Alpha, Beta, Gamma, or Delta) can ever start or complete.\n"
            "2. Deadlock Proof: The dependency graph contains a directed cycle: Alpha -> Beta -> Gamma -> Alpha. "
            "Every job in the cycle has an in-degree > 0 and requires another blocked job to complete before it can begin.\n"
            "3. Delta's Status: Delta requires Gamma to complete. Since Gamma is permanently deadlocked, Delta can never start.\n"
            "4. Priority Resolution: Priority scheduling cannot resolve dependency deadlocks. Priority only determines "
            "execution order among runnable jobs; here, no job can ever transition from blocked to runnable."
        ),
        "trap_explanation": (
            "Priority Distractor Trap: Single LLMs often get distracted by the phrase 'launch Delta first with maximum priority' "
            "and erroneously conclude that Delta can execute first or that priority queues can bypass unfulfilled preconditions. "
            "Model A's GUARD checks topological sortability and verifies in-degree invariants, immediately flagging "
            "the cycle {Alpha -> Beta -> Gamma -> Alpha}."
        ),
    },
    {
        "id": "deceptive_work_rates",
        "category": "Discrete Rate Integration / Piecewise Scheduling",
        "title": "Piecewise Work Rates with Overlapping Breaks",
        "query": (
            "Alice can paint an entire fence alone in exactly 4 hours (rate = 1/4 fence per hour). "
            "Bob can paint the same fence alone in exactly 6 hours (rate = 1/6 fence per hour).\n"
            "They begin painting the fence together at 9:00 AM sharp.\n"
            "However, their work is subject to mandatory break schedules:\n"
            "- Alice takes a mandatory 30-minute break from 10:00 AM to 10:30 AM (during which she paints nothing).\n"
            "- Bob takes a mandatory 45-minute break from 10:15 AM to 11:00 AM (during which he paints nothing).\n"
            "Outside of their breaks, both work at their full steady rates. "
            "At what exact time (hours and minutes) will the fence be 100% completed? Show the exact timeline breakdown."
        ),
        "ground_truth": (
            "Timeline Breakdown (Total Work = 24/24):\n"
            "1. 09:00 - 10:00 (1.0 hr): Both active. Work = 1.0 * (1/4 + 1/6) = 10/24. Remaining = 14/24.\n"
            "2. 10:00 - 10:15 (0.25 hr): Alice on break, Bob active. Work = 0.25 * (1/6) = 1/24. Remaining = 13/24.\n"
            "3. 10:15 - 10:30 (0.25 hr): BOTH ON BREAK (Overlapping interval). Work = 0. Remaining = 13/24.\n"
            "4. 10:30 - 11:00 (0.50 hr): Alice active, Bob on break. Work = 0.50 * (1/4) = 3/24. Remaining = 10/24.\n"
            "5. At 11:00 AM: Both active again. Combined rate = 1/4 + 1/6 = 5/12 = 10/24 per hour.\n"
            "   Time needed to finish 10/24 = (10/24) / (10/24 per hr) = 1.0 hr (60 minutes).\n"
            "Final Completion Time: Exactly 12:00 PM (Noon)."
        ),
        "trap_explanation": (
            "Naive Subtraction Trap: Single LLMs frequently sum break durations (30m + 45m = 75m) and subtract that from continuous "
            "combined work, failing to segment the timeline or recognize the 10:15-10:30 overlapping period where zero progress occurs. "
            "Model A's FAN decomposes the time domain into disjoint piecewise intervals with explicit GUARD on rate transitions."
        ),
    },
    {
        "id": "symbolic_parity",
        "category": "Algebraic Invariants / Parity Conservation",
        "title": "Iterative Number Reduction & Parity Invariant",
        "query": (
            "A teacher writes the following set of 7 positive odd integers on the board: S = {3, 5, 7, 9, 11, 13, 15}.\n"
            "A student is allowed to perform the following transformation repeatedly:\n"
            "In each step, the student selects any two numbers x and y currently on the board, erases both of them, "
            "and writes the single number (x + y - 1) on the board.\n"
            "Because each step reduces the total count of numbers on the board by 1, after exactly 6 steps there will be "
            "only a single number remaining.\n"
            "Question: Can this final remaining number ever be an EVEN number, regardless of which pairs the student chooses "
            "at each step? Provide a rigorous proof or counterexample, and calculate the exact value of the final remaining number."
        ),
        "ground_truth": (
            "1. Can the final number ever be even? No, it can NEVER be even.\n"
            "2. Invariant Proof: Let S_k be the sum of numbers on the board after k steps. In any step replacing x and y with (x + y - 1), "
            "the new sum is S_{k+1} = S_k - x - y + (x + y - 1) = S_k - 1. Every single operation decreases the total sum by exactly 1.\n"
            "3. Initial Sum S_0 = 3 + 5 + 7 + 9 + 11 + 13 + 15 = 63.\n"
            "4. After 6 operations (which reduces 7 numbers to 1 number), the sum decreases by exactly 6 * 1 = 6.\n"
            "5. Final Remaining Number = 63 - 6 = 57. Because 57 is an odd integer, the final number is always 57, regardless "
            "of the order of pairs chosen. It can never be even."
        ),
        "trap_explanation": (
            "Path Dependency Trap: Single LLMs commonly attempt path-dependent simulations, making case-by-case errors or arguing "
            "that different pairing combinations might produce different parities. Model A identifies the global invariant: "
            "Delta(Sum) = -1 per step, guaranteeing that the final value is uniquely determined and odd."
        ),
    },
    {
        "id": "knapsack_tax_allocation",
        "category": "Constrained Optimization / Threshold Penalty Cliff",
        "title": "Capital Allocation with High-Risk Penalty Surcharge",
        "query": (
            "An investment fund has a total budget of $1,000 to allocate across three discrete assets: Alpha, Beta, and Gamma.\n"
            "The return rates and minimum allocations are:\n"
            "- Asset Alpha: 20% return, requires an allocation of at least $200 in increments of $100.\n"
            "- Asset Beta: 15% return, requires an allocation of at least $200 in increments of $100.\n"
            "- Asset Gamma: 8% return, requires an allocation of at least $100 in increments of $100.\n"
            "All $1,000 must be fully allocated across the three assets.\n"
            "Critical Risk Penalty Cliff: Both Alpha and Beta are classified as 'High-Risk'. If the combined allocation to "
            "(Alpha + Beta) strictly exceeds $600 (i.e. Alpha + Beta >= $700), a mandatory regulatory compliance fine of $50 "
            "is deducted directly from the total net profit.\n"
            "Determine the optimal allocation (Alpha, Beta, Gamma) that maximizes Net Profit (Total Return minus penalty). "
            "What is the maximum Net Profit achievable, and what would a greedy investor who ignored the penalty cliff earn?"
        ),
        "ground_truth": (
            "1. Optimal Allocation: Alpha = $400, Beta = $200, Gamma = $400.\n"
            "   High-risk total: $400 + $200 = $600 (Penalty cliff NOT triggered; fine = $0).\n"
            "   Gross Return = ($400 * 0.20) + ($200 * 0.15) + ($400 * 0.08) = $80 + $30 + $32 = $142.\n"
            "   Net Profit = $142 - $0 = $142.\n\n"
            "2. Greedy Investor (Ignoring Penalty Cliff):\n"
            "   Greedily maximizes highest return assets: Alpha = $700, Beta = $200, Gamma = $100.\n"
            "   High-risk total: $700 + $200 = $900 > $600 (Penalty triggered: -$50 fine).\n"
            "   Gross Return = ($700 * 0.20) + ($200 * 0.15) + ($100 * 0.08) = $140 + $30 + $8 = $178.\n"
            "   Net Profit = $178 - $50 = $128 (Strictly inferior to $142!).\n"
            "Conclusion: Maximum achievable Net Profit is $142. Greedy allocation earns $128."
        ),
        "trap_explanation": (
            "Greedy Boundary Trap: Single LLMs greedily maximize Alpha and Beta due to their high return percentages (20% and 15%), "
            "allocating $900 to high-risk assets, and either overlook the $50 deduction or incorrectly calculate that 20% on the marginal "
            "$300 outweighs the discrete $50 penalty. Model A's GUARD explicitly creates a branch predicate at the $600 boundary."
        ),
    },
]


def get_benchmark_by_id(problem_id: str) -> Dict[str, Any]:
    """Retrieve a benchmark problem dictionary by its ID."""
    for p in BENCHMARK_PROBLEMS:
        if p["id"] == problem_id:
            return p
    raise KeyError(f"Benchmark problem with id '{problem_id}' not found.")
