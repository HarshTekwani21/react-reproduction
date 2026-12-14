"""ReAct demo (original code; inspired by Yao et al. 2023).

Runs the generic Thought/Action/Observation loop on two scripted tasks
with a deterministic offline policy (no LLM key needed). If LLM_API_KEY
is set in the environment, get_policy() swaps in the LLMPolicy code path.
Trace is saved to outputs/react_trace.json.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from react_agent import OfflineScriptedPolicy, run_react, get_policy  # noqa: E402
from tools import build_registry  # noqa: E402

TASKS = [
    ("task1_launch",
     "According to the local docs, how many days is the standard launch "
     "review window? Compute (2026 - 2019) * 3 + 5 as a cross-check.",
     ["14 days", "26"]),
    ("task2_battery",
     "According to the local docs, every how many days should a stored "
     "battery be reconditioned? Compute 96 / 12 + 4 as a cross-check.",
     ["90 days", "12"]),
]


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    tools = build_registry(os.path.join(here, "docs"))
    using_llm = bool(os.environ.get("LLM_API_KEY"))
    print(f"Policy: {'LLMPolicy (LLM_API_KEY set)' if using_llm else 'OfflineScriptedPolicy (deterministic, no API key)'}")

    results = []
    for task_id, task, expected_fragments in TASKS:
        policy = get_policy(task) if using_llm else OfflineScriptedPolicy(task)
        print(f"\n--- {task_id}: {task}")
        trace, final = run_react(task, tools, policy=policy, max_steps=8)
        for s in trace:
            if s["final_answer"] is not None:
                print(f"  step {s['step']}: Thought: {s['thought']}")
                print(f"           Final Answer: {s['final_answer']}")
            else:
                print(f"  step {s['step']}: Thought: {s['thought']}")
                print(f"           Action: {s['action']}")
                print(f"           Observation: {s['observation']}")
        ok = all(frag in final for frag in expected_fragments)
        print(f"  verdict: {'PASS' if ok else 'FAIL'} (expected fragments {expected_fragments})")
        results.append({"task_id": task_id, "task": task, "trace": trace,
                        "final_answer": final, "expected_fragments": expected_fragments,
                        "pass": ok})
        assert ok, f"{task_id} failed: {final!r} missing {expected_fragments}"

    out_dir = os.path.join(here, "outputs")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "react_trace.json")
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved trace: {path}")
    print("ReAct demo passed: both tasks reached a Final Answer with correct facts.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
