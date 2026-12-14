import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from react_agent import (  # noqa: E402
    MaxStepsExceeded,
    OfflineScriptedPolicy,
    parse_policy_text,
    run_react,
)
from tools import build_registry, safe_calculate  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DOCS = os.path.join(HERE, "..", "docs")


class TestReAct(unittest.TestCase):
    def setUp(self):
        self.tools = build_registry(DOCS)

    def test_calculator_correct(self):
        self.assertEqual(safe_calculate("(2026 - 2019) * 3 + 5"), "26")
        self.assertEqual(safe_calculate("96 / 12 + 4"), "12")
        self.assertEqual(safe_calculate("2 ** 10"), "1024")
        self.assertEqual(safe_calculate("-5 + 3"), "-2")

    def test_calculator_rejects_code(self):
        with self.assertRaises(Exception):
            safe_calculate("__import__('os').system('echo hi')")
        with self.assertRaises(Exception):
            safe_calculate("x + 1")

    def test_loop_terminates_with_final_answer(self):
        task = ("According to the local docs, how many days is the standard "
                "launch review window? Compute (2026 - 2019) * 3 + 5 as a cross-check.")
        trace, final = run_react(task, self.tools, policy=OfflineScriptedPolicy(task), max_steps=8)
        self.assertIn("14 days", final)
        self.assertIn("26", final)
        self.assertEqual(trace[-1]["final_answer"], final)
        self.assertTrue(any(s["action"] and s["action"].startswith("search_docs") for s in trace))
        self.assertTrue(any(s["action"] and s["action"].startswith("calculator") for s in trace))

    def test_battery_task(self):
        task = ("According to the local docs, every how many days should a stored "
                "battery be reconditioned? Compute 96 / 12 + 4 as a cross-check.")
        _, final = run_react(task, self.tools, policy=OfflineScriptedPolicy(task), max_steps=8)
        self.assertIn("90 days", final)
        self.assertIn("12", final)

    def test_unknown_tool_handled_gracefully(self):
        class BadPolicy:
            def __init__(self):
                self.calls = 0

            def next_text(self, history):
                self.calls += 1
                if self.calls == 1:
                    return "Thought: try a bogus tool\nAction: does_not_exist(hello)"
                return "Thought: recover\nFinal Answer: recovered gracefully"

        trace, final = run_react("anything", self.tools, policy=BadPolicy(), max_steps=5)
        self.assertEqual(final, "recovered gracefully")
        self.assertIn("unknown tool", trace[0]["observation"])

    def test_max_steps_guard_triggers(self):
        class AlwaysActPolicy:
            def next_text(self, history):
                return "Thought: loop forever\nAction: calculator(1 + 1)"

        with self.assertRaises(MaxStepsExceeded):
            run_react("anything", self.tools, policy=AlwaysActPolicy(), max_steps=3)

    def test_parser(self):
        thought, action, final = parse_policy_text(
            "Thought: hi\nAction: calculator((2 + 3) * 4)")
        self.assertEqual(thought, "hi")
        self.assertEqual(action, ("calculator", "(2 + 3) * 4"))
        self.assertIsNone(final)
        _, _, final2 = parse_policy_text("Thought: done\nFinal Answer: 42")
        self.assertEqual(final2, "42")

    def test_search_docs(self):
        obs = self.tools["search_docs"]("launch review window")
        self.assertIn("launch_operations.txt", obs)
        self.assertIn("14 days", obs)


if __name__ == "__main__":
    unittest.main(verbosity=2)
