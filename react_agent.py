"""Generic Thought -> Action -> Observation loop (original code).

Structure, inspired by Yao et al. (2023): a *policy* proposes the next
block of text ("Thought: ...\\nAction: ..." or "...\\nFinal Answer: ..."),
the agent parses it, executes the named tool if present, appends the
observation, and repeats until a Final Answer or max_steps is reached.

Policies:
- OfflineScriptedPolicy: deterministic, rule-based, no API key needed.
  It inspects the task + observations so far and picks the next action.
- LLMPolicy: optional swap-in. Only used when LLM_API_KEY is set in the
  environment; it calls an OpenAI-compatible chat endpoint with urllib
  (stdlib). It is present as a code path but is NOT required or exercised
  by the demo/tests in this offline project.
"""
import json
import os
import re
import urllib.request


class MaxStepsExceeded(RuntimeError):
    pass


ACTION_RE = re.compile(r"Action:\s*([A-Za-z_][\w]*)\((.*)\)\s*$", re.DOTALL)


def parse_policy_text(text):
    """Parse one policy block into (thought, action, final_answer)."""
    thought, action, final = "", None, None
    for line in str(text).strip().splitlines():
        stripped = line.strip()
        if stripped.startswith("Thought:"):
            thought = stripped[len("Thought:"):].strip()
        elif stripped.startswith("Action:"):
            body = stripped[len("Action:"):].strip()
            m = ACTION_RE.match("Action: " + body) if body else None
            # ACTION_RE expects the prefix; simpler direct parse:
            m2 = re.match(r"([A-Za-z_][\w]*)\((.*)\)\s*$", body, re.DOTALL)
            if m2:
                action = (m2.group(1), m2.group(2).strip())
            else:
                action = (body, "")
        elif stripped.startswith("Final Answer:"):
            final = stripped[len("Final Answer:"):].strip()
    return thought, action, final


class OfflineScriptedPolicy:
    """Deterministic rule-based policy for the two bundled demo tasks.

    Rules (in order):
    1. If no search_docs observation exists yet, search the docs with a
       query derived from task keywords.
    2. Else if no calculator observation exists yet, extract the arithmetic
       expression mentioned in the task and calculate it.
    3. Else compose a Final Answer from the observed search + calc results.
    """

    def __init__(self, task):
        self.task = task

    def _observations(self, history):
        return [(h.get("action"), h.get("observation", "")) for h in history if h.get("observation")]

    def next_text(self, history):
        task = self.task
        obs = self._observations(history)
        search_obs = next((o for a, o in obs if a and a.startswith("search_docs")), None)
        calc_obs = next((o for a, o in obs if a and a.startswith("calculator")), None)

        if search_obs is None:
            if "battery" in task.lower():
                q = "battery reconditioning interval days"
            else:
                q = "launch review window days"
            return (f"Thought: I need a fact from the local docs first, so I will search them.\n"
                    f"Action: search_docs({q})")
        if calc_obs is None:
            expr = self._extract_expression(task)
            return (f"Thought: I have the doc fact. Now I will compute the arithmetic part.\n"
                    f"Action: calculator({expr})")
        # Both observations present -> final answer built from observations.
        days = re.search(r"(\d+)\s+days", search_obs)
        fact = days.group(0) if days else search_obs
        return (f"Thought: I have both the doc fact ({fact}) and the calculator result ({calc_obs}).\n"
                f"Final Answer: According to the local docs it is {fact}; "
                f"the calculator result is {calc_obs}.")

    @staticmethod
    def _extract_expression(task):
        # Prefer "Compute <expr> as a ..." / "Compute <expr>?" / "Compute <expr>."
        m = re.search(r"[Cc]ompute\s+(.+?)(?:\s+as a\b|\?|\.|$)", task)
        if m:
            return m.group(1).strip()
        m = re.search(r"\([^()]*[\d][^()]*\)", task)
        if m:
            return m.group(0)
        return "1 + 1"


class LLMPolicy:
    """Optional OpenAI-compatible policy. Requires LLM_API_KEY (and optionally
    LLM_BASE_URL). Not used unless configured; see get_policy()."""

    def __init__(self, task, api_key=None, base_url=None, model=None):
        self.task = task
        self.api_key = api_key or os.environ.get("LLM_API_KEY", "")
        self.base_url = (base_url or os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.model = model or os.environ.get("LLM_MODEL", "gpt-4o-mini")

    def next_text(self, history):
        transcript = "\n".join(
            f"Thought/Action/Observation so far: {h}" for h in history)
        prompt = (
            f"Task: {self.task}\n{transcript}\n"
            "Respond with either 'Thought: ...\\nAction: tool(arg)' or "
            "'Thought: ...\\nFinal Answer: ...'."
        )
        payload = json.dumps({
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
        }).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions", data=payload,
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {self.api_key}"})
        with urllib.request.urlopen(req, timeout=30) as resp:  # noqa: S310 - user-configured endpoint
            data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"]


def get_policy(task):
    """Use an LLM policy only if the operator explicitly configured one."""
    if os.environ.get("LLM_API_KEY"):
        return LLMPolicy(task)
    return OfflineScriptedPolicy(task)


def run_react(task, tools, policy=None, max_steps=8):
    """Run the Thought/Action/Observation loop.

    Returns (trace, final_answer). trace is a list of step dicts.
    Raises MaxStepsExceeded if no Final Answer arrives within max_steps
    tool actions -- this is the guard against infinite loops.
    Unknown tools do not crash the loop: they produce an error Observation.
    """
    policy = policy or get_policy(task)
    history = []
    trace = []
    for step in range(1, max_steps + 1):
        text = policy.next_text(history)
        thought, action, final = parse_policy_text(text)
        if final is not None:
            trace.append({"step": step, "thought": thought, "action": None,
                          "observation": None, "final_answer": final})
            return trace, final
        if action is None:
            obs = "Error: policy produced neither Action nor Final Answer."
            trace.append({"step": step, "thought": thought, "action": None,
                          "observation": obs, "final_answer": None})
            history.append({"thought": thought, "action": None, "observation": obs})
            continue
        tool_name, tool_arg = action
        action_str = f"{tool_name}({tool_arg})"
        if tool_name not in tools:
            obs = f"Error: unknown tool '{tool_name}'. Available tools: {', '.join(sorted(tools))}."
        else:
            try:
                obs = str(tools[tool_name](tool_arg))
            except Exception as exc:  # tool errors become observations, not crashes
                obs = f"Error: tool '{tool_name}' failed: {exc}"
        trace.append({"step": step, "thought": thought, "action": action_str,
                      "observation": obs, "final_answer": None})
        history.append({"thought": thought, "action": action_str, "observation": obs})
    raise MaxStepsExceeded(
        f"ReAct loop did not reach a Final Answer within max_steps={max_steps}; trace={trace}")
