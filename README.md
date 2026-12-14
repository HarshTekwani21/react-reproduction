# ReAct Reproduction (original code)

[![CI](https://github.com/HarshTekwani21/react-reproduction/actions/workflows/ci.yml/badge.svg)](https://github.com/HarshTekwani21/react-reproduction/actions/workflows/ci.yml) [![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## Install

Python 3.10+, standard library only (no runtime dependencies). Clone and run:

```bash
python -m pytest -q    # 8 tests
python main.py         # run both demo tasks, traces -> outputs/react_trace.json
```

Optional dev tools: `pip install pytest ruff`.

## Paper
- **Title:** ReAct: Synergizing Reasoning and Acting in Language Models
- **Authors:** Shunyu Yao, Jeffrey Zhao, Dian Yu, Nan Du, Izhak Shafran, Karthik Narasimhan, Yuan Cao
- **Year:** 2023 (ICLR; arXiv Oct 2022)
- **arXiv:** https://arxiv.org/abs/2210.03629 (arXiv:2210.03629)

## Official repo (authors' code — not copied here)
- https://github.com/ysymyth/ReAct — verified by web search. (Note: it is
  `ysymyth/ReAct`, not `princeton-nlp/ReAct`.)
- Project site: https://react-lm.github.io

> This subproject is a 100% original educational reproduction. No code was
> copied from the official repo; only the paper's protocol was followed.

## What this reproduction covers / simplifies
- **Covers:** the generic ReAct loop — parse `Thought:` / `Action:` /
  `Final Answer:` lines, dispatch to a tool registry, feed the
  `Observation:` back to the policy, repeat with a `max_steps` guard
  (`MaxStepsExceeded`). Unknown tools and tool errors become error
  observations instead of crashes.
- **Tools (stdlib only):** a safe AST-walking `calculator` (no `eval()`)
  and `search_docs` over three short original documents in `docs/`.
- **Policy:** a deterministic offline rule-based policy
  (`OfflineScriptedPolicy`) — search first, then compute the expression
  named in the task, then compose the final answer from the actual
  observations. No LLM key needed. An `LLMPolicy` code path
  (OpenAI-compatible endpoint via `urllib`) is present and is selected by
  `get_policy()` only when `LLM_API_KEY` (and optionally `LLM_BASE_URL`)
  is set in the environment; it is not exercised offline.
- **Simplifies:** two scripted demo tasks over bundled toy docs instead
  of HotpotQA/ALFWorld/Wiki environments and few-shot LLM prompting.

## Run
```bash
python main.py
python tests/test_smoke.py   # or: python -m pytest tests/test_smoke.py
```
Output: step-by-step traces to stdout and `outputs/react_trace.json`.

## Observed results
Both tasks terminate with a Final Answer in 3 steps:

1. **Launch task** — search returns the 14-day window from
   `launch_operations.txt`; calculator `(2026 - 2019) * 3 + 5` → `26`.
   Final: *"According to the local docs it is 14 days; the calculator
   result is 26."* **PASS**
2. **Battery task** — search returns the 90-day interval from
   `battery_care.txt`; calculator `96 / 12 + 4` → `12`.
   Final: *"... it is 90 days; the calculator result is 12."* **PASS**

Tests also verify: calculator correctness and rejection of code
injection, unknown-tool recovery, parser behaviour, and that the
max-steps guard raises after 3 non-terminating actions.
