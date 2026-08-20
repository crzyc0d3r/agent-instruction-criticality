# agent-instruction-criticality

A small, fully offline lab that demonstrates **criticality levels for agent
instructions**: annotate each behavioral guideline with `LOW`, `MEDIUM`, or
`HIGH` criticality, and let the runtime enforce each level differently
instead of treating every instruction in the prompt identically.

## Why

There is a fundamental tension in production agent design: the more strictly
you enforce an instruction, the more contextual nuance you sacrifice. Some
rules are non-negotiable (compliance disclosures, "never recommend
medication"), while others are gentle suggestions ("mention the loyalty
program", "keep a friendly tone"). Most agent architectures give every
instruction the same weight, forcing you to choose between a robotic agent
that is strict about everything and a flexible agent that occasionally drops
critical rules. And simply *emphasizing* an instruction inside the prompt
does not solve this — its mere presence already biases the model, and
emphasis just stacks more bias on top.

This project implements the alternative pattern popularized by the
open-source [Parlant](https://github.com/emcie-co/parlant) framework:

1. **Guidelines carry an explicit criticality level** (`LOW` / `MEDIUM` /
   `HIGH`), declared at `create_guideline(...)` time.
2. **Generation is structured as an Attentive Reasoning Query (ARQ)**
   ([arXiv:2503.03669](https://arxiv.org/abs/2503.03669)): instead of
   reasoning freely, the model walks through explicit checkpoints that
   reference each active guideline before emitting its final response.
3. **Verification and repair depend on the level.** `HIGH` guidelines are
   verified after every generation and repaired with an explicit MUST-FIX
   regeneration — with a safe templated fallback if the model keeps failing.
   `MEDIUM` guidelines get one repair attempt, then degrade to a logged
   warning. `LOW` guidelines are soft hints that are never enforced.

The demo runs a pharmacy/retail support agent against a deliberately
*imperfectly obedient* mock model, so you can watch the enforcement loop
catch `HIGH` violations and repair them while letting `LOW` suggestions slip.

## Code map

| File | Responsibility |
| --- | --- |
| `criticality.py` | Data model: `Criticality` enum, `Guideline` dataclass, offline trigger matching and compliance checking |
| `arq.py` | Builds Attentive Reasoning Query prompts (structured checkpoints per guideline), parses model JSON output, builds the safe fallback response |
| `llm.py` | Backends: `MockLLM` (offline, deterministic, tunable per-level obedience — the default) and `OpenAIChatLLM` (optional live mode via `OPENAI_API_KEY`) |
| `agent.py` | Orchestration: match active guidelines, generate via ARQ, verify per level, run the repair loop, apply the fallback; records a full `TurnTrace` |
| `demo.py` | Runnable scenario: a support agent with one `HIGH`, one `MEDIUM`, and two `LOW` guidelines processing four customer messages, printing full traces |
| `test_agent.py` | Unit tests: `HIGH` always satisfied, disobedient models get repaired, `LOW` violations never trigger retries, `MEDIUM` degrades to warnings |

## Architecture

```mermaid
flowchart TD
    U[User message] --> M[Guideline matcher\ncriticality.py]
    G[(Guidelines\nLOW / MEDIUM / HIGH)] --> M
    M --> P[ARQ prompt builder\narq.py]
    P --> L[LLM backend\nMockLLM or OpenAIChatLLM]
    L --> O[Parse checkpoints + response\narq.py]
    O --> V{Verify per level\nagent.py}
    V -- "HIGH/MEDIUM violated\n(budget left)" --> R[Add MUST-FIX\nregenerate] --> P
    V -- "HIGH violated\n(budget exhausted)" --> F[Safe templated\nfallback]
    V -- "OK / only LOW or\nwarned MEDIUM" --> A[Final response\n+ TurnTrace]
    F --> A
```

## Run it

Requires Python 3.10+. No third-party dependencies.

```bash
# Offline demo (default; no API key needed)
python demo.py

# Tests
python -m unittest test_agent -v

# Optional: run against a real OpenAI-compatible API
export OPENAI_API_KEY=your-key-here     # placeholder — never commit real keys
python demo.py --live
```

The demo output shows, per turn: the active guidelines with their levels,
each generation attempt with detected violations, any repair or fallback,
and the final response. The asymmetry to look for: `HIGH` actions always
appear in the final response, `MEDIUM` may end as a warning, and `LOW` may
simply be dropped.

## References

- Parlant (open-source agent framework with guideline criticality):
  https://github.com/emcie-co/parlant
- Attentive Reasoning Queries: A Systematic Method for Optimizing
  Instruction-Following in Frontier Models: https://arxiv.org/abs/2503.03669
