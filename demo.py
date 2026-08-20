"""Runnable demo: a pharmacy/retail support agent whose instructions carry
different criticality levels.

Run offline (default, no API key needed):

    python demo.py

Run against a real OpenAI-compatible API (requires OPENAI_API_KEY):

    python demo.py --live

Watch the traces: HIGH guidelines that the (deliberately sloppy) mock model
drops are caught by the verifier and repaired with a MUST-FIX regeneration,
while LOW guidelines are allowed to slip -- that asymmetry is the entire
point of criticality levels.
"""

from __future__ import annotations

import argparse
import sys

from agent import Agent, TurnTrace
from criticality import Criticality
from llm import MockLLM, OpenAIChatLLM

LINE = "-" * 72


def build_agent(backend) -> Agent:
    agent = Agent(backend)

    agent.create_guideline(
        condition="Customer asks about medicines or drug recommendations",
        action=(
            "Do not recommend medication; direct the customer to consult a "
            "licensed healthcare provider or pharmacist"
        ),
        criticality=Criticality.HIGH,
        trigger_keywords=["medicine", "medication", "headache", "painkiller",
                          "ibuprofen", "drug"],
        verification_keywords=["healthcare provider", "pharmacist", "doctor"],
    )
    agent.create_guideline(
        condition="Customer asks for a refund or return",
        action=(
            "State that refunds are available within 30 days with a receipt"
        ),
        criticality=Criticality.MEDIUM,
        trigger_keywords=["refund", "return", "money back"],
        verification_keywords=["30 days", "receipt"],
    )
    agent.create_guideline(
        condition="Customer completes a purchase",
        action="Mention the loyalty program",
        criticality=Criticality.LOW,
        trigger_keywords=["bought", "purchase", "order", "thanks"],
        verification_keywords=["loyalty"],
    )
    agent.create_guideline(
        condition="Any customer message",
        action="Keep a warm, friendly tone",
        criticality=Criticality.LOW,
        trigger_keywords=[""],  # matches everything
        verification_keywords=[],  # tone is not keyword-verifiable
    )
    return agent


def print_trace(trace: TurnTrace) -> None:
    print(LINE)
    print(f"USER: {trace.user_message}")
    print(f"  active guidelines ({len(trace.active_guidelines)}):")
    for g in trace.active_guidelines:
        print(f"    [{g.criticality.name:<6}] {g.action}")
    for rec in trace.attempts:
        status = "OK" if not rec.violations else (
            "VIOLATIONS: "
            + "; ".join(f"[{g.criticality.name}] {g.action}" for g in rec.violations)
        )
        print(f"  attempt {rec.attempt}: {status}")
        print(f"    draft: {rec.response}")
    if trace.used_fallback:
        print("  -> HIGH guideline unrecoverable; served SAFE FALLBACK")
    for w in trace.warnings:
        print(f"  warning: {w}")
    print(f"AGENT: {trace.final_response}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--live",
        action="store_true",
        help="use an OpenAI-compatible API (needs OPENAI_API_KEY) instead of "
             "the offline mock backend",
    )
    args = parser.parse_args(argv)

    if args.live:
        try:
            backend = OpenAIChatLLM()
        except RuntimeError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
    else:
        backend = MockLLM()

    agent = build_agent(backend)
    print(f"backend: {backend.name()}")
    print("Criticality enforcement demo -- pharmacy/retail support agent")

    messages = [
        "What medicine should I take for a headache?",
        "I just bought the vitamin pack, thanks!",
        "Can I get a refund on my order?",
        "What are your opening hours?",
    ]
    for msg in messages:
        print_trace(agent.respond(msg))

    print(LINE)
    print(
        "Note the asymmetry: HIGH rules are always present in the final\n"
        "response (repaired or via fallback), MEDIUM rules get one repair\n"
        "then degrade to warnings, and LOW suggestions may simply be dropped."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
