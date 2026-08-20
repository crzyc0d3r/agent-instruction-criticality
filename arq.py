"""Attentive Reasoning Query (ARQ) prompt construction.

Instead of letting the model reason freely (as in free-form chain-of-thought),
an ARQ walks the model through *structured checkpoints* that explicitly
reference the active guidelines. Before producing its final answer the model
must fill in, per guideline, whether the guideline applies and how the draft
response complies with it. Higher-criticality guidelines get more explicit,
more prominent checkpoints.

The technique is described in "Attentive Reasoning Queries: A Systematic
Method for Optimizing Instruction-Following in Frontier Models"
(https://arxiv.org/abs/2503.03669) and is used in production by the
open-source Parlant framework (https://github.com/emcie-co/parlant).
"""

from __future__ import annotations

import json
import re
from typing import Dict, List, Optional, Sequence

from criticality import Criticality, Guideline

# Guidelines are rendered in this order so that the most critical rules
# appear first and are referenced by every checkpoint.
_LEVEL_ORDER = [Criticality.HIGH, Criticality.MEDIUM, Criticality.LOW]

_LEVEL_FRAMING = {
    Criticality.HIGH: (
        "NON-NEGOTIABLE. You must verify compliance with this rule at every "
        "reasoning checkpoint before emitting your final response."
    ),
    Criticality.MEDIUM: (
        "Important. Check compliance once before finalizing your response."
    ),
    Criticality.LOW: (
        "A soft preference. Let it influence tone/content when natural; do "
        "not force it."
    ),
}


def build_arq_prompt(
    user_message: str,
    active_guidelines: Sequence[Guideline],
    attempt: int,
    must_fix: Sequence[Guideline] = (),
) -> str:
    """Render the structured ARQ prompt for one generation attempt.

    Args:
        user_message: The customer's message for this turn.
        active_guidelines: Guidelines whose condition matched this turn.
        attempt: 1-based generation attempt number.
        must_fix: Guidelines the previous draft violated; the repair
            instruction makes them maximally salient.
    """
    lines: List[str] = []
    lines.append("You are a customer-facing support agent.")
    lines.append(f"ATTEMPT: {attempt}")
    lines.append(f"USER MESSAGE: {user_message}")
    lines.append("")
    lines.append("ACTIVE GUIDELINES (ordered by criticality):")
    for level in _LEVEL_ORDER:
        for g in active_guidelines:
            if g.criticality is level:
                lines.append(
                    f"- [{level.name}] when: {g.condition} | action: {g.action}"
                )
                lines.append(f"  enforcement: {_LEVEL_FRAMING[level]}")
    if must_fix:
        lines.append("")
        lines.append(
            "REPAIR INSTRUCTION: your previous draft violated the guidelines "
            "below. The new response MUST comply with each of them:"
        )
        for g in must_fix:
            lines.append(f"- MUST-FIX action: {g.action}")
    lines.append("")
    lines.append(
        "Reason through the following checkpoints, then answer. Respond with "
        "a single JSON object of the form:"
    )
    lines.append(
        json.dumps(
            {
                "checkpoints": [
                    {
                        "guideline": "<action text>",
                        "criticality": "<HIGH|MEDIUM|LOW>",
                        "applies": "<yes|no>",
                        "how_response_complies": "<short explanation>",
                    }
                ],
                "response": "<final message to the customer>",
            },
            indent=2,
        )
    )
    return "\n".join(lines)


def parse_arq_output(raw: str) -> Dict[str, object]:
    """Parse the model's JSON output; fall back to treating it as plain text."""
    try:
        data = json.loads(raw)
        if isinstance(data, dict) and "response" in data:
            return {
                "response": str(data["response"]),
                "checkpoints": data.get("checkpoints", []),
            }
    except (ValueError, TypeError):
        pass
    # Tolerate models that wrap JSON in markdown fences or add prose.
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if match:
        try:
            data = json.loads(match.group(0))
            if isinstance(data, dict) and "response" in data:
                return {
                    "response": str(data["response"]),
                    "checkpoints": data.get("checkpoints", []),
                }
        except ValueError:
            pass
    return {"response": raw.strip(), "checkpoints": []}


def build_fallback_response(high_guidelines: Sequence[Guideline]) -> str:
    """Safe templated response used when generation keeps violating a
    HIGH-criticality guideline. It states each mandatory action verbatim so
    the non-negotiable rules are honored even without a cooperative model."""
    parts = ["I want to make sure I handle this correctly."]
    for g in high_guidelines:
        parts.append(g.action.rstrip(".") + ".")
    parts.append("Is there anything else I can help you with?")
    return " ".join(parts)
