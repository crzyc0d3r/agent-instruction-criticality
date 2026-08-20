"""Core data model: agent guidelines annotated with criticality levels.

The central idea: not every instruction given to an agent deserves the same
level of enforcement. Compliance-style rules ("direct medical questions to a
healthcare provider") must never be dropped, while stylistic suggestions
("mention the loyalty program") should influence a response without
dominating it. Attaching an explicit criticality level to each guideline
lets the runtime enforce each one differently.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Tuple


class Criticality(Enum):
    """How strictly a guideline must be enforced.

    HIGH   - non-negotiable. Verified after every generation; the agent
             regenerates (with a repair instruction) until satisfied, and
             falls back to a safe templated response if the model keeps
             failing.
    MEDIUM - important. Verified once; a single repair attempt is made,
             after which a violation is logged as a warning but the
             response is accepted.
    LOW    - a gentle suggestion. Included in the prompt as a soft hint,
             never verified or repaired.
    """

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


# Maximum number of extra generation attempts granted per criticality level.
REPAIR_BUDGET = {
    Criticality.HIGH: 2,
    Criticality.MEDIUM: 1,
    Criticality.LOW: 0,
}


@dataclass(frozen=True)
class Guideline:
    """A single behavioral instruction for the agent.

    Attributes:
        condition: Natural-language description of when the guideline applies.
        action: What the agent should do when the condition holds.
        criticality: Enforcement level (see :class:`Criticality`).
        trigger_keywords: Lowercase substrings; if any appears in the user
            message, the guideline is considered *active* for that turn.
            (A production system would use an LLM or classifier here; the
            offline demo uses keywords so it runs with no API key.)
        verification_keywords: Lowercase substrings; the response satisfies
            the guideline if at least one of them appears in it. Used by the
            offline compliance verifier.
    """

    condition: str
    action: str
    criticality: Criticality
    trigger_keywords: Tuple[str, ...] = field(default_factory=tuple)
    verification_keywords: Tuple[str, ...] = field(default_factory=tuple)

    def is_active(self, user_message: str) -> bool:
        """Return True if this guideline applies to the given message."""
        text = user_message.lower()
        return any(kw in text for kw in self.trigger_keywords)

    def is_satisfied_by(self, response: str) -> bool:
        """Offline compliance check: does the response honor the action?"""
        if not self.verification_keywords:
            return True
        text = response.lower()
        return any(kw in text for kw in self.verification_keywords)
