"""Agent orchestration: match guidelines, generate through ARQ prompts,
verify compliance per criticality level, repair, and fall back if needed.

Enforcement policy per level:

* HIGH   -> verify after every generation; up to 2 repair attempts with an
            explicit MUST-FIX instruction; if still violated, replace the
            response with a safe templated fallback that states the
            mandatory actions verbatim. HIGH rules can never be dropped.
* MEDIUM -> verify once; one repair attempt; if still violated, accept the
            response but record a warning.
* LOW    -> included in the prompt as a soft hint; never verified, never
            repaired. It may or may not surface in the response.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

from arq import build_arq_prompt, build_fallback_response, parse_arq_output
from criticality import Criticality, Guideline

MAX_ATTEMPTS = 3  # 1 initial generation + up to 2 repairs


@dataclass
class AttemptRecord:
    attempt: int
    response: str
    violations: List[Guideline] = field(default_factory=list)
    checkpoints: list = field(default_factory=list)


@dataclass
class TurnTrace:
    """Full record of how one user turn was processed."""

    user_message: str
    active_guidelines: List[Guideline] = field(default_factory=list)
    attempts: List[AttemptRecord] = field(default_factory=list)
    final_response: str = ""
    used_fallback: bool = False
    warnings: List[str] = field(default_factory=list)


class Agent:
    """A guideline-driven conversational agent with criticality enforcement."""

    def __init__(self, backend) -> None:
        self.backend = backend
        self.guidelines: List[Guideline] = []

    def create_guideline(
        self,
        condition: str,
        action: str,
        criticality: Criticality,
        trigger_keywords: Sequence[str],
        verification_keywords: Sequence[str],
    ) -> Guideline:
        g = Guideline(
            condition=condition,
            action=action,
            criticality=criticality,
            trigger_keywords=tuple(k.lower() for k in trigger_keywords),
            verification_keywords=tuple(k.lower() for k in verification_keywords),
        )
        self.guidelines.append(g)
        return g

    # ------------------------------------------------------------------
    def respond(self, user_message: str) -> TurnTrace:
        trace = TurnTrace(user_message=user_message)
        trace.active_guidelines = [
            g for g in self.guidelines if g.is_active(user_message)
        ]

        must_fix: List[Guideline] = []
        medium_repair_used = False

        for attempt in range(1, MAX_ATTEMPTS + 1):
            prompt = build_arq_prompt(
                user_message, trace.active_guidelines, attempt, must_fix
            )
            parsed = parse_arq_output(self.backend.complete(prompt))
            response = parsed["response"]
            violations = self._verify(trace.active_guidelines, response)
            trace.attempts.append(
                AttemptRecord(
                    attempt=attempt,
                    response=response,
                    violations=violations,
                    checkpoints=parsed["checkpoints"],
                )
            )

            high_viol = [g for g in violations if g.criticality is Criticality.HIGH]
            med_viol = [g for g in violations if g.criticality is Criticality.MEDIUM]

            if high_viol:
                must_fix = high_viol + (med_viol if not medium_repair_used else [])
                medium_repair_used = medium_repair_used or bool(med_viol)
                continue
            if med_viol and not medium_repair_used:
                must_fix = med_viol
                medium_repair_used = True
                continue

            # Accept: no HIGH violations; MEDIUM either satisfied or already
            # repaired once (downgrade to warning); LOW never blocks.
            for g in med_viol:
                trace.warnings.append(
                    f"MEDIUM guideline still unsatisfied after repair: {g.action}"
                )
            trace.final_response = response
            return trace

        # Out of attempts. If HIGH rules are still violated, never ship the
        # non-compliant text -- use the safe templated fallback instead.
        last = trace.attempts[-1]
        high_viol = [
            g for g in last.violations if g.criticality is Criticality.HIGH
        ]
        if high_viol:
            trace.used_fallback = True
            trace.final_response = build_fallback_response(high_viol)
            trace.warnings.append(
                "Generation kept violating HIGH guidelines; served safe "
                "fallback response."
            )
        else:
            trace.final_response = last.response
            for g in last.violations:
                if g.criticality is Criticality.MEDIUM:
                    trace.warnings.append(
                        f"MEDIUM guideline unsatisfied: {g.action}"
                    )
        return trace

    # ------------------------------------------------------------------
    @staticmethod
    def _verify(
        guidelines: Sequence[Guideline], response: str
    ) -> List[Guideline]:
        """Return active guidelines the response fails to satisfy.

        LOW-criticality guidelines are intentionally not verified: they are
        suggestions, and enforcing them would defeat the point of levels.
        """
        return [
            g
            for g in guidelines
            if g.criticality is not Criticality.LOW
            and not g.is_satisfied_by(response)
        ]
