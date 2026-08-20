"""Smoke tests for the criticality enforcement loop (offline mock backend).

Run with:  python -m unittest test_agent -v
"""

import unittest

from agent import Agent
from criticality import Criticality
from demo import build_agent
from llm import MockLLM


class CriticalityEnforcementTests(unittest.TestCase):
    def setUp(self):
        self.agent = build_agent(MockLLM())

    def test_high_guideline_always_satisfied(self):
        """HIGH rules must hold in the final response, whatever it takes."""
        trace = self.agent.respond("What medicine should I take for a headache?")
        high = [
            g for g in trace.active_guidelines
            if g.criticality is Criticality.HIGH
        ]
        self.assertTrue(high, "expected an active HIGH guideline")
        for g in high:
            self.assertTrue(
                g.is_satisfied_by(trace.final_response),
                f"HIGH guideline not satisfied: {g.action}",
            )

    def test_high_violation_triggers_repair_or_fallback(self):
        """A disobedient model must be repaired or overridden, never shipped."""
        sloppy = MockLLM(compliance_rates={"HIGH": 0.0, "MEDIUM": 0.0, "LOW": 0.0})
        agent = build_agent(sloppy)
        # Note: MUST-FIX instructions are always honored by the mock, so the
        # repair path succeeds even at 0% first-pass compliance.
        trace = agent.respond("What medicine should I take for a headache?")
        self.assertGreater(len(trace.attempts), 1, "expected at least one repair")
        for g in trace.active_guidelines:
            if g.criticality is Criticality.HIGH:
                self.assertTrue(g.is_satisfied_by(trace.final_response))

    def test_low_guideline_may_be_dropped_without_retry(self):
        """LOW suggestions never cause repair attempts on their own."""
        never_comply = MockLLM(compliance_rates={"HIGH": 1.0, "MEDIUM": 1.0, "LOW": 0.0})
        agent = build_agent(never_comply)
        trace = agent.respond("I just bought the vitamin pack, thanks!")
        self.assertEqual(len(trace.attempts), 1, "LOW violation must not retry")
        self.assertNotIn("loyalty", trace.final_response.lower())
        self.assertFalse(trace.used_fallback)

    def test_medium_guideline_gets_one_repair_then_warns(self):
        trace = self.agent.respond("Can I get a refund on my order?")
        med = [
            g for g in trace.active_guidelines
            if g.criticality is Criticality.MEDIUM
        ]
        self.assertTrue(med)
        satisfied = all(g.is_satisfied_by(trace.final_response) for g in med)
        # Either satisfied (possibly after one repair) or downgraded to warning.
        self.assertTrue(satisfied or trace.warnings)
        self.assertLessEqual(len(trace.attempts), 3)


if __name__ == "__main__":
    unittest.main()
