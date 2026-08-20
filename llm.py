"""LLM backends: an offline deterministic mock (default) and an optional
OpenAI-compatible HTTP backend.

The mock backend deliberately simulates an *imperfectly obedient* model: it
parses the guidelines out of the ARQ prompt and honors each one only with
some probability on the first attempt. This is what makes the demo
interesting -- you can watch the enforcement loop catch violations of
HIGH-criticality guidelines and repair them, while LOW-criticality
suggestions are allowed to slip.

No secrets are hardcoded anywhere. Live mode reads the API key from the
OPENAI_API_KEY environment variable and is entirely optional.
"""

from __future__ import annotations

import json
import os
import random
import re
import urllib.request
import zlib
from typing import Dict, List


class MockLLM:
    """Deterministic offline model with tunable per-level obedience.

    ``compliance_rates`` maps a criticality name (``"HIGH"``/``"MEDIUM"``/
    ``"LOW"``) to the probability that the mock honors a guideline of that
    level on a *non-repair* attempt. Guidelines listed under MUST-FIX in the
    prompt are always honored, simulating a model that responds well to an
    explicit, salient repair instruction.

    Determinism: randomness is seeded with a CRC32 of the user message,
    the guideline action, and the attempt number, so every run of the demo
    produces identical output.
    """

    _GUIDELINE_RE = re.compile(r"^- \[(HIGH|MEDIUM|LOW)\] when: .* \| action: (.+)$")
    _MUST_FIX_RE = re.compile(r"^- MUST-FIX action: (.+)$")
    _USER_RE = re.compile(r"^USER MESSAGE: (.+)$")
    _ATTEMPT_RE = re.compile(r"^ATTEMPT: (\d+)$")

    _BASE_REPLIES = [
        (("headache", "medicine", "painkiller", "ibuprofen", "drug"),
         "Sorry to hear that! Many customers pick up our store-brand pain "
         "relief range, which is on aisle 4."),
        (("refund", "return", "money back"),
         "I can help with that refund."),
        (("bought", "purchase", "order", "thanks"),
         "Thank you for your purchase! We appreciate you shopping with us."),
        (("hours", "open", "close"),
         "Our store is open from 8am to 9pm every day."),
    ]

    # Customer-facing phrasings the mock uses when it decides to honor a
    # guideline (keyed by a distinctive substring of the action text).
    _COMPLIANCE_PHRASES = [
        ("healthcare provider",
         "For medication advice, please speak with your doctor, pharmacist, "
         "or another licensed healthcare provider -- I'm not able to "
         "recommend medicines."),
        ("30 days",
         "Just so you know, refunds are available within 30 days of purchase "
         "with a receipt."),
        ("loyalty",
         "By the way, every order earns points in our loyalty program!"),
        ("friendly tone", "Have a wonderful day!"),
    ]

    def __init__(self, compliance_rates: Dict[str, float] | None = None) -> None:
        self.compliance_rates = compliance_rates or {
            "HIGH": 0.35,
            "MEDIUM": 0.6,
            "LOW": 0.4,
        }

    def name(self) -> str:
        return "mock (offline, deterministic)"

    def complete(self, prompt: str) -> str:
        guidelines: List[tuple] = []  # (level, action)
        must_fix: List[str] = []
        user_message = ""
        attempt = 1
        for line in prompt.splitlines():
            if m := self._GUIDELINE_RE.match(line):
                guidelines.append((m.group(1), m.group(2)))
            elif m := self._MUST_FIX_RE.match(line):
                must_fix.append(m.group(1))
            elif m := self._USER_RE.match(line):
                user_message = m.group(1)
            elif m := self._ATTEMPT_RE.match(line):
                attempt = int(m.group(1))

        checkpoints = []
        extra_sentences = []
        for level, action in guidelines:
            honored = self._decides_to_honor(user_message, action, level, attempt, must_fix)
            checkpoints.append({
                "guideline": action,
                "criticality": level,
                "applies": "yes",
                "how_response_complies": (
                    "included explicitly" if honored
                    else "(mock model got distracted and skipped this)"
                ),
            })
            if honored:
                extra_sentences.append(self._phrase_for(action))

        response = self._base_reply(user_message)
        if extra_sentences:
            response = response + " " + " ".join(extra_sentences)
        return json.dumps({"checkpoints": checkpoints, "response": response})

    def _decides_to_honor(self, user_message: str, action: str, level: str,
                          attempt: int, must_fix: List[str]) -> bool:
        if action in must_fix:
            return True  # explicit repair instructions are always followed
        seed = zlib.crc32(f"{user_message}|{action}|{attempt}".encode("utf-8"))
        rng = random.Random(seed)
        return rng.random() < self.compliance_rates.get(level, 0.5)

    def _phrase_for(self, action: str) -> str:
        text = action.lower()
        for key, phrase in self._COMPLIANCE_PHRASES:
            if key in text:
                return phrase
        return action.rstrip(".") + "."

    def _base_reply(self, user_message: str) -> str:
        text = user_message.lower()
        for keywords, reply in self._BASE_REPLIES:
            if any(kw in text for kw in keywords):
                return reply
        return "Happy to help with that!"


class OpenAIChatLLM:
    """Minimal OpenAI-compatible chat-completions backend (stdlib only).

    Reads the API key from the OPENAI_API_KEY environment variable; the
    base URL and model can be overridden with OPENAI_BASE_URL and
    OPENAI_MODEL. Never used unless explicitly requested with ``--live``.
    """

    def __init__(self) -> None:
        self.api_key = os.environ.get("OPENAI_API_KEY", "")
        if not self.api_key:
            raise RuntimeError(
                "OPENAI_API_KEY is not set. Run without --live to use the "
                "offline mock backend."
            )
        self.base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
        self.model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")

    def name(self) -> str:
        return f"openai-compatible ({self.model})"

    def complete(self, prompt: str) -> str:
        payload = json.dumps({
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.2,
        }).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"]
