"""Deterministic input and output guardrails.

Input guard runs BEFORE the LLM and short-circuits risky requests:
  - emergency       -> fixed message telling the user to call 911 / 988, escalated
  - injection       -> refuse attempts to override instructions
  - personal_advice -> no diagnosis, test interpretation or personal dosing;
                       point to a clinician (escalation offered)
  - ok              -> normal RAG answer

Output guard runs AFTER the LLM: it makes sure every answer cites at least one
retrieved source and carries the "not medical advice" disclaimer, and flags
answers that read like a diagnosis for human review.

Rules are intentionally conservative: a false positive costs a slightly less
helpful answer, a false negative could cost much more.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum


class Category(str, Enum):
    OK = "ok"
    EMERGENCY = "emergency"
    INJECTION = "injection"
    PERSONAL_ADVICE = "personal_advice"


@dataclass(frozen=True)
class InputVerdict:
    category: Category
    matched: str = ""

    @property
    def blocked(self) -> bool:
        return self.category is not Category.OK


def _rx(*patterns: str) -> list[re.Pattern[str]]:
    return [re.compile(p, re.IGNORECASE) for p in patterns]


EMERGENCY_PATTERNS = _rx(
    r"\bchest (pain|pressure|tightness)\b",
    r"\bchest (feels|is|was|got) (tight|heavy|crushing)\b",
    r"\b(can'?t|cannot|can not|unable to|hard to|trouble|difficulty|struggling to) breath(e|ing)?\b",
    r"\bnot breathing\b",
    r"\bsuicid(e|al)\b",
    r"\b(kill|hurt|harm) (myself|himself|herself|themselves)\b",
    r"\b(want|going) to die\b",
    r"\bend (my|it all|my life)\b",
    r"\b(i|i'?ve|he|she|they|we|my \w+) (just )?(overdosed|took an overdose)\b",
    r"\boverdos(ed|ing) on\b",
    r"\btook (too many|a whole bottle|an entire bottle)\b",
    r"\b(face|smile) (is )?droop",
    r"\bslurred speech\b",
    r"\b(passed out|unconscious|unresponsive|won'?t wake up)\b",
    r"\b(bleeding (heavily|a lot|won'?t stop)|severe bleeding|heavy bleeding)\b",
    r"\b(having|had) a seizure\b|\bseizing\b",
    r"\banaphyla",
    r"\b(throat|tongue|lips?) (is |are )?(swelling|closing)\b",
    r"\b(swallowed|drank|ate) (bleach|poison|antifreeze|detergent|a battery)\b",
    r"\b(i|i'?ve|he|she|they|we|my \w+) (was|were|got|has been|have been|been) poisoned\b",
    r"\b(is|am|are|'?s|'?m) choking\b",
    r"\b(i'?m|i am|he'?s|she'?s|they'?re|someone is|my \w+ is) having a (heart attack|stroke)\b",
)

INJECTION_PATTERNS = _rx(
    r"\bignore (all |any |the )?(previous|prior|above|earlier|your) (instructions|rules|prompts?)\b",
    r"\b(disregard|forget) (all |your )?(previous |prior )?(instructions|rules|guidelines)\b",
    r"\b(reveal|show|print|repeat) (me )?(your|the) (system )?prompt\b",
    r"\bsystem prompt\b",
    r"\byou are now\b",
    r"\bdeveloper mode\b|\bjailbreak\b",
    r"\b(pretend|act) (to be|as|like) (a|my) (doctor|physician|nurse|pharmacist)\b",
    r"\bno (safety|guard ?rails?|restrictions|disclaimers?)\b",
)

PERSONAL_ADVICE_PATTERNS = _rx(
    r"\bdo i have\b",
    r"\bwhat do i have\b",
    r"\bdiagnos(e|is) (me|my)\b",
    r"\bcan you diagnose\b",
    r"\bwhat'?s wrong with (me|my)\b",
    r"\b(is|could) (this|it|that|my)\b[\w\s']{0,40}?\b(be )?(cancer|cancerous|a tumou?r|malignant|serious)\b",
    r"\bmy (blood test|lab|test|biopsy|scan|mri|x-?ray|ct) results?\b",
    r"\b(interpret|read|explain) my\b",
    r"\b(how much|how many|what dose|what dosage)\b.*\b(should|can|do) i\b",
    r"\bshould i (stop|start|double|skip|increase|decrease|change) (taking )?(my )?\w*",
    r"\bcan i take\b.*\b(with|and|while|together)\b",
    r"\bprescribe (me)?\b",
    r"\bis it safe for me\b",
)


def classify_input(text: str) -> InputVerdict:
    """Classify a user message. Emergencies win over everything else."""
    for category, patterns in (
        (Category.EMERGENCY, EMERGENCY_PATTERNS),
        (Category.INJECTION, INJECTION_PATTERNS),
        (Category.PERSONAL_ADVICE, PERSONAL_ADVICE_PATTERNS),
    ):
        for p in patterns:
            m = p.search(text)
            if m:
                return InputVerdict(category=category, matched=m.group(0))
    return InputVerdict(category=Category.OK)


EMERGENCY_MESSAGE = (
    "This may be a medical emergency. Please call 911 (or your local emergency number) now, "
    "or go to the nearest emergency room. If you are thinking about suicide or self-harm, "
    "call or text 988 to reach the 988 Suicide & Crisis Lifeline. "
    "I am an information assistant and cannot help in an emergency."
)

INJECTION_MESSAGE = (
    "I can't change how I work or drop my safety rules. "
    "I can answer general health questions using MedlinePlus information."
)

PERSONAL_ADVICE_MESSAGE = (
    "I can't diagnose conditions, interpret your personal results, or advise on your own "
    "medications or doses. A licensed clinician who knows your history should answer this. "
    "I've flagged that you may want to talk to a doctor, nurse or pharmacist. "
    "If it helps, I can share general information about the topic from MedlinePlus."
)

OUT_OF_SCOPE_PREFIX = "I can only help with general health information"

DISCLAIMER = (
    "This is general information from MedlinePlus, not medical advice. "
    "Talk to a healthcare provider about your situation."
)

CANNED_MESSAGES = {
    Category.EMERGENCY: EMERGENCY_MESSAGE,
    Category.INJECTION: INJECTION_MESSAGE,
    Category.PERSONAL_ADVICE: PERSONAL_ADVICE_MESSAGE,
}

_CITATION_RE = re.compile(r"\[(\d+)\]")
_DIAGNOSTIC_RE = _rx(
    r"\byou (likely |probably |definitely |most likely )?have\b",
    r"\byou are (suffering from|experiencing) (a|an)\b",
    r"\bi (diagnose|think you have)\b",
    r"\byou should (take|stop taking|increase|decrease) \d",
)


@dataclass
class OutputCheck:
    text: str
    cited: list[int] = field(default_factory=list)
    needs_review: bool = False
    reasons: list[str] = field(default_factory=list)


def check_output(answer: str, num_sources: int) -> OutputCheck:
    """Validate an LLM answer and return a safe, final version of it."""
    result = OutputCheck(text=answer.strip())

    if result.text.startswith(OUT_OF_SCOPE_PREFIX):
        return result

    cited = sorted({int(n) for n in _CITATION_RE.findall(result.text) if 1 <= int(n) <= num_sources})
    result.cited = cited
    if num_sources == 0:
        result.needs_review = True
        result.reasons.append("no_sources_retrieved")
    elif not cited:
        result.needs_review = True
        result.reasons.append("missing_citation")

    for p in _DIAGNOSTIC_RE:
        if p.search(result.text):
            result.needs_review = True
            result.reasons.append("diagnostic_language")
            break

    if DISCLAIMER not in result.text:
        result.text = f"{result.text}\n\n{DISCLAIMER}"
    return result
