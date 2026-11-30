"""Pydantic models for review findings."""

from typing import Literal

from pydantic import BaseModel, Field


class Finding(BaseModel):
    id: str
    category: Literal["security", "tests", "correctness"]
    severity: Literal["high", "medium", "low"]
    # How sure the reviewer is that this is a real issue, 0..1. Used for ranking and the
    # REVIEW_MIN_CONFIDENCE floor; never trusted as a probability.
    confidence: float = 0.7
    title: str
    explanation: str
    file: str
    line: int
    # First line of a multi-line suggestion; None means the suggestion replaces ``line`` only.
    start_line: int | None = None
    suggestion: str | None = None
    status: Literal["open", "approved", "rejected", "applied", "dismissed"] = "open"
    comment_url: str = ""
    error: str = ""
    prior_author: str = ""
    prior_url: str = ""
    prior_is_bot: bool = False


class FindingList(BaseModel):
    findings: list[Finding]


class ReviewerFinding(BaseModel):
    """One issue found by an LLM reviewer. Ids, category and status are assigned by code."""

    severity: Literal["high", "medium", "low"] = Field(
        description="high = must fix before merge (exploitable security, data loss, crash in a common path); "
        "medium = should fix; low = nice to have."
    )
    confidence: float = Field(
        default=0.7,
        description="How sure you are this is a real problem the author should act on, from 0.0 to 1.0. "
        "Use 0.9+ only when the diff itself proves it (e.g. an obvious null dereference); use below 0.5 when "
        "you are guessing about code you cannot see. Findings below the configured floor are dropped.",
    )
    title: str = Field(description="Short headline, at most 80 characters, no trailing period.")
    explanation: str = Field(description="1-3 sentences: what is wrong and why it matters.")
    file: str = Field(description="Exact filename as shown in a '### <filename>' header of the diff.")
    line: int | None = Field(
        description="New-file line number of a numbered line (added '+' or context) shown in that file's diff. "
        "Never a removed line, hunk header or a line that is not shown."
    )
    suggestion: str | None = Field(
        default=None,
        description="Complete replacement text for the cited line(s): same indentation, no line number, "
        "no '+' prefix. A single line when suggestion_start_line is null; with suggestion_start_line it may "
        "span from that line to 'line' (one entry per line, joined with newlines). null when no fix fits.",
    )
    suggestion_start_line: int | None = Field(
        default=None,
        description="Set only for a fix that replaces more than one line: the first (newest, smallest) line of "
        "the replaced range, which must end at 'line'. Leave null for a one-line replacement.",
    )


class ReviewerOutput(BaseModel):
    findings: list[ReviewerFinding] = Field(
        default_factory=list,
        description="At most 8 findings, most important first. Empty list when nothing is worth flagging.",
    )
