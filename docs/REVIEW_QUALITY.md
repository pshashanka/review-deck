# What makes an AI PR review tool good — research notes and design

This document records the research behind the review-quality work in this repo, what
was implemented, and what remains. It exists so the next change is a deliberate one
rather than a guess.

---

## 1. The literature: what actually decides whether a review bot is useful

### 1.1 Precision beats recall, by a wide margin

Every credible source on code review agrees on the same hierarchy: an AI reviewer is
judged by the *noise it adds*, not the volume it produces.

- Google's reviewer guide (`eng-practices`) is explicit that a reviewer's job includes
  "don't block CLs from being submitted based only on personal style preferences", that
  nits must be labelled as nits, and that the most important thing to look at is
  *design*, then *functionality*, then *complexity*, then *tests* — style comes last.
- Teams that run LLM reviewers in production converge on the same tuning: raise the
  bar for reporting, drop low-confidence findings, and prefer one high-signal comment
  over five speculative ones. A reviewer that is wrong 30% of the time gets muted, and
  a muted reviewer has zero value regardless of the recall it would have had.
- The practical consequence for a *tool*: **confidence must be a first-class field**,
  findings must be **globally ranked** (not emitted in arrival order), and
  **near-duplicates across reviewers must collapse**.

### 1.2 Context is the dominant limitation of diff-only review

Google's guide has a section literally called *Context*: reviewers should look at the
whole file, not just the hunk, because "you might see only four new lines being added,
but when you look at the whole file, you see those four lines are in a 50-line method
that now really needs to be broken up."

LLM reviewers without repository context produce two characteristic false positives:

1. **"Missing test"** for behaviour that is already covered outside the diff.
2. **"This may break callers"** with no way to check — so it is phrased as a guess.

The current graph already mitigates (2) with prompt framing and (1) with the tests
rubric, but the real fix is repository context. See §4 (roadmap).

### 1.3 A suggestion the author can accept in one click is worth ten paragraphs

The single highest-value output of an AI reviewer is a GitHub ```suggestion block the
author can commit from the web UI. That is also the hardest part: a fix must anchor to
an exact, contiguous range of *commentable* (added/context) lines. Two constraints
follow:

- Suggestions must support **multi-line ranges**. Real fixes (a guard clause, a
  renamed variable used three times, a reordered branch) are almost never one line.
  A tool that only proposes one-line edits throws away most of its value.
- Suggestions must be **validated against the diff**, never trusted: the model's line
  numbers drift, it cites removed lines, it proposes a "fix" identical to the current
  code. Every one of those must be caught in code before it reaches the author.

### 1.4 The output should be a review, not a spray of comments

GitHub's model is a *review* — a set of inline comments plus a state
(`APPROVE` / `REQUEST_CHANGES` / `COMMENT`). Posting individual comments bypasses that
model: there is no verdict on the PR, no grouping, and no way for the author to see
"this is one assessment". The `POST /repos/{owner}/{repo}/pulls/{n}/reviews` endpoint
accepts `event`, `body` and a `comments[]` array where each entry takes `path`,
`line`, `side`, and — for ranges — `start_line` + `start_side` (documented in the REST
reference for pull request reviews).

### 1.5 Determinism belongs in code, not in the prompt

Anything that can be computed exactly should be:

- the **verdict** (`Request changes` / `Approve with nits` / `Approve`),
- the **counts**,
- the **ordering** of findings,
- **de-duplication**,
- **line snapping** and **validity** of a suggestion.

Prompts are for judgement; code is for invariants. The graph already computes the
verdict in code — the precision layer extends that principle to ranking and dedupe.

---

## 2. What this change implements

### 2.1 Confidence, and a global ranking (highest impact, lowest risk)

- `ReviewerFinding.confidence: float` — the model states, per finding, how sure it is
  that the finding is real. `Finding.confidence` carries it through the graph.
- `validate_findings` clamps it to `[0, 1]` and drops findings below
  `REVIEW_MIN_CONFIDENCE` (default `0.35`). The default is deliberately low: the
  threshold removes blatant noise without hiding real issues. The ranking does the
  heavy lifting.
- `rank_findings()` imposes a total order —
  **severity ↓, confidence ↓, category (security > correctness > tests), file, line** —
  and is applied to the rendered review, the summary listing, and the approval gate,
  so the most important finding is always first regardless of which reviewer returned
  first.

### 2.2 Near-duplicate suppression across reviewers

`dedupe_findings` already keeps one finding per `(file, line)`. It now also collapses
findings on the **same file within `SNAP_DISTANCE` lines with overlapping titles**
(token Jaccard ≥ 0.5), keeping the higher-ranked one. This is where the three
reviewers' overlapping-but-not-identical observations get merged instead of tripled.

### 2.3 Multi-line suggestions, end to end

- `ReviewerFinding.suggestion_start_line` — set only when the fix spans more than one
  line. `Finding.start_line` carries it.
- `validate_findings` accepts a multi-line suggestion only when the whole range is
  contiguous, inside the file's commentable lines, and at most
  `MAX_SUGGESTION_LINES` (12) long. Anything else degrades to "no suggestion" rather
  than a broken comment.
- Single-line suggestions keep their old contract (no newlines) — with no
  `start_line`, a newline in the suggestion is still rejected.
- `github.post_suggestion(..., start_line=...)` sends `start_line` + `start_side` so
  GitHub renders a true multi-line suggestion.

### 2.4 Noise-only fixes

- **GitHub Enterprise URL support.** `parse_pr_url` and the chat router now accept the
  web host derived from `GITHUB_API_URL` (e.g. `GITHUB_API_URL=https://ghe.co/api/v3`
  accepts `https://ghe.co/owner/repo/pull/1`), instead of rejecting every non-github.com
  URL while the API client happily supports GHE.

---

## 3. What deliberately did *not* change

- **No style/lint reviewer.** Removed earlier and stays removed — Google's guide and
  every production LLM reviewer agree style is the lowest-value, highest-noise axis.
  Linters already own it.
- **No auto-posting without a human.** The approval gate stays. An AI that comments on
  a PR unsupervised trades a small convenience for a large amount of trust.
- **No silent drop of low-confidence findings.** They are ranked and shown; only
  findings below the floor are dropped. Hiding findings erodes trust faster than
  showing a clearly-marked uncertain one.

---

## 4. Roadmap (not done here)

Ordered by expected value per unit of risk.

1. **Repository context windows.** For each changed file, fetch the file at `head_sha`
   and include the enclosing function around each hunk (bounded, e.g. 4 KB/file,
   60 KB/run). This is the single biggest signal improvement available and it needs
   no schema change — only a new `github.fetch_file` plus prompt assembly. It removes
   the two classic diff-only false positives (§1.2).
2. **Submit a real review.** Take the `(repo, pr, head_sha)` from the run, collect the
   approved/applied findings, and `POST .../reviews` with `event` derived from the
   verdict and the comments inline. Turns the tool from "comment sprayer" into
   "reviewer" (§1.4). Needs an approval-gate surface change, so it is a follow-up.
3. **Result cache keyed by `(owner, repo, number, head_sha)`.** Re-opening the same
   thread currently re-bills the whole review. Cache the annotated files, discussion
   and findings; invalidate on `head_sha` change. Big cost and latency win, no quality
   risk if the key includes the SHA.
4. **Delta review.** When only `head_sha` changes, review the new commits' diff and
   mark previously-raised findings as addressed rather than re-deriving everything.
5. **Evaluation harness.** Golden PR fixtures with expected findings, scored on
   precision/recall per reviewer, run in CI. Every prompt tweak is currently unmeasured;
   this is what turns tuning from folklore into engineering.

---

## 5. References

- Google, *Engineering Practices — What to look for in a code review*
  (`google.github.io/eng-practices/review/reviewer/looking-for.html`).
- GitHub REST API, *Pull request reviews* — `POST /repos/{owner}/{repo}/pulls/{n}/reviews`,
  including `event`, `comments[].line`, `side`, `start_line`, `start_side`.
