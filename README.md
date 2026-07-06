# Contribution 2: Fix `LinearSVC(multi_class="crammer_singer")` reporting a garbage `n_iter_` and spurious `ConvergenceWarning`

**Contribution Number:** 2
**Student:** Ahmed Khan
**Issue:** [scikit-learn/scikit-learn#34029 — LinearSVC crammer_singer reports a garbage `n_iter_`](https://github.com/scikit-learn/scikit-learn/issues/34029)
**Repository:** [scikit-learn/scikit-learn](https://github.com/scikit-learn/scikit-learn) (Python / Cython / C++)
**Labels:** `Bug`, `Needs Triage`
**Status:** Phase I Complete — issue selected, checklist run, engagement comment posted

---

## Why I Chose This Issue

For my second contribution I deliberately looked for an issue that (a) is a genuine correctness bug with a single defensible "right" answer, (b) is **not already claimed by an open pull request**, and (c) lets me reuse the from-source scikit-learn build I stood up in Cycle 1. Issue #34029 fits all three.

It also stretches me in exactly the direction I wanted after Cycle 1. My first contribution (#29521, the `ndcg_score` edge case) was a pure-Python fix. This one reaches down through the stack: the reporter traced the bug to a **heap out-of-bounds read in the vendored LIBLINEAR C++ code** (`get_n_iter()`), surfaced through the Cython binding, and finally exposed to the user as a nonsense `LinearSVC.n_iter_` and a false `ConvergenceWarning`. Fixing it means understanding a C++ → Cython → Python boundary, recompiling the extension (which my Cycle-1 build already supports), and pinning the behavior with a Python-level regression test. "Found and fixed a heap OOB read in vendored C++, with a non-regression test" is a contribution I'll be proud to talk about in interviews.

Finally, the issue is unusually well-documented: the reporter localized the defect to the exact three lines across `linear.cpp` and `_base.py`, and a maintainer-adjacent contributor (`beanscg`) proposed the regression-test shape. That much context means I can move fast in Phase II — which is exactly what the Cycle-1 lesson (below) taught me to prioritize.

### The Cycle-1 lesson I'm applying

My first PR (#34410 for #29521) went into an issue that was **already contested** — four closed PRs and an active competing PR — so a merge was never likely. For Cycle 2 my top selection criterion was *claimability*. I vetted several candidates and rejected the ones that failed it: #33981 (two closed PRs, two contributors circling, stuck in triage), #34074 (two closed PRs, maintainer lukewarm, "Needs Decision"), #34312 (maintainer-endorsed but **already** claimed by open PR #34313), and #34032 (maintainer indicated it is by-design). #34029 was the best-scoring survivor: a real bug, only **one** prior (closed) attempt to learn from, and no open PR competing for it.

---

## Understanding the Issue

### Problem Description

`LinearSVC(multi_class="crammer_singer")` with **three or more classes** returns a garbage `n_iter_` — a large, run-to-run-unstable integer with no relation to how many iterations the solver actually ran — and raises a **spurious `ConvergenceWarning`** on nearly every fit, even when `max_iter` is set absurdly high (e.g. `10_000_000`) and the solver has clearly converged.

### Root Cause (as traced in the issue)

The Crammer–Singer (CS) solver is a **single joint optimization over all classes**, so it has exactly **one** iteration count — unlike the one-vs-rest path, which trains `nr_class` independent binary solvers, each with its own count. Three cooperating defects turn that mismatch into garbage:

1. **Allocation** — in `sklearn/svm/src/liblinear/linear.cpp`, `train()` allocates exactly **one** `int` for `model_->n_iter` in the `MCSVM_CS` branch and writes only slot `[0]`.
2. **Out-of-bounds read** — `get_n_iter()` copies `nr_class` slots into the caller's buffer. It special-cases the binary path (`nr_class == 2 → labels = 1`) but has **no** case for `MCSVM_CS`, so for `K ≥ 3` it reads slots `[1..K-1]`, which are **out-of-bounds heap reads** (non-deterministic across processes because ASLR re-rolls the heap layout each run).
3. **Warning off the wrong value** — `sklearn/svm/_base.py` computes `n_iter_max = max(n_iter_)`, which is dominated by the heap garbage, and fires `ConvergenceWarning` when `n_iter_max >= max_iter`. `LinearSVC` then stores `self.n_iter_ = n_iter_.max().item()`, exposing the garbage to the user.

The reporter's suggested **one-line fix**: give `get_n_iter()` an `MCSVM_CS` case that treats it as a single slot (mirroring the existing `nr_class == 2` special case).

### Expected Behavior

`clf.n_iter_` should be a small positive integer reflecting the number of CS epochs actually run (a few thousand on the `load_digits` fixture), and **no** `ConvergenceWarning` should be raised for a fit that converged well within `max_iter`.

### Current Behavior

```
clf.n_iter_      : 856261606      ❌  (unstable across processes; heap garbage)
ConvergenceWarn? : True           ❌  (fires even at max_iter=10_000_000)
```

The internal buffer reveals the mechanism — slot 0 is the real count, slots 1..K-1 are garbage:

```
slot 0 (real epoch count) : 8401
slots 1..9 (garbage)      : [25114, 0, 0, -244463840, 232920324, 1249, 0, 2, 0]
max(n_iter_)              : 232920324   ← becomes clf.n_iter_
```

### Affected Components

- **Root cause (C++):** `sklearn/svm/src/liblinear/linear.cpp` → `get_n_iter()` (OOB read), `train()` (single-slot allocation for `MCSVM_CS`).
- **Binding (Cython):** `sklearn/svm/_liblinear.pyx` — the `n_iter_` buffer sizing / `train_wrap` boundary (an alternative, less-invasive fix site).
- **Python:** `sklearn/svm/_base.py` → `_fit_liblinear` (fires the warning off `max(n_iter_)`); `sklearn/svm/_classes.py` → `LinearSVC` (stores `n_iter_.max().item()`).
- **Tests:** `sklearn/svm/tests/test_svm.py`.
- **Prior attempt to learn from:** closed PR [#34112](https://github.com/scikit-learn/scikit-learn/pull/34112) — *"Prevent OOB read in get_n_iter() for MCSVM_CS solver."*

### Reproduction snippet (to be run in Phase II)

```python
import warnings
from sklearn.datasets import load_digits
from sklearn.svm import LinearSVC
from sklearn.exceptions import ConvergenceWarning

X, y = load_digits(return_X_y=True)   # K=10; any K>=3 triggers the bug

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always", ConvergenceWarning)
    clf = LinearSVC(multi_class="crammer_singer", max_iter=10_000_000,
                    random_state=0, dual=True).fit(X, y)
    warn_fired = any(issubclass(w.category, ConvergenceWarning) for w in caught)

print("clf.n_iter_      :", clf.n_iter_)     # expect small, stable int
print("ConvergenceWarn? :", warn_fired)      # expect False
```

---

## Issue Selection Checklist (Phase I, Step 5)

Scored against the 6-point checklist. Result: **5 / 6 → proceed** (the one weak check is documented below and mitigated by early engagement).

| # | Check | Verdict | Notes |
|---|-------|---------|-------|
| 1 | I understand the problem | ✅ | "CS `n_iter_` is a heap-garbage OOB read for K≥3, which also triggers a false `ConvergenceWarning`." "Fixed" = stable small `n_iter_`, no spurious warning. |
| 2 | Scope fits 3–4 weeks | ✅ | Reporter describes a one-line root-cause fix + one regression test. Well-bounded. |
| 3 | Matches my skills | ✅ | Python + a one-line C++/Cython change + a pytest regression test. I already build scikit-learn from source (Cycle 1), so recompiling the extension is routine. C++ is the new-but-narrow part; the diff is tiny and fully specified. |
| 4 | Active and claimable | ⚠️ | **Weakest check.** Labeled `Needs Triage` (no maintainer has blessed an approach yet) and there is **one closed** prior PR (#34112). **Mitigation:** no *open* PR competes for it; I engaged early (Step 8) to seek maintainer direction before coding. This is the exact Cycle-1 gap I'm closing. |
| 5 | Helpful context | ✅ | Exceptional: exact file/line root cause across `linear.cpp` + `_base.py`, a reproducer, and `beanscg`'s proposed regression-test shape. |
| 6 | Clear setup docs | ✅ | scikit-learn's *Building from source* guide; already validated in Cycle 1 (`1.10.dev0` editable build on this machine). |

**Green/red flags:** ✅ no assignees · ✅ no open PR · ✅ self-contained (no subtasks) · ✅ comment count = 1 · ⚠️ `Needs Triage` label (mitigated by engagement).

---

## Reproduction Process

> _Phase II — pending. Will build against the existing from-source editable install (`scikit-learn` fork, `1.10.dev0`) and confirm `clf.n_iter_` is garbage / `ConvergenceWarning` fires at `max_iter=10_000_000`, then capture the internal `n_iter_` buffer to show the slot-0-vs-garbage split._

### Environment Setup

Reusing the Cycle-1 from-source build at `~/PycharmProjects/scikit-learn` (editable, `1.10.dev0`, Python 3.14, Homebrew `libomp`). **Note for this issue:** because the root cause is in compiled C++ (`linear.cpp`), any fix there requires **recompiling** the extension (`pip install --editable . --no-build-isolation`) — unlike the Cycle-1 pure-Python fix, which took effect on the next import.

### Steps to Reproduce

_Pending Phase II — see the snippet above._

### Reproduction Evidence

_Pending Phase II._

---

## Solution Approach

### Analysis

_Initial (pre-implementation):_ The maintainer-independent facts are clear from the thread — the OOB read in `get_n_iter()` is the root cause. The open design question (and the reason it sits in `Needs Triage`) is **where** to fix it:

1. **C++** — add an `MCSVM_CS` case to `get_n_iter()` so it copies a single slot (the reporter's one-liner). Fixes it at the source but edits **vendored** LIBLINEAR code, which scikit-learn is cautious about.
2. **Cython** — size the `n_iter_` buffer to 1 for the CS solver in `_liblinear.pyx`, so the OOB loop never happens. Avoids touching vendored C++.
3. **Python** — in `_fit_liblinear`, read only slot `[0]` when the solver is CS. Least invasive, but leaves the C++ OOB read latent.

Deciding between these is precisely what I asked the maintainers about in my engagement comment (Step 8). I will finalize the approach once a maintainer weighs in.

### Implementation Plan (UMPIRE)

- **Understand:** CS `n_iter_` must be a single stable count; today it's an OOB heap read for K≥3, also causing a false `ConvergenceWarning`.
- **Match:** the existing `nr_class == 2 → labels = 1` special case in `get_n_iter()` is the precedent to mirror for `MCSVM_CS`.
- **Plan:** (1) add a failing regression test in `sklearn/svm/tests/test_svm.py` per `beanscg`'s shape — 3-class CS fit, assert `n_iter_` stable/bounded and no `ConvergenceWarning`; (2) apply the fix at the maintainer-agreed layer; (3) rebuild, run the SVM test suite, add a changelog fragment.
- **Implement / Review / Evaluate:** Phase III.

---

## Testing Strategy

> _Phase III — pending._ Planned (from `beanscg`'s proposed shape):
- [ ] `test_linearsvc_crammer_singer_n_iter_*` — a 3-class `LinearSVC(multi_class="crammer_singer", max_iter=10_000_000)` fit asserts `n_iter_` is a small, stable, `<= max_iter` integer.
- [ ] Same fixture asserts **no** `ConvergenceWarning` is emitted for the converged fit.
- [ ] Existing `sklearn/svm/tests/test_svm.py` still passes (no regression for OvR / binary paths).
- [ ] Changelog fragment under `doc/whats_new/upcoming_changes/`.

---

## Implementation Notes

### Week 1 Progress (Phase I — Issue Selection)

- **Selected #34029** after running the Step 5 checklist against four candidates and rejecting the three that failed the *claimability* check (#33981, #34074, #34312, #34032) — the Cycle-1 lesson applied deliberately.
- **Verified claimability via full-thread reading** (Step 4): confirmed the issue is open, unassigned, has **no open PR** (only one closed attempt, #34112, to learn from), and that the root cause is fully localized in the thread.
- **Reused the existing fork** `AhmedKhan-GH/scikit-learn` (created in Cycle 1) — no new fork needed; Phase III work will happen on a new branch.
- **Posted an engagement comment** (Step 8) introducing myself, confirming the reproduction intent, and asking the maintainers which of the three fix layers they prefer — seeking direction *before* coding, given the `Needs Triage` label.

### Code Changes

_Pending Phase III._

---

## Pull Request

**PR Link:** _Pending Phase IV._

**PR Description:** _Pending._

**Maintainer Feedback:** _Pending._

**Status:** _Not yet opened (Phase I complete)._

---

## Learnings & Reflections

### Technical Skills Gained

_In progress — will grow each phase._ Cycle-2 focus: reading a C++ → Cython → Python boundary, editing/recompiling a compiled extension, and reproducing a non-deterministic (ASLR-dependent) memory bug.

### What I'd Do Differently (carried over from Cycle 1)

The single biggest Cycle-1 takeaway — **vet claimability by reading the full comment thread and all linked PRs (open *and* closed) before committing** — is baked into this cycle's selection. It's why I passed on #33981 and #34074 despite their "0 open PRs" appearing clean at a glance.

---

## Resources Used

- [scikit-learn issue #34029](https://github.com/scikit-learn/scikit-learn/issues/34029) — the issue being fixed
- [Closed PR #34112](https://github.com/scikit-learn/scikit-learn/pull/34112) — prior attempt (learning material)
- [scikit-learn Contributing Guide](https://scikit-learn.org/stable/developers/contributing.html) — dev setup and PR process
- [scikit-learn Building from source](https://scikit-learn.org/stable/developers/advanced_installation.html) — the from-source build (reused from Cycle 1)
- [LIBLINEAR](https://www.csie.ntu.edu.tw/~cjlin/liblinear/) — the vendored solver library where the root cause lives

---

_Portions of my Phase I research (issue triage, candidate vetting) were assisted by AI tooling and reviewed by me before inclusion, consistent with scikit-learn's AI-assistance disclosure policy. I am responsible for every line in this repository and in any pull request I submit._
