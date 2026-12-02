# Ripple Lab v0.1: public release plan

**Date:** 2 Dec 2026. **Phase 1 exit step** ("Release publicly", roadmap
section 9). **Status:** plan accepted by the project lead (2 Dec 2026), with all
recommendations Q1-Q7. Steps A-C done 2 Dec 2026: this repository, v0.1.0.
Step D (the parent repository's pointer) is a pull request there.

**Decided so far (project lead, 2 Dec 2026):** `lab/` moves to its own
repository at public release; the Phase 1 checklist rows still open carry
into Phase 2.

## 1. What "release" means here

`f1ymango/ripple` is already public under MIT, so `lab/` is visible today.
The release is:

1. a standalone repository holding what is now `lab/`, with its history;
2. a tagged version (v0.1.0) with release notes;
3. a front page that an outside researcher can use: what it is, how to
   install it, what v0.1 covers and what it does not.

Publishing to PyPI is a separate choice (Q3).

## 2. Audit of `lab/` (2 Dec 2026)

| Check | Finding | Action |
|---|---|---|
| Licence | `lab/` is MIT. Dependencies: UNsim Apache-2.0, cma BSD-3-Clause, the rest permissive. Nothing is vendored. | Copy `LICENSE` into the new repository. No NOTICE file needed. |
| Code depending on the alpha | None: no imports from `src/`, no paths out of `lab/` in code. | None. |
| Links out of `lab/` | Four: README to the roadmap and to `PROJECT_STATUS.md`; `docs/engine-spike-s1.md` to the roadmap; `docs/data-sources.md` to the alpha's data docs. | Fix (step A3). |
| Third-party data | None tracked. Scenarios are synthetic (Braess, two routes, Daganzo, E1 corridor, signal scenarios). | State "no third-party data" in the README. |
| Size | 155 tracked files. The largest tracked results are about 11 MB (gzip). The 38 MB and 48 MB partial files are untracked. | Keep the results in the repository; the docs link to their figures. |
| Provenance | Results record `commit`, `dirty` and `source_sha256`. The 19 result files (18 tracked, plus the signals run) record 12 distinct commits, all of which touch `lab/`, so all survive a split. A split rewrites every commit ID; the source hashes do not change. | Write an old-to-new commit map into the new repository (step B2). |
| CI | The parent's `tests.yml` runs the alpha's suite only; `lab/` has no CI. The lab suite takes about 5 min locally; SUMO tests skip when SUMO is absent. | Add CI (step A6). |
| Packaging | `pyproject.toml` has no `[build-system]`, version 0.0.1, no readme or URLs. | Fix (step A4). |
| Commit authors | All 21 `lab/` commits have the same author, whose address is already public in the parent repository. | None. |
| Uncommitted work | The signals step and the Phase 1 exit records. | Commit first (step A1); the split only takes committed history. |

## 3. Decisions for the project lead

Decided 2 Dec 2026: the project lead accepted every recommendation below.

| # | Question | Recommendation | Why |
|---|---|---|---|
| Q1 | Repository name and owner | `f1ymango/ripple-lab` | Matches the package name `ripple-lab`. |
| Q2 | Version | `0.1.0`, with a "research preview" status | The roadmap calls this Ripple Lab v0.1; the API is young and UNsim is pinned. |
| Q3 | PyPI | Not at v0.1; install from GitHub | UNsim is pinned and the adapter uses some of its private names, so the package is fragile outside a pinned environment. Revisit once that is resolved. Check that the name is free before deciding. |
| Q4 | History | Carry `lab/`'s history across (`git subtree split`) | Keeps authorship and dates, and lets results trace to their commits through the commit map. |
| Q5 | The roadmap document | Move it into the new repository; leave a pointer in the parent | It is the lab's scope and plan. Its alpha sections are lessons, which fits the "lessons only" rule. |
| Q6 | What stays in the parent repository | Replace `lab/` with a one-page pointer, after the new repository is live | One home for the code avoids two drifting copies. The parent's history keeps everything. |
| Q7 | Internal working files (COMPASS, tracker, update log, dated write-ups) | Publish them, moved off the front page | An open research log with tolerances declared before runs is part of the benchmark's credibility. |

## 4. Steps

Steps marked **outward** need the project lead's explicit go-ahead at the
time. All others are local.

### A. Prepare, in this repository, on the Phase 1 branch

1. Commit the signals step and the exit records.
2. **Outward:** push the branch and open a pull request into `main`; merge it
   (project lead).
3. Fix the four outward links: point to the moved roadmap (Q5); replace the
   `PROJECT_STATUS.md` and alpha data links with a one-line pointer to the
   parent repository.
4. Packaging: add `[build-system]`; set the package to `ripple_lab`, the
   version to 0.1.0, `readme`, classifiers and project URLs; check that
   `pip install .` and `pip install .[dev,env]` work from a clean
   environment.
5. Front page. A new short `README.md`:
   - what Ripple Lab is and the question it serves;
   - install and a quick start (load a scenario, run a controller, read the
     metrics);
   - what v0.1 contains (section 5) and what it does not;
   - how results are produced (tolerances declared first, provenance);
   - related tools, including LightSim and sumoITScontrol;
   - citing and licence.

   The experiment sections, tracker and update log move to
   `docs/research-log.md`; COMPASS stays as it is.
6. CI: `.github/workflows/tests.yml` on Linux, Python 3.12 and 3.13,
   `pip install .[dev,env]`, `pytest -q`.
7. `CITATION.cff`.
8. Read LightSim's repository and add it to the tool survey and to the
   front page's related tools, so the claims about what is new are checked.
9. Fresh-clone check: clone, create a new environment, install, run the
   tests and the quick start.

### B. Split, locally

1. `git subtree split --prefix=lab -b ripple-lab-split` and inspect the
   result: file list, commit count, a clean test run from that branch.
2. Write `docs/provenance-commit-map.md` (old commit, new commit, subject) so
   results that record an old commit can be traced.

### C. Publish

1. **Outward:** create the repository (Q1), public, MIT.
2. **Outward:** push the split branch as `main`; confirm CI passes.
3. **Outward:** tag `v0.1.0` and publish release notes (what is in it, what
   is not, how to cite).
4. **Outward, later and optional:** PyPI (Q3).

### D. Parent repository

1. **Outward (pull request):** replace `lab/` with a pointer README; update
   `AGENTS.md`, `CLAUDE.md` and `PROJECT_STATUS.md`; leave a pointer where
   the roadmap was. The tag `judge-facing-2026-10-18` and the final
   submission materials are not touched.
2. The parent's CI is unaffected: it never ran `lab/`.

### E. Afterwards

1. Working instructions (`CLAUDE.md`, `AGENTS.md`) for the new repository.
2. Phase 2 starts in the new repository.

## 5. What v0.1 contains

Contains (Phase 1 checklist, done):

- UNsim-based engine, Python and JAX paths: capacity drop, ramp metering
  with storage, lane closures, per-step capacities, speed limits, signals
  (fixed-time, actuated, max-pressure), dynamic route choice, restart from
  any state, demand noise;
- SUMO adapter for cross-checks;
- scenario specification v0.2 and the scenarios built on it;
- reference controllers: ALINEA, fixed-time (Webster), actuated, max-pressure
  (Kouvelas MP1, MP2);
- ripple map v1.1 by perturbation;
- Gymnasium and PettingZoo environments, metrics and leaderboard format;
- the experiments with their declared tolerances and results, including
  the tests that were not met.

Does not contain (carried into Phase 2): moving jams, the UXsim adapter, VSL
feedback, perimeter and closure-search controllers, a wider scenario
library, signal levers in the benchmark environments.

## 6. Done when

- the new repository's CI passes on a fresh clone;
- no link points into the parent repository except the deliberate pointer;
- no third-party data, credentials or personal data beyond commit authorship;
- every figure on the front page renders on GitHub;
- the commit map covers every commit that a result file records;
- the parent repository points to the new one, with its competition tag and
  materials unchanged.
