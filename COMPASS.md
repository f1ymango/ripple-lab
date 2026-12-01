# Ripple Lab compass

Read this before choosing the next step. Update it whenever a step closes or
the focus changes. Roadmap: [docs/next-phase-scope-and-roadmap-2026-11-28.md](../docs/next-phase-scope-and-roadmap-2026-11-28.md).
Tracker: [README.md](README.md#tracker).

## Where we are

- **Phase:** 1 — Ripple Lab v0.1: engine and benchmark (L0 physics engine
  and local loops, plus the benchmark around it).
- **Phase 1 exit:** E2 tolerances met; literature baselines reproduced in
  direction; ripple map v1 matches SUMO perturbation on the test set.
- **Current focus (set 1 Dec 2026):** E2 closed. Declared verdict "fit for
  search" (after E2b gave SUMO a capacity drop), with one caveat from the
  ALINEA diagnosis: the size of a metering gain depends on the merge
  priority, which is uncalibrated (ALINEA on E1: −207 veh-h at 0.75, about 0
  at 0.95). Decided by the project lead: report that sensitivity (rule 8)
  and move on; calibration goes to the real-data track
  ([write-up](docs/e2b-sumo-capacity-drop.md#diagnosis-why-alinea-differs-1-dec-2026)).
  Ripple map v1 run (1 Dec 2026): the exit test "ripple map matches SUMO
  perturbation" is **not met**. UNsim ranks adapted levers like SUMO (ρ
  0.77; instant 0.69) but calls lanes on non-binding links exactly zero,
  where SUMO sees lane-changing losses; signs 0.55 / 0.70, footprint
  overlap 0.31 / 0.41.
  Next: the project lead decides how Phase 1 answers that (a lane-change
  capacity term in the link model, SUMO in the loop for such levers, or a
  narrower claim for the map). Aligning route-choice dynamics between UNsim and
  SUMO remains open.
- **E2 (roadmap section 5):** "Do the fast engines agree with SUMO enough to
  search with?" Cross-engine comparison, tolerances declared in advance. If
  no: fast engines only for screening, SUMO kept in the loop. (Earlier docs
  loosely called E2 "a network with route choice"; route choice is a
  prerequisite, not E2 itself.)

## Phase 1 checklist

| Item | Layer | Status |
|---|---|---|
| Engine choice (S1: UNsim, JAX) | L0 | Done |
| Capacity drop (S2) | L0 | Done |
| Ramp metering, lane closures, per-step capacities | L0 | Done |
| Ramp storage guardrail (`storage=True`) | L0 | Done (S5) |
| Restart and predict from any state; demand noise | L0 | Done (S4) |
| Dynamic route choice from scenario files | L0 | Done (R1, R2) |
| E2: UNsim vs SUMO agreement, tolerances declared first (needs a SUMO adapter) | benchmark | Done: fit for search by the declared rule (after E2b's SUMO drop); metering gains reported with merge-priority sensitivity (rule 8); route-choice networks still differ |
| Speed limits | L0 | Done: UNsim (capacity c(v), both paths; unsimulated crossing delay reported) and SUMO via TraCI ([write-up](docs/speed-limits-unsim.md)) |
| Signals (fixed-time, actuated, max-pressure) | L0 | Not started |
| Moving jams (inverted-lambda link model) | L0 | Not started |
| Mesoscopic (UXsim) and SUMO adapters, same scenario spec | L0 | SUMO done (E2); UXsim not started |
| Scenario library (textbook, grids, OSM districts, incidents) | benchmark | Five scenarios so far (adds two routes, Daganzo spillback, dynamic Braess) |
| Reference controllers (fixed-time, actuated, max-pressure, ALINEA, VSL, perimeter, closure search) | L0 | ALINEA only |
| Ripple map v1 by perturbation (instant vs adapted) | L3 | Run: exit test not met (adapted ranks agree; signs and footprints miss levers on non-binding links) ([write-up](docs/ripple-map-v1.md#results-1-dec-2026)) |
| Gymnasium/PettingZoo environment API, metrics, leaderboard format | benchmark | v0.1 done: `RippleEnv`, `RippleParallelEnv`, scoring with storage guardrail, baseline rows ([format](docs/benchmark-format.md)) |

## Work done ahead of its phase

S3–S5 (optimal metering, MPC, plan tracking) are Phase 3 (L4 supervisor)
questions on one corridor. Kept because they grew engine features Phase 3
needs, showed the capacity drop changes the best strategy, and (S5) showed
that with real ramp storage, metering alone gets about 10% over ALINEA: the
rest of the headroom needs other levers. Closed 30 Nov 2026. Do not extend
this thread further in Phase 1 without the project lead's say-so.

## Rules before every new step

1. **Name it:** which phase, which layer (L0–L6), which checklist row above.
2. **If it is not on the current phase's checklist, stop and ask the project lead**
   before starting. "The last result's next step" is not a reason on its own.
3. **Report scoped:** what I'm doing, which component, how it fits the
   trajectory; numbers after, as evidence.
4. Literature first; results only from experiments; never invent data.
5. When a step closes: update this file, the tracker, and the update log.
6. Knowledge found in conversation (literature, landscape, design reasons)
   goes into a document, not only into chat.
7. At each phase exit, re-check the existing-solutions table (roadmap
   section 6) for new neighbours.
8. **Metering and other merge-dependent gains are reported with their
   sensitivity to the merge priority** (at least 0.75, 0.85 and 0.95) until
   the priority is calibrated from field data (E2b diagnosis; project lead,
   1 Dec 2026).
