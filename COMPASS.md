# Ripple Lab compass

Read this before choosing the next step. Update it whenever a step closes or
the focus changes. Roadmap: [docs/roadmap.md](docs/roadmap.md).
Tracker: [docs/research-log.md](docs/research-log.md#tracker).

## Where we are

- **Phase:** 1 — Ripple Lab v0.1: engine and benchmark (L0 physics engine
  and local loops, plus the benchmark around it). **Closed 2 Dec 2026**
  (exit criteria met, v0.1.0 released); Phase 2 not yet opened.
- **Phase 1 exit:** E2 tolerances met (done); literature baselines
  reproduced in direction (closed 2 Dec 2026 with a narrower claim: the
  Kouvelas design, [decision](docs/signals-literature-and-plan.md#decision-2-dec-2026));
  ripple map matches SUMO
  perturbation on the test set (closed 2 Dec 2026 with a narrower claim:
  confident levers only, [decision](docs/ripple-map-v1-1.md#decision-2-dec-2026)).
- **Current focus (set 2 Dec 2026):** E2 closed. Declared verdict "fit for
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
  Ripple map v1.1 run (2 Dec 2026, fresh test, tolerances declared first):
  **not met**. With field closure capacity and the drop, the levers UNsim is
  confident about pass in both modes (sign 0.85 / 0.84, ρ 0.88 / 0.89,
  Jaccard 0.62 / 0.58), but the "verify" flag catches only 4 of 7 / 4 of 6
  of its misses (SUMO lane-connection effects at a diverge, which the flag
  cannot see). SUMO's closures lose no capacity (1,800 veh/h/lane; field
  1,400-1,450).
  Decided by the project lead (2 Dec 2026): option (a), the narrower claim;
  option (c), SUMO closure and drop calibration, goes to the real-data track.
  Decided by the project lead (2 Dec 2026): meet the remaining exit
  criterion, literature baselines in direction, by building signals (no
  SUMO in the comparison). Built and run the same day
  ([write-up](docs/signals-literature-and-plan.md#6-results-2-dec-2026)):
  known answers K1-K8 pass; the Kouvelas et al. (2014) design is reproduced
  (fixed-time carries only its own demand, MP1 carries both, MP below
  mismatched fixed-time, MP1 below MP2); MP2 oscillates and misses the
  stability rule; on the 3x3 city grid MP1 is **behind** Webster fixed-time
  at moderate demand (−20%) and ahead at high (+13%), with a strong
  dependence on the MP decision interval (post hoc). Proposed reading not
  met (D3 for MP2, D6).
  Decided by the project lead (2 Dec 2026): option (a), the narrower claim
  (Kouvelas design reproduced; city grid, MP2 and actuated near saturation
  reported as found). A declared max-pressure tuning study goes to a later
  phase.
  **All three Phase 1 exit criteria are now closed.** Rule 7 re-check done
  ([roadmap section 6](docs/roadmap.md#6-existing-solutions-and-their-gaps)):
  the gap holds; new neighbours LightSim (signals benchmark), a GCN-LSTM
  incident-response evaluator (I-4) and GNN-MPC under incidents.
  Decided by the project lead (2 Dec 2026): `lab/` moves to its own
  repository at public release; the checklist rows still open (moving jams,
  UXsim adapter, VSL feedback, perimeter and closure search controllers,
  scenario library, signals in the benchmark environments) carry into
  Phase 2.
  Released 2 Dec 2026 as v0.1.0 in its own repository, `f1ymango/ripple-lab`
  ([plan](docs/public-release-plan.md); no PyPI yet). **Phase 1 is closed.**
  Next: the project lead opens Phase 2 (world model; roadmap section 9) and
  its checklist, which starts with the rows carried over above.
  Aligning route-choice dynamics between UNsim and SUMO remains open.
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
| Signals (fixed-time, actuated, max-pressure) | L0 | Done: UNsim, both paths, spec v0.2; known answers K1-K8 pass ([write-up](docs/signals-literature-and-plan.md)); not yet in the benchmark environments |
| Moving jams (inverted-lambda link model) | L0 | Not started |
| Mesoscopic (UXsim) and SUMO adapters, same scenario spec | L0 | SUMO done (E2); UXsim not started |
| Scenario library (textbook, grids, OSM districts, incidents) | benchmark | Five scenarios so far (adds two routes, Daganzo spillback, dynamic Braess) |
| Reference controllers (fixed-time, actuated, max-pressure, ALINEA, VSL, perimeter, closure search) | L0 | ALINEA, fixed-time (Webster), actuated, max-pressure (Kouvelas MP1, MP2); VSL feedback, perimeter and closure search not started |
| Ripple map v1 by perturbation (instant vs adapted) | L3 | Run: exit test not met (adapted ranks agree; signs and footprints miss levers on non-binding links) ([write-up](docs/ripple-map-v1.md#results-1-dec-2026)) |
| Ripple map v1.1: closure capacity from the literature, capacity drop on, low-confidence flag, fresh test with tolerances declared first (project lead, 1 Dec 2026) | L3 | Done 2 Dec 2026, narrower claim (project lead): declared test not met (flag recall short). Confident levers pass (sign 0.85 / 0.84, ρ 0.88 / 0.89, Jaccard 0.62 / 0.58); flag recall 0.57 / 0.67 (needs 0.8) ([write-up](docs/ripple-map-v1-1.md#results-2-dec-2026)) |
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
