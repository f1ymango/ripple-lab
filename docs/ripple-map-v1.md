# Ripple map v1: dynamic, instant vs adapted, checked against SUMO

Phase 1, layer L3; checklist row "Ripple map v1 by perturbation (instant vs
adapted)". Phase 1 exit test: "ripple map matches SUMO perturbation on the
test set". Started 1 Dec 2026 on the project lead's go-ahead.

## What the roadmap asks (section 4, L3)

For each lever: ΔJ (change in network cost); a **footprint** (links and
times where delay rises or falls beyond a threshold) with **reach** and
**lag**; in two modes, **instant** (routes held fixed) and **adapted**
(drivers re-route). Flag a lever **counter-intuitive** when instant and
adapted differ in sign, or when most of the adapted effect lands outside the
area the lever was meant to help. Evaluate the map by sign accuracy, rank
correlation and footprint overlap against brute-force high-fidelity
perturbation.

The lab's static scan (`ripple_lab/ripple.py`, E0) does this for static
equilibrium. v1 is the dynamic version.

## Literature

- **Link removal and re-assignment is the standard vulnerability method**:
  the Network Robustness Index (Scott, Novak, Aultman-Hall and Guo 2006, J.
  Transport Geography 14(3)) and link importance and site exposure
  (Jenelius, Petersen and Mattsson 2006,
  [TR-A 40(7)](https://ideas.repec.org/a/eee/transa/v40y2006i7p537-560.html)).
  Both are static and adapted-only; the instant/adapted split is new here.
- **Static indicators miss spillback.** Knoop, Snelder, van Zuylen and
  Hoogendoorn (2012, [TR-A 46(5)](https://ideas.repec.org/a/eee/transa/v46y2012i5p843-854.html))
  compared link indicators with dynamically simulated blockades on networks
  of up to 468 links: the indicators predict the delay poorly, largely
  because spillback is not in them; an earlier study found that without
  spillback the most vulnerable links cannot be identified
  ([EJTIR 2008](https://core.ac.uk/download/268416133.pdf)).
- **How many drivers re-route is a calibrated parameter.** En-route
  behaviour is modelled as inertia and compliance (Srinivasan and
  Mahmassani 2000); in heavy congestion re-routing helps less
  ([FHWA DTA guidebook](https://ops.fhwa.dot.gov/publications/fhwahop13015/sec9.htm)).
- **Counter-intuitive closures exist in real cities**: Youn, Gastner and
  Jeong (2008) found streets whose closure would cut travel time in Boston,
  London and New York.

## Method

**Engine.** UNsim, Python path, no capacity drop (v1). Route choice as in the
scenario (DUO, multipoint travel times); fixed splits stay fixed.

**Modes.**

- *Adapted*: the perturbed scenario with its own route choice.
- *Instant*: the baseline run's route trees (next link per node, destination
  and update period) are recorded and replayed in the perturbed run, so
  every driver makes the baseline's choice at every node and time.
- In fixed-split scenarios both modes are the same run.

**Levers** (one at a time, whole horizon unless stated):

- `lane-1`: one lane closed on a link with at least two lanes;
- `lane+1`: one lane added to a link;
- `close`: the link removed (adapted only; in instant mode held routes run
  into a missing link, reported as "blocked");
- on E1 only, `lane-1 from 30`: one lane closed from minute 30 to the end
  (for lag).

**Measures.** J = total time spent, including origin and ramp waiting
(veh-h). Per link and 5-minute bin, the change in vehicle-time. A link is in
the **footprint** when its total |Δ| exceeds max(2 veh-h, 5% of |ΔJ|);
origin waiting counts as a pseudo-link "entry". **Reach**: the largest
distance (km, along links, either direction) from the lever link to a
footprint link. **Lag**: per footprint link, the start of the first bin with
|Δ| ≥ 0.5 veh-h, minus the lever's start.

**Flags.** *Sign flip*: instant and adapted ΔJ of opposite sign, both above
max(2 veh-h, 2% of J). *Out of area*: more than half of the adapted
positive Δ outside the lever link and its adjacent links. *Paradox*:
adapted ΔJ against the naive expectation (`lane-1`/`close` lower J,
`lane+1` raises it).

**SUMO truth.** The same levers on the SUMO adapter, 10 seeds, with E2's
calibrated Krauss type. Adapted: SUMO's rerouting device as in E2. Instant:
each vehicle replays its route from the same seed's baseline run (SUMO's
vehicle-route output). ΔJ per seed against the same seed's baseline;
"significant" = |mean| > 2 sd.

**Test set** (existing scenarios; multipoint variants):

| Scenario | Route choice | Levers |
|---|---|---|
| Two routes (`two_routes`, multipoint) | DUO | `lane-1` on in, a1, a2, b2, out; `lane+1` on all six; `close` a1, b1, a2, b2 |
| Daganzo spillback (`daganzo_spillback`, multipoint) | DUO | the same |
| Dynamic Braess with bridge (`braess_dynamic`, bridge_multipoint, S-B 6.1 km as in E2) | DUO | `lane-1` on the 2-lane links, `lane+1` on all, `close` on every link except in |
| E1 corridor (normal) | fixed splits | `lane-1` on M1-M8; `lane+1` on M8; `lane-1 from 30` on M8 |

The planned 3×3 grid is **dropped from v1**: its nodes carry crossing
streams, which UNsim's node model passes without conflict and SUMO's
unsignalised junctions make yield; that would test junction models, not the
ripple map. Grids come with signals.

## Known answers (derived before any run)

1. **E1 (fixed splits): instant = adapted exactly** for every lever.
2. **Braess: closing the bridge lowers J in adapted mode** and is flagged a
   paradox. E2's UNsim runs give the size: bridge open 928 veh-h, closed
   698, so ΔJ = **−230 veh-h** (±15%).
3. **Two routes, `lane+1` on b1** (bottleneck 1,800 → 3,600 veh/h).
   Baseline equilibrium: every trip costs route 2's 216 s plus 36 + 36 s on
   in and out = 288 s; 6,750 trips → 540 veh-h. Adapted: everyone takes
   route 1 with no queue, 216 s → 405 veh-h, ΔJ ≈ **−135**. Instant: the
   baseline's split (1,800 on route 1, 900 on route 2) is held; route 1
   loses its queue (216 s), route 2 stays 288 s → (4,500 × 216 + 2,250 ×
   288) / 3,600 = 450 veh-h, ΔJ ≈ **−90**. Declared: adapted −135 ± 20%,
   instant −90 ± 20%, adapted below instant.
4. **Lag on E1** (`lane-1 from 30` on M8: 2 → 1 lane, 2,000 veh/h). The
   queue starts at the lane drop at minute 30 and grows back through M7
   (1 km, 3 lanes). Shock speed from the free state upstream (about 3,370
   veh/h, density 33.7 veh/km) to the queue (2,000 veh/h; 3 lanes at 666.7
   veh/h/lane, w = 15.385 km/h, 106.7 veh/km/lane, 320 veh/km):
   (2,000 − 3,370) / (320 − 33.7) = −4.8 km/h, faster as demand rises
   towards minute 60. So the tail crosses J3 into M6 after about **10-13
   minutes**. Declared: M7's lag ≤ 5 min; M6's lag 5-20 min.

## Tolerances against SUMO (declared before any SUMO run)

Separately for instant and adapted, over all levers of the test set whose
SUMO ΔJ is significant:

| Measure | Pass |
|---|---|
| Sign accuracy | ≥ 80% |
| Rank correlation (Spearman) of ΔJ | ≥ 0.7 |
| Footprint overlap (Jaccard of footprint link sets, by sign) | mean ≥ 0.5 |

The exit test is met if all three pass in both modes; otherwise the map is
reported per scenario family and mode, and the failures are the result.

## Changes after declaring (disclosed)

- **Left-lane closures in SUMO for `lane-1` levers** (1 Dec 2026, after the
  first SUMO attempt failed, before any scoring). The adapter closes the
  rightmost lanes for an incident; but a one-lane road feeding a wider one
  connects to its lane 0 only, so closing lane 0 cut the connection and a
  replayed route had "no valid route" (Braess, `lane-1` on A-E). The ripple
  levers now carry `rpl_side: "left"` and close the leftmost lane; UNsim has
  no lanes and is unaffected. The first attempt's 587 runs were not saved
  (no partial save then) and were rerun; the script now saves every run and
  records a failed run instead of stopping.
- **Lane closures never cut a connection** (1 Dec 2026, after the second
  SUMO run, after its first scoring). Left-lane closures cut other
  connections: netconvert joins a two-lane edge to a one-lane edge from the
  left lane only (two routes and Daganzo `a1`→`b1`, `b1`→`out`; Braess
  `S-A1`, `B-B1`), and E1's off-ramps leave from the left lane (M1, M3, M5).
  Replayed routes then failed ("no valid route"; 90 runs). Worse, in
  adapted mode SUMO re-routed around the cut and finished: on those six
  route-network levers the run was a turn ban, not a lane closure (for
  example Daganzo `lane-1 a1` +13,531 veh-h in SUMO against +0.6 in
  UNsim). The adapter now closes the preferred side's lanes unless that
  leaves a connection to a next edge, or from a previous edge, with no open
  lane; then the other side (`SumoEngine._lanes_to_close`, tested). The rule
  leaves every other lever's lanes as they were, so their runs stand. The
  150 runs of the nine affected levers are set aside in
  `results/ripple_v1/ripple_v1_cut_levers.jsonl` and were rerun with the
  fix (150 runs, none failed). A first scoring without them (instant sign
  0.48, ρ 0.71, Jaccard 0.30; adapted 0.70, 0.85, 0.42) also failed the
  exit test; the table below is the complete set.
- Lag is computed over every link the lever touches (|Δ| > 2 veh-h), not
  only footprint links, because a large ΔJ's relative threshold dropped
  short links; decided after the known-answer check, before any SUMO run.

## Not in v1

A configurable re-routing share (UNsim's DUO is all-or-none; needs
multi-class demand), gradient-based screening (Phase 2), metering and speed
levers in the map (v2), the capacity drop in replayed runs, demand
ensembles.

## Results (1 Dec 2026)

UNsim known answers: all four hold (`tests/test_ripple_dynamic.py`):
Braess bridge closure −229.8 veh-h, flagged a paradox; two routes `lane+1
b1` adapted −155, instant −88; E1 instant = adapted; lag M7 0 min, M6 10
min.

SUMO: 1,040 runs (10 seeds) plus the 150 reruns after the lane-closure fix;
every lever scored, no failed runs. Data: `results/ripple_v1/ripple_v1.json`;
figure `results/ripple_v1/fig_ripple_v1_agreement.png`.

| Mode | Significant levers | Sign accuracy (≥ 0.8) | Spearman (≥ 0.7) | Jaccard (≥ 0.5) |
|---|---|---|---|---|
| Instant | 29 of 46 | 0.55 fail | 0.69 fail | 0.31 fail |
| Adapted | 43 of 61 | 0.70 fail | 0.77 pass | 0.41 fail |

Per scenario (adapted; n significant): two routes sign 0.75, ρ 0.81,
Jaccard 0.48 (12); Daganzo 0.57, 0.84, 0.51 (7); Braess 0.79, 0.74, 0.34
(14); E1 0.60, 0.93, 0.34 (10). Instant: two routes 0.71, 0.94, 0.40 (7);
Daganzo 0.25, 0.77, 0.50 (4); Braess 0.50, 0.73, 0.11 (8); E1 as adapted.

**Verdict: the exit test is not met.** Rank correlation passes in adapted
mode only, just (0.77); sign accuracy and footprint overlap fail in both.

## Findings

1. **The map misses effects it cannot see.** Of the sign misses, 12 of 13
   (instant) and 10 of 13 (adapted) are levers where UNsim's ΔJ is exactly
   0: lanes added or removed on links that are not UNsim's bottleneck
   (`lane+1` on entry links, `lane-1` on E1's M1, M2, M4, M6). Where UNsim
   predicts any effect, its sign is right 94% (instant) and 91% (adapted)
   of the time, and footprint overlap is 0.46 / 0.51. In SUMO these links
   matter a great deal: on E1, one lane closed on M1 costs +17,881 ± 233
   veh-h, M3 +24,162, M5 +30,008, M6 +2,434, M7 +36,188, where UNsim gives
   0, 27, 69, 0 and 84. Every 3 → 2 closure on E1 breaks down in SUMO; in
   UNsim two lanes still carry the flow.
   An LTM link's capacity only matters when it binds; SUMO's lanes lose
   capacity to lane changing near ramps and lane drops, which the link
   model has no term for. This is the same gap E2 found on the route
   networks.
2. **SUMO's effects are several times larger.** SUMO's baselines are 2-7
   times UNsim's J (two routes 2,693 vs 561 veh-h; Braess 6,493 vs 928;
   Daganzo 8,909 vs 4,447; E1 7,890 vs 3,484), and the lever effects scale
   with them (Braess bridge closure −2,152 vs −230; two routes `lane+1 b1`
   adapted −1,659 vs −155). Rank correlation survives this; absolute ΔJ
   does not.
3. **Lane geometry differs on a two-lane link feeding a one-lane link.**
   In SUMO only the left lane of Braess `S-A1` and `B-B1` connects onward,
   so the link already works as one lane and closing the other changes
   little (`lane-1 S-A1` adapted: SUMO +59 ± 205, not significant; UNsim
   +3,736). UNsim counts both lanes' capacity up to the node. `lane-1
   B-B1` adapted is an opposite sign (+105 vs −733).
4. **Opposite signs not yet explained**: two routes `close b1` (UNsim
   −20, SUMO +2,531, while `close a1` agrees at −648) and `lane-1 b2`
   adapted (+13 vs −290); Braess `lane-1 S-B` instant (+922 vs −478).
5. **UNsim's DUO oscillates.** Two routes `lane-1 a1`: adapted +4,069 vs
   instant +794 in UNsim; SUMO gives +1,191 and +966. Instant agrees;
   UNsim's all-or-nothing re-routing every update period swings the whole
   demand between routes. A model artefact, not a ripple.
6. **Replay is cheaper than rerouting in SUMO**: the instant baselines
   (routes replayed, rerouting off) are lower than the adapted ones (two
   routes 2,137 vs 2,693; Daganzo 7,104 vs 8,909). Each mode is scored
   against its own baseline, so this does not bias ΔJ.

What it means for the roadmap: UNsim's ripple map is a fair **ranking** of
levers with route choice (adapted ρ 0.77), not a predictor of signs or
footprints, and blind to lanes on links that are not already binding. Closing that gap needs a lane-change
capacity term in the link model (or SUMO in the loop for such levers), and
route-choice dynamics aligned between the engines; both are decisions for
the project lead.
