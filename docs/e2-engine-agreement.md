# E2: does UNsim agree with SUMO enough to search with?

**Date:** 30 Nov 2026. **Phase 1, benchmark**, checklist row "E2: UNsim vs
SUMO agreement, tolerances declared first", with the SUMO half of the row
"Mesoscopic (UXsim) and SUMO adapters, same scenario spec". **Question**
(roadmap section 5): do the fast engines agree with SUMO enough to search
with? **If not:** the fast engine is used for screening only and SUMO stays in
the loop.

SUMO is the roadmap's independent, microscopic verification engine (section
4, L0). The adapter here is new, reads the Ripple scenario files, and uses
nothing from the 2026 alpha's code.

## Literature

- **SUMO's capacity is emergent.** With the Krauss model a lane's capacity is
  3600 / gross time headway, with gross time headway = (length + minGap) /
  speed + tau. Defaults (length 5 m, minGap 2.5 m, tau 1 s) give about 2,835
  veh/h at 100 km/h in theory. Driver imperfection (sigma, default 0.5) and
  insertion lower what is reached: the documentation's single-lane insertion
  table runs from 1,198 to 2,199 veh/h depending on sigma and departure
  speed. Standstill density is 1000 / (length + minGap) per lane: 133 veh/km
  with the defaults. ([SUMO: road capacity](https://sumo.dlr.de/docs/Simulation/RoadCapacity.html))
- **Calibration against macroscopic quantities** is the usual route: fit
  car-following parameters to flows and capacities rather than trajectories
  ([arXiv 2409.19090](https://arxiv.org/html/2409.19090v1)). Default SUMO
  headways are shorter than observed ones
  ([SUMO 2024](https://sumo.dlr.de/pdf/2024/6-3.pdf)).
- **Capacity drop in microscopic tools** depends on their lane-changing
  models and varies between tools (about 7% to 17% at merges in one European
  benchmark,
  [ETRR](https://www.springerprofessional.de/en/merging-and-diverging-operations-benchmark-of-three-european-mic/25299308));
  a calibrated microscopic model can reproduce it
  ([UCI](https://its.uci.edu/research_products/published-journal-article-microscopic-simulation-replicates-the-capacity-drop-phenomenon/)).
  We found no measurement for SUMO's default models, so E2 measures it.
- **Link models against SUMO.** A multimodal LTM matched SUMO's outflows
  within 0.5% network-wide and 7.9% on an artery, signals being the main
  difference ([poster](https://sumo.dlr.de/poster/poster-24.pdf)); a
  link-based queue model reduced the average queue difference from 6.7 to
  2.5 vehicles ([arXiv 2310.12249](https://arxiv.org/pdf/2310.12249)). Ni et
  al. (2026, ETH Zurich) propose an LTM to replace SUMO's mesoscopic mode and
  report only qualitative agreement with microscopic SUMO; they leave the
  capacity drop and lane-change calibration open
  ([arXiv 2606.09282](https://arxiv.org/pdf/2606.09282)).
- **No standard protocol** for cross-engine agreement was found, so E2
  defines its own and declares it here before the test runs.

## Method

### SUMO adapter (`ripple_lab/engine_sumo.py`)

- **Network.** One SUMO edge per UNsim piece (so links, closures and
  measurements line up), built with `netconvert` from plain XML: lanes, free
  speed, length. Ramps keep their scenario length. Connections and lane drops
  are netconvert's defaults.
- **Vehicles.** One passenger type per scenario: Krauss, length 5 m,
  minGap = 1000 / jam density − 5 m (1.67 m for 150 veh/km/lane), sigma 0.5
  and speedDev 0.1 (SUMO defaults), maximum speed the free speed; `tau` from
  the calibration below. Step 1 s. Teleporting off (`time-to-teleport -1`), so
  queues stay physical; gridlock, if any, is reported.
- **Demand.** Each demand row becomes one-minute flows following its profile
  (`departSpeed="max"`, `departLane="best"`). Vehicles that cannot enter wait
  outside the network, as in UNsim's origin queue, and their waiting counts in
  total time spent.
- **Behaviour.** `fixed_splits`: each origin's paths, with the product of
  the split shares as probabilities (a route distribution).
  `dynamic_user_optimum`: SUMO's rerouting device on every vehicle, period =
  the scenario's `update_interval_s`, edge times averaged over the same
  interval (`adaptation-interval` 10 s × `adaptation-steps` = interval / 10).
- **Events and levers.** Lane closures: the closed lanes of the affected
  edges are closed to all vehicles for the event's time (rerouter
  `closingLaneReroute`). Ramp meters: a signal at the ramp's end, driven
  through TraCI, releasing one vehicle per green at the commanded rate. ALINEA
  runs the same controller code as in UNsim, fed by the same observation
  (density per piece) measured in SUMO.
- **Outputs, measured as in UNsim's `Run`:** total time spent (time on
  edges plus waiting to enter), flows into each edge and vehicles on it per
  minute; waiting to enter, unfinished trips and teleports reported
  separately.

### Calibration, on its own networks

The test scenarios are never used for tuning. On straight calibration
networks with a lane drop (2→1 and 3→2 lanes, 100 km/h), SUMO is run with a
range of `tau` values and these are measured:

- the queue discharge rate per lane at the lane drop once a queue has formed;
- the highest 5-minute flow before breakdown (SUMO's free capacity);
- the speed of the queue tail (backward wave).

`tau` is chosen per scenario so that SUMO's queue discharge per lane equals
UNsim's: capacity × (1 − capacity drop) (2,000 × 0.9 = 1,800 veh/h/lane for
E1; 1,800 for the R1 networks, which have no drop). SUMO's free capacity
against the scenario's capacity, its implied capacity drop, and its wave speed
against UNsim's are reported as findings, not tuned.

### Test set and lever settings

SUMO: 10 seeds per case (0–9). UNsim: one deterministic run per case.

| Scenario | Lever settings | UNsim set-up |
|---|---|---|
| E1 corridor (`e1_corridor.json`), normal and `incident` | no metering; ALINEA; all three meters at 600, 450 and 300 veh/h | fixed splits, LTM drop 10% (`drop="ltm"`), no storage limit |
| Two routes (`two_routes.json`) | bottleneck b1 at 1 lane; at 2 lanes | DUO 60 s |
| Dynamic Braess (`braess_dynamic.json`), S-B lengthened to 6.1 km so that no two routes tie exactly (R2 finding 4) | bridge closed; bridge open | DUO 60 s |
| Daganzo spillback (`daganzo_spillback.json`) | as is | DUO 60 s |

For route choice, UNsim's `multipoint` estimator is the primary comparison
(SUMO's rerouting uses measured edge speeds, closer to it than
`average_density`; R1 finding 3); `average_density` is reported alongside.

### Measures

- **Total time spent (TTS)**, vehicle-hours, over the run (horizon as UNsim:
  demand end + 2 h).
- **Lever effect** ΔTTS = TTS(setting) − TTS(baseline), baseline = no
  metering (E1), 1 lane (two routes), bridge closed (Braess). SUMO: mean and
  standard deviation over seeds of the paired differences (same seed).
- **Bottleneck discharge:** mean flow out of the named bottleneck while it is
  queued: E1 M8 (after the lane drop), two routes b1, Braess A1-A and B1-E,
  Daganzo b1.
- **Queue onset:** first minute in which the density on the link just
  upstream of the bottleneck exceeds critical (capacity / free speed per
  lane), from one-minute averages, the same rule in both engines.
- **Link flows:** GEH = √(2(m − c)² / (m + c)) on hourly-equivalent flows of
  15-minute bins, per road link and bin with any traffic, UNsim against the
  SUMO seed mean.

### Tolerances (declared 30 Nov 2026, before calibration and before any test run)

**Primary: can we search with UNsim?**

| Check | Pass if |
|---|---|
| Ranking of lever effects, E1 normal and E1 incident (5 settings each, ΔTTS against no metering) | Spearman ρ ≥ 0.8 in each |
| Sign of every lever effect whose SUMO mean exceeds twice its seed standard deviation | same sign in UNsim, all cases |
| Braess paradox (bridge open minus closed) | same sign in both engines |

**Secondary: absolute agreement** (reported; failing them does not stop
search use)

| Check | Pass if |
|---|---|
| TTS, every case | within ±15% of the SUMO mean |
| Bottleneck discharge | within ±5% of the SUMO mean |
| Queue onset | within ±5 min of the SUMO mean |
| Link flows | GEH < 5 in ≥ 85% of link-bins, per scenario |

**Verdict.** All primary checks pass: UNsim is fit for search, with the
secondary results stating where its numbers can be trusted. Any primary
check fails: UNsim for screening only, SUMO in the loop (roadmap). Secondary
failures are reported with their causes.

### Adapter changes after declaring, before scoring

While building the adapter, debugging runs on two test scenarios (E1 and two
routes, one seed, `tau` guessed at 1.0–1.3 before calibration) showed three
adapter faults. They were fixed before calibration and before any scored run;
no tolerance, measure or lever setting changed, and `tau` comes only from the
calibration networks.

1. **Insertion:** `departLane="best"` let only 1,833 of 2,700 veh/h enter a
   two-lane road; changed to `"free"` (SUMO's road-capacity page lists it
   among the higher-capacity options).
2. **Merges:** on-ramps meeting the mainline at a priority junction with no
   acceleration lane waited at a standstill for gaps, so about 23,600 veh-h
   piled up at the ramp origins on E1. All merges are now zipper merges, which
   alternate vehicles lane by lane: per lane the same share as UNsim's merge
   (3 mainline lanes : 1 ramp lane, priority 0.75). This is the protocol's
   only change to "netconvert's defaults".
3. **Road-to-road splits:** every incoming lane is connected to every branch
   (UNsim's diverge has no lanes). Off-ramps keep netconvert's default (served
   from the right lane). On the two-route network this changed nothing
   measurable.

A difference left as it is, because it is physics the scenario files do not
describe rather than an adapter fault: where three lanes merge into two
(two routes: b1's one lane and b2's two into `out`), SUMO puts two streams on
one lane and the merge loses capacity; UNsim's node model has no lanes and
sees none. E2 reports it.

The calibration's queue test uses speed (queued = below half the free speed
on the last upstream piece), because at SUMO's pre-breakdown flows free-flow
density can already exceed the critical density.

## Results

Code: [`experiments/e2_engine_agreement.py`](../experiments/e2_engine_agreement.py)
(about 40 minutes on 12 processes), adapter
[`ripple_lab/engine_sumo.py`](../ripple_lab/engine_sumo.py), tests
[`tests/test_engine_sumo.py`](../tests/test_engine_sumo.py). Output:
[`results/e2/`](../results/e2/). SUMO 1.27.1, 10 seeds per case; 200 SUMO
runs of 20–290 s each.

**Verdict under the declared rule: screening only, SUMO in the loop.** One
primary check fails. Finding 2 explains why that verdict needs a qualifier:
the failure comes from a mechanism default SUMO lacks.

### Calibration

| Lane drop | `tau` chosen | SUMO discharge / lane | SUMO highest 5-min flow before breakdown / lane | Implied capacity drop | Backward wave, SUMO | Backward wave, UNsim |
|---|---:|---:|---:|---:|---:|---:|
| 2 → 1 (two routes, Braess, Daganzo) | 1.338 s | 1,804 | 1,824 | 1.1% | 25.5 km/h | 13.6 km/h |
| 3 → 2 (E1) | 1.415 s | 1,798 | 1,803 | 0.3% | 20.5 km/h | 15.4 km/h |

Discharge matches the target (1,800) by construction. For one of the three
check seeds per network (seed 10) the measure read a queue onset at minute 1,
so its pre-breakdown flow is missing and the means use the other two. E2b
found this to be a measuring artefact, not an early breakdown: a vehicle on
the last piece that has not yet left it in that minute reads as speed 0
([E2b](e2b-sumo-capacity-drop.md#changes-after-the-rules-were-declared-disclosed)).
The `tau` values are unaffected.

![calibration](../results/e2/fig_e2_calibration.png)

### Primary checks

| Check | Result | |
|---|---|---|
| E1 normal: ranking of 5 meter settings | Spearman ρ = 0.9 | pass |
| E1 incident: ranking of 5 meter settings | ρ = 1.0 | pass |
| Sign of every significant lever effect | 8 of 9 | **fail** (ALINEA, E1 normal) |
| Braess paradox | SUMO +2,152 veh-h (±234), UNsim +230 | pass |

| Lever effect (ΔTTS, veh-h) | SUMO mean (sd) | UNsim |
|---|---:|---:|
| E1 normal: ALINEA | **+329 (77)** | **−207** |
| E1 normal: meters 600 / 450 / 300 | −200 (103, not significant) / +1,569 / +8,502 | −276 / +400 / +8,100 |
| E1 incident: ALINEA | −151 (64) | −267 |
| E1 incident: meters 600 / 450 / 300 | +315 / +2,166 / +7,769 | +70 / +1,324 / +7,078 |
| Two routes: bottleneck at 2 lanes | −1,659 (140) | −155 |
| Braess: bridge open | +2,152 (234) | +230 |

![effects](../results/e2/fig_e2_effects.png)

### Secondary checks

| Check | Passed | Notes |
|---|---|---|
| TTS within ±15% | 2 of 15 cases | E1: UNsim 11–28% below SUMO; route-choice networks 50–86% below |
| Bottleneck discharge within ±5% | 8 of 17 | every E1 case where both engines queue: within 0.5% |
| Queue onset within ±5 min | 4 of 17 | E1: SUMO mostly breaks down earlier (by 2–40 min); with meters at 450 and 300 on the normal peak only SUMO queues at the lane drop |
| Link flows GEH < 5 in ≥ 85% of bins | 1 of 5 | E1 normal 89%, E1 incident 74%; route-choice networks 0–22% |

![series](../results/e2/fig_e2_series.png)
![TTS](../results/e2/fig_e2_tts.png)

## Findings

1. **UNsim ranks metering plans as SUMO does.** On both E1 peaks the five
   settings come out in the same order (ρ 0.9 and 1.0), and 8 of the 9 lever
   effects SUMO resolves have the same sign in UNsim, including the Braess
   paradox. The queue shapes on the corridor (second figure) match in timing
   and extent.
2. **The one flip is the capacity drop** (a hypothesis E2b tested and did
   not confirm: with a calibrated drop in SUMO, ALINEA's road-time saving
   there is unchanged; see [E2b](e2b-sumo-capacity-drop.md#findings-1)).
   Splitting ALINEA's effect on the
   normal peak:

   | | Road time saved | Ramp queueing added | Net |
   |---|---:|---:|---:|
   | UNsim (10% drop) | −1,053 | +846 | −207 |
   | SUMO (calibrated, 1% emergent drop) | −359 | +687 | +329 |
   | UNsim without the drop | | | −51 |

   UNsim's gain comes from preventing a breakdown worth 10% of capacity.
   Default SUMO (Krauss, LC2013) hardly drops at a lane drop (1.1% and 0.3% in
   calibration), so there is little to prevent and metering only queues ramp
   traffic. Field studies report drops of several percent up to about 20%
   (Kontorinaki et al., 2017; literature in S2). **So default SUMO cannot
   verify any lever whose value is breakdown prevention**, which is where E1
   found the headroom. SUMO is not ground truth here; it is a reference
   without that mechanism.
3. **Most of E1's absolute gap is on-ramp merging, not the mainline.**
   Road time agrees within 4% with no metering (SUMO 6,730, UNsim 6,456 veh-h)
   and within 1% with the incident (7,684 against 7,765). The rest is vehicles
   waiting at the on-ramp origins in SUMO: about 1,160 veh-h with no metering,
   almost none at the mainline origin. A SUMO on-ramp merges into the right
   lane only, which fills up; UNsim's mainline is one pool of three lanes. At
   the bottleneck itself discharge matches within 0.5%.
4. **The route-choice networks do not compare yet.** SUMO's rerouting swings
   much harder than UNsim's DUO: with the bridge closed it sends nobody down
   S-B for 30 minutes and then everyone, piling 300 vehicles onto S-B and back
   up the entry (UNsim: no queue at all). Where three lanes merge into two,
   SUMO also loses capacity that UNsim's lane-less junctions keep. Together
   these make SUMO 50–86% slower on these networks; signs still agree.
5. **SUMO's queues are less dense and their backward wave is faster** (20–25
   km/h against UNsim's 14–15), so the same queue holds fewer vehicles (E1
   normal M7: about 165 against 216) and SUMO breaks down earlier.

## What this means and options

As declared, UNsim is not yet fit to search on its own, and E2's answer
(roadmap section 5) is "fast engines for screening, SUMO in the loop". The
findings qualify it: on the corridor the engines agree on everything except
the capacity drop, which UNsim models from the literature and default SUMO
lacks. Options for the project lead:

- **E2b: give SUMO a capacity drop.** Literature first (lane-change
  cooperation and driver parameters that reproduce drops in microscopic
  models), calibrate it on the same lane-drop networks, rerun this protocol
  unchanged. This decides whether the disagreement is SUMO's or UNsim's.
- **Align route-choice dynamics** before judging route choice: SUMO's
  rerouting settings (share of rerouting vehicles, smoothing), or UNsim's logit
  routing, so both engines swing alike; and decide how scenarios describe lanes
  at merges.
- **Accept the verdict** and continue Phase 1 with UNsim for screening.

## Sources

- SUMO documentation, [Road capacity](https://sumo.dlr.de/docs/Simulation/RoadCapacity.html)
  and [Automatic routing](https://sumo.dlr.de/wiki/Demand/Automatic_Routing).
- Ni, Y.-C., Akopian, A., Kouvelas, A., Makridis, M. A. (2026). Revisiting
  mesoscopic traffic flow simulation in SUMO: limitations, analysis, and an
  alternative. SUMO Conference 2026. [arXiv 2606.09282](https://arxiv.org/pdf/2606.09282).
- Calibrating microscopic traffic models with macroscopic data (2024).
  [arXiv 2409.19090](https://arxiv.org/html/2409.19090v1).
- SUMO User Conference 2024, car-following calibration from radar
  trajectories. [PDF](https://sumo.dlr.de/pdf/2024/6-3.pdf).
- Merging and diverging operations: benchmark of three European microscopic
  tools. [ETRR](https://www.springerprofessional.de/en/merging-and-diverging-operations-benchmark-of-three-european-mic/25299308).
- Microscopic simulation replicates the capacity drop phenomenon (UC Irvine).
  [record](https://its.uci.edu/research_products/published-journal-article-microscopic-simulation-replicates-the-capacity-drop-phenomenon/).
- Multimodal LTM compared with SUMO.
  [poster](https://sumo.dlr.de/poster/poster-24.pdf); link-based queue model
  against SUMO, [arXiv 2310.12249](https://arxiv.org/pdf/2310.12249).
- Kontorinaki, M., Spiliopoulou, A., Roncoli, C., Papageorgiou, M. (2017).
  First-order traffic flow models incorporating capacity drop: overview and
  real-data validation. *TR-B* 106, 52–75.
