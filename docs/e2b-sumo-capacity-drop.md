# E2b: a capacity drop in SUMO, then E2 again

Phase 1, benchmark layer; checklist row "E2: UNsim vs SUMO agreement". A
follow-up to [E2](e2-engine-agreement.md), chosen by the project lead on
30 Nov 2026.

**Question.** E2's one failed primary check was a sign flip: ALINEA on the
normal E1 peak saves 207 veh-h in UNsim and costs 329 in SUMO. UNsim's gain
comes from preventing a 10% capacity drop at the lane drop; default SUMO
(Krauss, LC2013) showed a drop of only 1.1% and 0.3% on the calibration
roads. If SUMO is given a capacity drop of the size UNsim assumes, does the
sign agree, and does the E2 verdict change?

## Literature

- **Default SUMO overestimates bottleneck capacity.** A SUMO lane-drop study
  compares two car-following models and reports that Krauss overestimates
  the bottleneck's capacity and lane flow distribution
  ([IEEE 11118854](https://ieeexplore.ieee.org/document/11118854); title
  and search snippet only, numbers not checked). SUMO's mesoscopic model
  uses the same headway in free flow and in jams, which explicitly leaves the
  drop out ([arXiv 2606.09282](https://arxiv.org/pdf/2606.09282)). E2's
  calibration agrees: about 1%.
- **Reaction time matters more than acceleration spread.** Yuan, Knoop and
  Hoogendoorn (2017) show that the spread of accelerations between drivers
  lowers queue discharge less than field data; a reaction time reproduces
  the observed discharge rates, and a speed-dependent reaction time
  reproduces their rise with speed in congestion
  ([Transportation Science 51(3), 852-862](https://ideas.repec.org/a/inm/ortrsc/v51y2017i3p852-862.html);
  [thesis](https://pure.tudelft.nl/ws/files/9248781/thesis_Kai_Yuan.pdf)).
  Trajectory data point the same way: hesitant drivers who are slow to
  accelerate after braking are a main contributor
  ([SWIFTraj, arXiv 2602.22563](https://arxiv.org/pdf/2602.22563)).
- **Memory effect.** Treiber and Helbing (2003) let the desired time gap grow
  after time spent in congested traffic (jam/free gap ratio about 1.8),
  which produces a drop and scattered flow-density data
  ([arXiv cond-mat/0304337](https://arxiv.org/abs/cond-mat/0304337)).
  Treiber, Kesting and Helbing offer a rival, variance-driven account
  ([arXiv physics/0508222](https://arxiv.org/abs/physics/0508222)).
- **Size.** Field drops range from a few percent to about 20%
  ([Yuan and Laval, geometric Brownian motion model](https://www.tandfonline.com/doi/full/10.1080/21680566.2018.1518169)).
  UNsim's E1 uses 10%.
- **What SUMO 1.27 offers** (checked against the installed schema and the
  documentation):
  - EIDM (Salles, Kaufmann and Reuss, SUMO 2020) with `treaction` (reaction
    interval) and a drive-off curve (`taccmax`, time to reach full
    acceleration after drive-off; `Mflatness`; `Mbegin`). It needs
    sub-second steps (0.05-0.5 s) and is not compatible with
    `actionStepLength`.
    ([EIDM](https://sumo.dlr.de/docs/Car-Following-Models/EIDM.html),
    [SUMO 2020 paper](https://eclipse.dev/sumo/documents/2020/SUMO2020_paper_28.pdf))
  - For every model: `actionStepLength` (decision interval, i.e. a reaction
    delay; rounded to a multiple of the step) and `maxAccelProfile` with
    `speedTable` (speed-dependent maximum acceleration).
    ([car-following models](https://sumo.dlr.de/docs/Car-Following-Models/index.html),
    [vehicle types](https://sumo.dlr.de/docs/Definition_of_Vehicles%2C_Vehicle_Types%2C_and_Routes.html))
  - Nothing implements the memory effect; it would need TraCI.

## Rules (declared 30 Nov 2026, before any E2b run)

**Candidates**, each only a vehicle-type setting:

| Id | Mechanism | Settings screened | Step |
|---|---|---|---|
| A | EIDM: reaction interval and slow drive-off (Yuan et al.; Salles et al.) | `treaction` 0.5 or 1.0 s; `taccmax` 1.2 or 3.0 s; `Mflatness` 2 or 5; other EIDM parameters at their defaults | 0.5 s |
| B | Krauss with a reaction delay and weaker acceleration at low speed | `actionStepLength` 1.0, 1.5 or 2.0 s; `maxAccelProfile` none, or 1.0 / 1.5 / 2.6 / 2.6 m/s² at 0 / 5 / 15 / 30 m/s | 0.5 s |
| C | Memory effect through TraCI (`tau` up after time slow) | only if no A or B candidate qualifies | 0.5 s |

For each setting, `tau` is swept (1.0 to 2.0 s in steps of 0.2) on E2's two
calibration roads (2→1 and 3→2 lanes, seeds 0-2) and interpolated to give
1,800 veh/h/lane discharge, exactly as in E2. The test scenarios are not
used.

**A setting qualifies** if, at its fitted `tau` on confirmation seeds 10-12,
on both roads:

1. queue discharge is 1,800 veh/h/lane ±5%;
2. the implied drop (1 − discharge / highest 5-minute flow before breakdown)
   is between 5% and 20%;
3. the drop persists: the queue is present in at least 80% of the minutes
   from five minutes after onset to the end of the peak;
4. no collisions and no teleports.

**Choice.** Among qualifying settings, the one whose 3→2 implied drop is
closest to 10% (E1 uses 3→2).

**Where it is used.** Only in cases whose UNsim side has the drop: the ten E1
cases. The route-choice networks and Daganzo have no drop in UNsim and keep
E2's Krauss type. SUMO runs are deterministic given the inputs and seed, so
those cases' E2 runs are reused unchanged; UNsim's runs are reused too
(engine unchanged).

**Rerun.** Same cases, seeds, measures, tolerances and verdict rule as E2.
Default-SUMO results stay in the report as the reference.

**Known-answer test.** On the 3→2 road with the chosen type, flow after
breakdown is at least 5% below the highest flow before it; the adapter's
existing conservation and meter tests still pass.

**Outcomes.** ALINEA sign agrees → the E2 flip was missing physics in SUMO.
It still flips → a finding against UNsim's metering gain. No candidate
qualifies → SUMO cannot check levers whose value is preventing breakdown,
and that is recorded.

**Left out:** route-choice dynamics, lane-based merge loss, the backward-wave
gap (reported if it shifts), UXsim.

## Changes after the rules were declared (disclosed)

- **Queue onset measure (fixed after the first screening, before the
  rules were applied to final data).** The lane-drop measure, inherited from
  E2's calibration, called a minute "queued" when the speed estimated on the
  last 500 m before the drop fell below 50 km/h. In every seed-10 run it
  read an onset at minute 1: a vehicle on the piece that has not yet left it
  in that minute reads as speed 0. That run then had no pre-breakdown flow
  and failed the persistence rule. Onset now needs three queued minutes in a
  row. The `tau` fits were kept (discharge uses only queued minutes and moves
  little); the confirmation runs (seeds 10-12) were repeated with the fixed
  measure. The first screening is kept as `results/e2b/e2b_screening_first.json.gz`.
- **E2 is affected the same way.** E2's calibration check also read onset
  at minute 1 for seed 10 on both roads, so its reported drops (1.1% and
  0.3%) rest on seeds 11 and 12 only. E2's `tau` values are unaffected.
- No rule, tolerance or candidate was changed.

## Results (screening, 1 Dec 2026)

SUMO 1.27.1, step 0.5 s. 14 candidate settings × 6 `tau` × 2 roads × 3 seeds,
then confirmation at the fitted `tau` on seeds 10-12. Raw data:
`results/e2b/e2b_screening.json.gz`; summary `e2b_screening.json`.

**No setting qualifies.** By the declared rule, the E1 rerun does not run.

| Setting | 2→1: `tau`, implied drop | 3→2: `tau`, implied drop | Fails |
|---|---|---|---|
| EIDM, 8 settings (`treaction` 0.5/1.0, `taccmax` 1.2/3.0, `Mflatness` 2/5) | 1.22-1.40 s; **8.6% to 19.4%** | 1.47-1.53 s; **1.2% to 4.6%** | drop on 3→2 |
| Krauss, `actionStepLength` 1.0 s | no `tau` ≥ 1.0 s reaches 1,800 (best 1,481 veh/h/lane) | 1.14 s; **13.2%** (seeds 10.6, 16.7, 12.0%) | discharge on 2→1 |
| Krauss, `actionStepLength` 1.0 s + acceleration profile | no `tau` reaches 1,800 on either road | | discharge |
| Krauss, `actionStepLength` 1.5 or 2.0 s (± profile) | no `tau` reaches 1,800; collisions when `tau` < `actionStepLength` | | discharge, safety |

Every fitted setting had a persistent queue (≥ 99% of minutes) and no
collisions or teleports at its fitted `tau`; discharge was 1,784-1,806
veh/h/lane, inside ±5%.

![drop by road](../results/e2b/fig_e2b_drop_by_road.png)

![screening](../results/e2b/fig_e2b_screening.png)

## Findings

1. **EIDM's drop depends on the merge.** With one lane left (2→1), EIDM's
   slow drive-off gives drops across the field range, growing with
   `taccmax` (time to full acceleration): about 9% at 1.2 s, 15-19% at
   3.0 s. Where three lanes merge into two (E1's case) it gives 1-5%, below
   the declared range in every setting. A plausible reading, not tested here:
   with two lanes downstream the queue's head is a zip of two lanes into
   the remaining two, and drivers who accelerate slowly are covered by the
   other lane's gaps.
2. **A Krauss reaction delay gives the E1-sized drop but too little
   discharge on one lane.** `actionStepLength` 1.0 s at `tau` 1.14 s gives
   13% on 3→2 with discharge on target. On 2→1 the same delay cuts discharge
   to at most 1,481 veh/h/lane at `tau` 1.0 s; lower `tau` is below the
   reaction time, which SUMO's documentation warns against and which the
   sweep did not include. Longer delays (1.5, 2.0 s) collapse discharge
   further. Adding the low-speed acceleration profile lowers discharge below
   target on both roads at every `tau` swept.
3. **No one setting gives a drop of the size UNsim assumes on both lane-drop
   types.** So, by the declared outcome, the SUMO adapter cannot yet check
   levers whose value is preventing breakdown at both kinds of bottleneck.

## Candidate C: memory effect (declared 1 Dec 2026, before any C run)

Chosen by the project lead after the screening above, as the declared
fallback.

**Model** (Treiber and Helbing 2003, Phys. Rev. E 68, 046119;
[arXiv cond-mat/0304337](https://arxiv.org/abs/cond-mat/0304337), read in
full via [ar5iv](https://ar5iv.labs.arxiv.org/html/cond-mat/0304337)).
Each driver carries a subjective level of service λ in [0, 1] that relaxes
towards the instantaneous level of service λ₀ = v / v₀ with adaptation time
τ (their Eq. 3 and 5): dλ/dt = (λ₀ − λ) / τ. The desired time gap follows
λ (their Eq. 6): T(λ) = T₀ [β + λ (1 − β)], so T₀ in free traffic and
β T₀ in a jam. Only T is coupled, as in the paper. Their values:
β = 1.8 (T_jam / T₀), τ = 600 s; the paper says adaptation happens over "a
few minutes" and gives no range.

**In SUMO.** Krauss as in E2 (same `sigma`, acceleration, `minGap`), step
0.5 s; SUMO's `tau` plays T. Through TraCI, every 1 s each vehicle's λ is
updated from its speed (v₀ = the scenario's highest free speed, λ₀ capped at
1; λ = 1 at departure) and its `tau` set to T(λ), rounded to 0.05 s (set
only when the rounded value changes). The swept `tau` of the screening is T₀.

**Settings screened:** β 1.4 or 1.8; τ 120, 300 or 600 s (6 settings).
T₀ swept 0.6 to 1.4 s in steps of 0.1 and interpolated to 1,800 veh/h/lane
discharge, as before. Same two roads, seeds, qualification rules and choice
rule (3→2 implied drop closest to 10%) as A and B. If C qualifies, the E1
rerun follows as declared above, with the same memory model.

## Results, candidate C (1 Dec 2026)

6 settings × 9 T₀ × 2 roads × 3 seeds, then confirmation on seeds 10-12.
Raw: `results/e2b/e2b_c_screening.json.gz`; summary `e2b_c_screening.json`.
About two minutes per TraCI run.

**Four settings qualify.** The declared choice (3→2 implied drop closest to
10%) is **β 1.4, τ 300 s**, at T₀ = 1.29 s on the 3→2 road (1.27 s on 2→1).

| Setting | 2→1: T₀, drop (seeds) | 3→2: T₀, drop (seeds) | Qualifies |
|---|---|---|---|
| β 1.4, τ 120 s | 1.265 s, 4.5% (4.1, 0.3, 8.9) | 1.271 s, 8.7% | no: 2→1 drop |
| **β 1.4, τ 300 s** | 1.27 s, 9.4% (13.6, 1.2, 12.6) | **1.29 s, 7.9%** (8.5, 8.1, 7.0) | **yes, chosen** |
| β 1.4, τ 600 s | 1.312 s, 10.5% | 1.338 s, 7.8% | yes |
| β 1.8, τ 120 s | 1.049 s, 12.9% | 1.068 s, 14.4% | yes |
| β 1.8, τ 300 s | 1.066 s, 21.2% | 1.094 s, 18.6% | no: 2→1 drop above 20% |
| β 1.8, τ 600 s | 1.131 s, 19.2% | 1.165 s, 15.7% | yes |

All fitted settings discharge 1,793-1,804 veh/h/lane, queue in ≥ 98% of
minutes after onset, and had no collisions or teleports.

![C drop by road](../results/e2b/fig_e2b_c_drop_by_road.png)

**Findings.** Unlike EIDM and the Krauss reaction delay, the memory effect
gives a drop of the field size on both lane-drop types. The drop grows with β
(1.4 → 8-10%, 1.8 → 13-21%) and, at β 1.8, with τ from 120 to 300 s. The
chosen setting's 2→1 drop is uneven across seeds (1.2% to 13.6%): on one
seed the pre-breakdown peak was low. The 3→2 road, which E1 uses, is steady
(7.0-8.5%), a little under UNsim's 10%.

**Next by the declared rule:** the E1 rerun with this setting (ten cases, ten
seeds, TraCI at 0.5 s). Estimated several hours; it waits for the project
lead's go-ahead.

## Options after A and B (the project lead chose C)

- **C, the declared fallback:** the memory effect through TraCI (`tau`
  raised for vehicles that have been slow). The rules say C runs only if
  no A or B candidate qualifies, which is now the case. Cost: new code, and
  a TraCI loop over every vehicle is much slower than plain SUMO.
- **A new, narrower rule, declared now:** qualify on the 3→2 road only,
  because E1, the only scenario with a drop in UNsim, has a 3→2 lane drop.
  Krauss with `actionStepLength` 1.0 s would be chosen. This rule is decided
  after seeing the screening, so its E1 rerun would count as exploratory,
  not as the E2b result. About an hour of compute (Krauss at 0.5 s, 100 runs).
- **Stop here:** record that SUMO's built-in models do not give one drop for
  both lane-drop types; E2's verdict stays "screening only; SUMO in the loop".
