# Ripple map v1.1: closure capacity, drop on, a confidence flag, a fresh test

Phase 1, layer L3; checklist row "Ripple map v1.1" (added by the project
lead, 1 Dec 2026, after v1 failed the exit test "ripple map matches SUMO
perturbation on the test set"; [v1 results](ripple-map-v1.md#results-1-dec-2026)).
Status: run 2 Dec 2026; exit test **not met** (the confident levers pass, the
flag does not); [results](#results-2-dec-2026). Closed with a narrower claim
([decision](#decision-2-dec-2026)).

## Why

v1's sign misses are almost all levers UNsim calls exactly zero: a lane
closed or added on a link that is not UNsim's bottleneck. In SUMO, the same
closures on E1 break down (+17,900 to +36,200 veh-h). Two reasons, both
visible before any new run:

1. **UNsim gave a closed road its full per-lane capacity.** v1 ran UNsim
   with no capacity drop, so two open lanes carried 2 × 2,000 veh/h. SUMO's
   vehicle type was calibrated (E2) to discharge 1,800 veh/h/lane from a
   queue. Field data say a closure carries less again (below).
2. **SUMO is not field truth for closures either**: its lane changing near
   a closure is uncalibrated. So v1.1 also measures what SUMO's closures
   discharge and reports it against the field values, without tuning SUMO.

## Literature

- **Work-zone capacity.** FHWA's Traffic Analysis Toolbox Vol. XII
  ([ch. 4](https://ops.fhwa.dot.gov/publications/fhwahop12009/sec4.htm)),
  Table 28 (long-term freeway work zones, from HCM 2010), per open lane:
  2→1 1,400 pc/h/ln (range 1,200-1,800); 3→2 1,450 (1,300-1,600); 3→1
  1,450; 4→3 1,500; 4→2 1,450; 4→1 1,350. Table 27 (short-term): 1,200-1,600.
  Long-term zones can carry up to 150 pc/h/ln more than short-term ones
  (Kim, Lovell and Paracha 2001, cited there).
- **Field values sit below the HCM method.** An Iowa study found measured
  pre-breakdown capacities and queue discharge rates significantly lower
  than HCM-computed ones
  ([Iowa DOT](https://publications.iowa.gov/34060/1/adjustment_factors_for_HCM_freeway_wz_capacity_w_cvr.pdf));
  a Louisiana study found HCM 2016 overestimates by 6% on average, observed
  mean 1,310 pc/h/ln ([LTRC tech summary 642](https://www.ltrc.lsu.edu/pdf/2021/ts_642.pdf);
  summary only, the report itself could not be read).
- **Why closures lose capacity: lane changing.** Laval and Daganzo (2006,
  [TR-B 40(3)](https://ideas.repec.org/a/eee/transb/v40y2006i3p251-264.html)):
  lane changers leave voids that cut flow; a four-parameter model reproduces
  the bottleneck discharge drop. Laval, Cassidy and Daganzo (2007) apply it to
  merges ([ITS Berkeley](https://its.berkeley.edu/node/4102)). Jin (2010,
  [TR-B 44(8-9)](https://ideas.repec.org/a/eee/transb/v44yi8-9p1001-1021.html))
  puts a lane-changing intensity into the kinematic wave model, which lowers
  capacity where lanes are changed.
- **Capacity drop at lane drops** is real but debated in size: 5-18% at the
  I-805 merge (Chung, Rudjanakanoknad and Cassidy 2007, TR-B 41(1),
  [ITS Berkeley](https://its.berkeley.edu/node/4092)); Anderson and Davis
  (2018, 2020) found no evidence of a drop at three California bottlenecks
  (as summarised in [arXiv 2509.12636](https://arxiv.org/pdf/2509.12636)).
- **SUMO at closures.** SUMO's default lane-change model changes lanes
  instantly, which does not reproduce merging near a closure; work-zone
  studies tune `lcAssertive` and `lcPushy` to field data
  ([arXiv 2508.06544](https://arxiv.org/pdf/2508.06544)). No calibrated
  values were found.

## Plan (as proposed; approved 1 Dec 2026)

**What we build**

1. **Closure capacity in UNsim.** A scenario option `closure_capacity`:
   off by default (every earlier result unchanged); `"fhwa_long_term"` sets
   the capacity of a piece under a `lane_closure` event from Table 28 by
   normal → open lanes (cars only, so pc = veh). Treated as a queue
   discharge rate: with the drop on, capacity = value / (1 − drop), so the
   drop is not counted twice. Both engine paths (Python, JAX).
2. **Capacity drop on** (`drop="ltm"`, 10%) in the ripple map, as in E2.
3. **Low-confidence flag.** A lever is flagged "verify" when UNsim's |ΔJ|
   is below the footprint threshold and the perturbed link's peak 5-minute
   flow is at least 85% of its perturbed capacity: UNsim sees no effect,
   but the link is near the point where lane changing matters.
4. **SUMO closure discharge, reported.** Queue discharge per open lane at a
   3→2 and a 2→1 closure in SUMO (E2's vehicle type), against the field
   range. Not tuned.

**Fresh test (tolerances declared before the run).** The v1 networks at
demand × 1.15, plus the E1 incident peak; the same lever types. Held out in
demand and incident, not in network: disclosed. Exit test, both modes:

- over levers **not flagged**: sign accuracy ≥ 0.8, Spearman ≥ 0.7, mean
  Jaccard ≥ 0.5 (v1's tolerances, unchanged);
- the flag catches at least 80% of the levers SUMO finds significant and
  UNsim calls below threshold.

v1's test set is also rescored with v1.1, for continuity; it is not the
exit test, because v1.1 was designed after seeing it.

**Known answers (before any run)**

1. E1, `lane-1@30` on M8 (2 → 1 lane): UNsim's discharge past the closure
   is 1,400 veh/h ± 1%.
2. E1, one lane closed on M6 (3 → 2): UNsim's discharge past the closure is
   2 × 1,450 = 2,900 veh/h ± 1%; if the baseline's peak flow on M6 is above
   that (read from the baseline run before any SUMO run), ΔJ is above the
   footprint threshold.
3. With `closure_capacity` off, every v1 and E1-E2 result is unchanged to
   1e-12.
4. E1 `lane-1 M2`, `M4`, `M6` from v1 (UNsim 0, SUMO significant) are either
   no longer zero or flagged.

**Left out**: a lane-level model (Laval-Daganzo or Jin multilane; a later
phase), calibrating SUMO's lane changing, short-term closure values, heavy
vehicles (pc equivalents), a configurable re-routing share.

**Cost**: about half a day to build and test; the SUMO run is about 2
hours on 12 processes.

## Go-ahead and refinements (1 Dec 2026, before any SUMO run)

The project lead approved the plan. Settled while building, before any
SUMO run of v1.1 (the UNsim stage had been dry-run, nothing scored):

- **Where the drop applies.** The route networks have no capacity drop in
  their physics (as in E2 and R1, where SUMO was calibrated to their
  1,800 veh/h/lane without one), so "drop on" changes only E1. E1 has fixed
  splits, so its runs use the JAX drop path; the route networks stay on the
  Python path, where the route trees are replayed (with a zero drop the two
  paths are the same run, R2).
- **SUMO side unchanged from v1**: E2's calibrated Krauss type (queue
  discharge 1,800 veh/h/lane, calibrated against UNsim with the drop on E1),
  no memory effect. This is E2's original pairing.
- **The closure capacity applies to every closure**, including E1's incident
  (3 → 1 on M3: 1,450 per open lane).
- **"Near capacity"** is the lever link's peak 5-minute inflow in the
  baseline over the *tighter* of its capacities with and without the lever
  (for `lane+1` that is today's capacity; for `lane-1` the closure
  capacity), the worst piece of the link. `close` levers are never flagged.
- **Fresh set**: `two_routes`, `daganzo`, `braess` and E1 at demand × 1.15
  (same levers as v1), and E1's incident variant at normal demand with v1's
  E1 levers except `lane-1 M3` (the incident already closes M3; in SUMO
  the two closures together would shut every lane). 70 levers.
- **Known answers 1-3 hold** (`tests/test_closure_capacity.py`): discharge
  past a 2 → 1 closure 1,400 veh/h (with and without the drop); past a
  3 → 2 closure 2,900; no closure, no change. With the option off the lane
  capacity is kept (1,800 = 2,000 × 0.9 discharge). E1 `lane-1 M6` now
  costs +1,066 veh-h in UNsim (v1: 0; SUMO v1: +2,434), `lane-1 M2` +236
  (v1: 0; SUMO v1: +493).
- **SUMO run**: about 3 hours on 12 processes (E1 at 1.15 × demand is the
  slow part).

## Results (2 Dec 2026)

Run: `python -m experiments.ripple_map_v1_1` (SUMO 1.27.1, 10 seeds per
lever and mode, 12 processes, about 3 hours; no failed runs). The fresh set
has 70 levers; `close` levers exist only in the adapted mode, so the instant
mode has 55. Scores: [`ripple_v1_1.json`](../results/ripple_v1_1/ripple_v1_1.json);
every run: `ripple_v1_1_raw.json.gz`. The figure's titles were reworded after
the run and rescored from the saved runs (`--score`); the scores are
identical.

![UNsim vs SUMO ΔJ, fresh set](../results/ripple_v1_1/fig_ripple_v1_1_agreement.png)

**Exit test (declared before the run): not met.** The first part passes in
both modes; the flag falls short.

| Fresh set | Instant | Adapted | Tolerance |
|---|---|---|---|
| Significant in SUMO / all levers | 37 / 55 | 48 / 70 | |
| Confident (not flagged) among significant | 33 | 44 | |
| Sign accuracy, confident | **0.85** | **0.84** | ≥ 0.8 |
| Spearman, confident | **0.88** | **0.89** | ≥ 0.7 |
| Mean Jaccard, confident | **0.62** | **0.58** | ≥ 0.5 |
| Flag recall (SUMO significant, UNsim below threshold) | 4 / 7 = 0.57 | 4 / 6 = 0.67 | ≥ 0.8 |

Without the flag (all significant levers): sign 0.78 / 0.79, Spearman
0.89 / 0.89, Jaccard 0.58 / 0.55. By network, the closure levers on E1 agree
best: E1 × 1.15 sign 0.90, ρ 0.94, Jaccard 0.79 (10 levers); E1 incident
0.89, 0.92, 0.76 (9 levers). On the route networks Jaccard is 0.29-0.56.

**v1's test set, rescored with v1.1 (continuity, not a test).** Instant:
sign 0.72, ρ 0.89, Jaccard 0.50 (v1: 0.55, 0.69, 0.31). Adapted: 0.79,
0.86, 0.52 (v1: 0.70, 0.77, 0.41). The flag catches none of v1's misses
(0 of 7, 0 of 5): at v1's demand the entry links run at 0.75 of capacity,
below the declared 0.85; at × 1.15 they run at 0.86. The threshold was not
changed after seeing this.

**SUMO closure discharge (reported, not tuned).** Queue discharge per open
lane on E2's lane-drop network with a closure, 3 seeds each: 3 → 2 1,801
veh/h, 2 → 1 1,799. That is SUMO's queue discharge with no closure (1,800):
SUMO's closures lose no capacity. Field values (FHWA Table 28): 1,450
(1,300-1,600) and 1,400 (1,200-1,800). SUMO is above the 3 → 2 range and at
the top of the 2 → 1 range.

### Findings

1. **The confident part of the map holds on fresh data.** Where UNsim is
   not flagged, signs, ranks and footprints all pass in both modes. The
   closure capacity is what moved E1: v1's zeros there are now right-signed
   and ranked (ρ 0.94).
2. **The flag misses effects that are not capacity effects on the lever
   link.** Missed rows: instant `two_routes` `lane+1 a2`, `daganzo`
   `lane+1 a1` and `lane+1 a2`; adapted `daganzo` `lane+1 a2` and
   `close a2`. One is a `close` lever, never flagged by design. Four of five
   are on Daganzo's network. Checked in the network SUMO builds:
   - the lane count changes SUMO's lane connections at Daganzo's diverge;
   - in the baseline, `a1` (0.3 km, 2 lanes) reaches `b1` from its left lane
     only, and each lane of `in` leads to both `a1` and `a2`;
   - adding a lane on `a2` or `in`, or closing `a2`, changes those
     connections, and SUMO's effect lands on `in` and `a1` (footprints), not
     on the lever link;
   - UNsim sends no traffic on `a2` in the baseline, because route 2 is
     never chosen (Daganzo 1998), so its near-capacity ratio there is 0.

   Not explained: why `lane+1 b1` changes nothing in SUMO (−12 veh-h),
   although it lets both `a1` lanes reach `b1`. Also not explained: why
   adding a lane on `two_routes` `a2` costs time in SUMO (+308; v1 +414).
3. **E1 `lane-1 M4` has the wrong sign, and the capacity drop causes it.**
   - UNsim: −56 veh-h (× 1.15) and −25 (incident).
   - SUMO: +1,285 and +700.
   - M4 runs above its closed capacity. In UNsim the closure holds flow back
     from the downstream bottleneck and avoids part of its drop, a metering
     gain.
   - Without the drop, UNsim charges the same closure +3,239 veh-h (checked).
   - SUMO here is E2's pairing, without a drop, so it has nothing to gain.

   This is the merge-dependent kind of gain that rule 8 already makes us
   report with its sensitivity.

   The remaining adapted wrong signs (`two_routes` `lane-1 b2`,
   `lane+1 a1`, `close b1`) are v1's route-choice differences again.
4. **Levers only UNsim sees are outside the score**: 8 instant, 12 adapted.
   The score counts SUMO-significant levers only, as in v1. The largest:
   - `daganzo` `lane-1 a1` and `lane-1 out`: UNsim +3,967 and +3,965,
     SUMO about +7. UNsim's closure carries the field's 1,400 veh/h and
     binds; SUMO's carries 1,800 and does not.
   - `daganzo` `lane+1 b1`: UNsim −7,044, SUMO −12 (finding 2).
   - Braess lane closures and `close` levers: UNsim thousands of veh-h, SUMO
     within noise (seed SD 500-900).

   Because SUMO's closures lose no capacity, on closure levers SUMO is not
   the reference. There the field values side with UNsim.

### What this leaves for the project lead

The declared test is not met, and the rule is not changed after the run.
Options:

- **(a) Narrower claim, close Phase 1.** "The ripple map matches SUMO on
  levers it is confident about; flagged levers, and lane levers at a
  diverge or merge, need SUMO." The geometry and drop effects above go to
  the record.
- **(b) v1.2.** Widen the flag (for example, lane levers on links that
  touch a diverge or merge) and test on another fresh set. The widening
  would be designed after seeing this set.
- **(c) Make SUMO a valid closure reference.** Calibrate SUMO's lane
  changing at closures (`lcAssertive`, `lcPushy`) to field discharge, and
  pair SUMO with a drop (E2b's memory effect) for drop-dependent levers.
  This needs field data, so it belongs to the real-data track.

## Decision (2 Dec 2026)

The project lead chose option (a). The Phase 1 exit criterion "ripple map
matches SUMO perturbation on the test set" is closed with a narrower claim:

> The ripple map (UNsim, closure capacity from FHWA Table 28, capacity drop
> on) matches SUMO perturbation on the levers it is confident about: sign
> 0.85 / 0.84, rank correlation 0.88 / 0.89, footprint overlap 0.62 / 0.58
> (instant / adapted) on a fresh test set. Levers it flags "verify", and lane
> levers on links at a diverge or merge, need SUMO. On closure levers SUMO
> is not the reference: its closures lose no capacity, against field values
> of 1,400-1,450 veh/h per open lane.

The declared test itself is recorded as not met: the flag's recall was 0.57 /
0.67 against 0.8. Calibrating SUMO's lane changing at closures, and pairing
SUMO with a capacity drop for drop-dependent levers (option c), go to the
real-data track.
