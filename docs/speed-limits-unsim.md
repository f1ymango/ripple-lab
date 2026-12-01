# Speed limits in the UNsim engine

Phase 1, layer L0; checklist row "Speed limits". Started 1 Dec 2026 while
the E2b screening ran (independent of its result).

**Goal.** The scenario format already has a `speed_limit` lever (an `area`
and a `measure` stretch), and the corridor (CTM) engine already models it
(`corridor.lane_capacity_at`, `control.MainstreamControl`, E1b). The UNsim
engine listed it as unsupported. This step makes the UNsim engine drive it,
in both its Python and JAX paths, so mainstream control can be searched on
the same engine as metering.

## Literature

- **An LTM has no speed state.** Hajiahmadi, Corthout, Tampère, De Schutter
  and Hellendoorn extended the link transmission model to variable speed
  limits by imitating their effect on flow, "since the LTM lacks explicit
  velocity equations"
  ([TU Delft report 13-020](https://www.dcsc.tudelft.nl/~bdeschutter/pub/rep/13_020.pdf)).
- **A lower limit lowers capacity.** In a triangular diagram whose free
  branch takes the limit's slope and whose congested branch is unchanged,
  capacity is c(v) = v w k_jam / (v + w). Frejo et al. (2018) find in data
  that a limit lowers capacity and raises critical density, that the
  limited diagram is not exactly triangular, and that compliance is low
  without enforcement
  ([TU Delft report 18-008](https://www.dcsc.tudelft.nl/~bdeschutter/pub/abs/18_008.html)).
- **Mainstream traffic flow control** (Carlson, Papamichail, Papageorgiou
  2010-2011): a limited zone upstream of a bottleneck, with an acceleration
  stretch between, holds the flow arriving at the bottleneck below its
  capacity, so it does not break down and drop; the queue waits upstream of
  the zone instead. Rule-based variants use a multi-section CTM
  ([Hadiuzzaman et al.](https://escholarship.org/content/qt1nm4m2kv/qt1nm4m2kv.pdf)).
- **SPECIALIST** (Hegyi and Hoogendoorn 2010, A12 field test) resolved about
  80% of the shock waves it activated for
  ([CORE](https://core.ac.uk/download/147965436.pdf)). A controller for the
  reference-controllers row, not this step.

## Model

A speed-limit lever's value is a limit in km/h (a controller returns it under
the lever's `lever_id`, as it returns meter rates). On every road piece in
the lever's `area` with limit v below the piece's free speed:

* capacity becomes lanes open × c(v), with c(v) from the piece's own
  triangular diagram (same w and jam density as UNsim builds), applied to
  the piece's sending (`capacity_out`) and receiving (`capacity_in`) sides,
  as for a lane closure;
* where two levers cover a piece, the lower limit holds.

**Not modelled: the slower free-flow travel time.** UNsim's LTM fixes each
link's free speed for the run, so below c(v) vehicles still cross the zone at
the free speed. A zone of length L carrying flow q under limit v therefore
undercounts time spent by q L (1/v − 1/v_free) per hour, which is reported by
the engine as `limit_delay_veh_h` (computed from the zone's flow, not
simulated). With the drop (`drop="ltm"`), a limited zone's own discharge
rules are unchanged: when c(v) per lane is below the dropped discharge
(1,800 on E1), the zone is a drop-free bottleneck, as Carlson et al. assume.

## Known answers (derived by hand before any run)

On E1's road (2,000 veh/h/lane, 100 km/h, 150 veh/km/lane):
w = 2000 / (150 − 20) = 15.385 km/h.

1. **Capacity under a limit.** c(60) = 60 × 15.385 × 150 / 75.385
   = **1,836.7 veh/h/lane**; c(20) = 20 × 15.385 × 150 / 35.385
   = **1,304.3**; c(100) = 2,000.
2. **No limit, no change.** A limit at or above the free speed gives the
   same counts as no lever, in both paths.
3. **Mainstream control prevents the drop.** Road: 4 km at 3 lanes, a 3→2
   lane drop, 2 km at 2 lanes; capacity drop 10%; demand 4,500 veh/h for
   90 minutes. Without control the lane drop breaks down and discharges
   0.9 × 4,000 = **3,600 veh/h**. With a 20 km/h limit on the 3-lane stretch
   from 2.5 to 3.5 km (0.5 km acceleration stretch before the drop), the
   zone passes at most 3 × 1,304.3 = **3,913 veh/h**, below the lane drop's
   4,000, so the lane drop never breaks down and flow past it is 3,913 while
   the queue waits upstream of the zone. Throughput gain: +313 veh/h.
4. **Delay not simulated** for answer 3: 1 km × 3,913 × (1/20 − 1/100)
   = **156.5 veh-h per hour** of control, reported, not simulated.

## Results (1 Dec 2026)

Tests: [`tests/test_speed_limits.py`](../tests/test_speed_limits.py) (8, all
pass); SUMO side in [`tests/test_engine_sumo.py`](../tests/test_engine_sumo.py).
Full lab suite: 153 passed, 3 declared expected failures.

| Answer | Declared | Result |
|---|---|---|
| 1. c(60), c(20) per lane | 1,836.7; 1,304.3 | same (the engine's formula) |
| 2. limit at free speed, both paths | identical counts | identical |
| 3. flow past the lane drop, minutes 40-80, no control, drop on | 3,600 | 3,600.0 |
| 3. same, 20 km/h zone, drop on | 3,913, lane drop never at its discharge rate | 3,913.0; never |
| 3. same, 20 km/h zone, drop off | 3,913 | 3,913.0 |
| 4. delay not simulated | zone vehicles × 1 km × (1/20 − 1/100) | matches |

On this road (90 minutes at 4,500 veh/h), total time spent:

| | No drop | Drop 10% |
|---|---|---|
| No limit | 1,037.1 veh-h | 1,668.5 |
| 20 km/h zone (simulated) | 1,165.1 | 1,165.1 |
| + crossing delay not simulated | +270.5 | +270.5 |
| Zone, total | 1,435.6 | 1,435.6 |

With the drop, the zone saves about 233 veh-h even after adding the
unsimulated delay; without a drop it only costs (+398.5). The same pattern as
metering in E1: the lever's value is preventing the breakdown. A fixed 20 km/h
limit is crude; a feedback controller (MTFC) belongs to the reference
controllers row.

**SUMO.** The adapter now sets a lever's limit on its area's edges through
TraCI (`speed_limits=` or a controller), so the lever can be compared across
engines. SUMO's capacity under a limit is emergent, not c(v); comparing the
two is E2-style work for later.

## Findings

1. A capacity-only speed limit in the LTM reproduces mainstream control's
   mechanism exactly (zone flow c(v), no breakdown downstream, queue upstream
   of the zone), in both the Python and the JAX path.
2. The missing free-flow delay is not small: on this road it is 270 veh-h,
   larger than the 128 veh-h the zone adds in simulated queueing without a
   drop. Any search over speed limits must add `limit_delay_veh_h` to the
   objective, or it will favour low limits unfairly.
3. Left as before: compliance, the measured non-triangular limited diagram
   (Frejo et al.), speed-limit controllers, and the limit in SUMO calibrated
   against c(v).
