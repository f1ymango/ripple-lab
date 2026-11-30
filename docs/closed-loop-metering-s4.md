# S4: closed-loop metering with a capacity drop, under demand noise

**Date:** 29 Nov 2026. **Question:** S3's optimised meter plans sit just below
breakdown and are fragile when run open loop
([metering-with-drop-s3.md](metering-with-drop-s3.md), finding 3). Does
closing the loop keep their gains when the demand differs from the forecast?
**Code:** [`ripple_lab/closed_loop.py`](../ripple_lab/closed_loop.py),
[`ripple_lab/engine_unsim.py`](../ripple_lab/engine_unsim.py)
(`Engine.with_demand`, `Observation.state`, `JaxModel.horizon`),
[`experiments/s4_closed_loop_metering.py`](../experiments/s4_closed_loop_metering.py),
[tests](../tests/test_closed_loop.py). **Output:** [`results/s4/`](../results/s4/).

## Literature

- **Papamichail, Kotsialos, Margonis and Papageorgiou (2010):** a hierarchy.
  An optimiser (AMOC) computes the plan, and local ALINEA regulators track
  its densities underneath, because an open-loop optimum does not match real
  traffic. On the Amsterdam ring road this approaches the optimal open-loop
  result and beats uncoordinated local metering.
- **Model-predictive control:** Bellemans, De Schutter and De Moor (2002);
  Hegyi, De Schutter and Hellendoorn (2005). Re-optimise over a finite horizon
  from the current state and apply only the first part. Cao, Nilsson and
  Coogan (2021) show that MPC which models the drop is optimal for a long
  enough horizon, and that controllers which ignore the drop can be far from
  optimal.
- **Robustness:** demand forecasts are the main weakness of model-based
  control. Scenario-based (min-max) MPC is the usual remedy (Liu et al., Delft
  group).
- **Frejo and De Schutter (2019), FF-ALINEA:** feed-forward on predicted
  bottleneck density, for bottlenecks far from the ramp. In METANET it comes
  close to optimal and beats ALINEA and PI-ALINEA. Only the abstract was
  available, so it is not implemented here.

## Method

E1 (normal and incident peaks), with the 10% drop of S2 in the plant. Every
controller is planned or tuned on the **nominal** demand. The plant runs
either the nominal demand or one of 10 random realisations of it.

**Demand noise.** Each origin's demand is multiplied by exp(a + b(t)):

- a ~ N(0, 0.05²) is a level error for the whole peak;
- b is an AR(1) process on 10-minute blocks (coefficient 0.8, stationary
  sd 0.05), interpolated between blocks.

All origins are drawn independently (numpy seed 2026).

**Controllers.**

| Name | What it does |
|---|---|
| ALINEA | E1's tuning: queue override at 120 vehicles of ramp storage, breakdown guard, last ramp measured at the lane drop |
| Plan, open loop | S3's polished plan, replayed as per-minute meter rates. Rates rather than fractions, because real meters set rates: 2,944 veh-h on nominal demand, against 2,926 in the fraction model |
| Plan + feedback | The plan's rate plus an integral correction, gain 40 veh/h per veh/km/lane (ALINEA's), on the gap between the density the plan predicts and the measured one. Density is the larger of the cell before the merge and the cell after it (the lane drop for the last ramp) |
| MPC | Every 10 minutes: CMA-ES (640 simulations, population 16) on a 10-minute fraction plan over a 2-hour horizon. It starts from the plant's true state and forecasts the nominal demand, warm-started from the shifted previous plan. The predicted meter flows are released minute by minute until the next re-optimisation. About 80–110 s per 6-hour run |

The horizon prediction (`JaxModel.horizon`) reproduces the full model's total
time spent to 10⁻⁹ when started at step 0.

## Results

Delay in vehicle-hours, against each realisation's own free-flow time.

| | Normal, nominal | Normal, median of 10 (range) | Incident, nominal | Incident, median of 10 (range) |
|---|---:|---:|---:|---:|
| No control | 4,704 | 4,167 (2,595–5,933) | 7,091 | 6,381 (4,877–7,999) |
| ALINEA | 4,497 | 4,001 (2,511–5,687) | 6,824 | 6,130 (4,678–7,721) |
| Plan, open loop | 2,944 | 3,665 (2,167–6,024) | 6,096 | 6,389 (4,729–7,833) |
| Plan + feedback | 2,992 | 3,855 (1,907–6,628) | 6,095 | 5,902 (4,344–8,414) |
| **MPC** | **2,452** | **2,727** (1,748–5,309) | **6,090** | **5,543** (4,320–6,874) |

Largest ramp queue seen (vehicles, summed over the three ramps), worst over
the realisations: ALINEA 120 (normal) and 198 (incident). Plan 1,062 and
1,426. Plan + feedback 1,263 and 1,423. MPC 1,525 and 1,340.

![noise](../results/s4/fig_s4_noise.png)
![nominal](../results/s4/fig_s4_nominal.png)

Playback (nominal demand): [`results/s4/s4_playback.html`](../results/s4/s4_playback.html).

## Findings

1. **MPC keeps the gains under noise, and is the most robust.** It beats
   ALINEA in all 10 realisations on both peaks. Its median is 32% below
   ALINEA's on the normal peak and 10% below on the incident peak, and its
   worst case is also the lowest (5,309 and 6,874). It does best of the five
   in 8 of 10 normal and 7 of 10 incident realisations; plan + feedback wins
   most of the rest, by small margins.
2. **On nominal demand MPC also beats S3's plan (2,452 against 2,944).** So
   S3's single CMA-ES search over the whole peak had not converged. Many
   short searches from the true state find a better policy than one long
   search, which matches S3's note that CMA-ES was still improving.
3. **The open-loop plan is unreliable once demand moves.** On the normal peak
   it is worse than ALINEA in 4 of 10 realisations (worst 6,024 against
   5,687). Its median gain over ALINEA shrinks from 35% to 8%.
4. **Tracking the plan's densities does not fix that.** Plan + feedback beats
   the open-loop plan in only 4 of 10 normal realisations (7 of 10 with the
   incident), and its worst case is the worst of all (6,628 and 8,414). When
   demand differs, the plan's densities are the wrong setpoints: an integral
   loop that holds the bottleneck at a density chosen for other demand can
   push it into breakdown, or hold ramps for nothing. Papamichail et al. also
   re-optimise the plan periodically (their estimation and optimisation
   layers), and that part is what matters here.
5. **Caveat: much of the gain over ALINEA comes from ramp storage that ALINEA
   is not allowed.** The plans and MPC have no ramp-queue limit. They hold
   the km-9 ramp almost shut for about two hours (figure 2), storing up to
   about 1,100 vehicles on the nominal normal peak and 1,525 at worst.
   ALINEA's queue override caps storage at 120 per ramp. A real ramp holds
   perhaps 50–150 vehicles before queues spill onto local streets. So **the
   comparison between ALINEA and the optimisers is not like for like yet.**
   The comparisons among the plan, plan + feedback and MPC, which share the
   same freedom, stand. This is the same kind of freedom as the 1,592
   lower bound (S1).
6. **Other optimistic assumptions in MPC:** it reads the true traffic state
   (no estimation error), and it knows the incident's closure in advance
   (start, end and lanes), as S3's plan does.

## Next

1. **Ramp-queue limits in the optimisers:** a hard limit through the meter
   (release at least what keeps the queue within storage, as ALINEA's
   override does) inside `JaxModel.step`, so plans, MPC and ALINEA are
   compared on equal terms. Then rerun S3 and S4. This is the result that
   matters for Ripple.
   *Done as S5 ([write-up](metering-with-storage-s5.md)): MPC's gain shrinks
   to −10% (normal) and none (incident).*
2. MPC robustness: forecast correction from measured demand, a state
   estimator instead of the true state, an incident that becomes known only
   when it happens, and scenario-based MPC (several demand samples per
   re-optimisation).
3. Then E2 on a network with route choice.

## Sources

- Papamichail, I., Kotsialos, A., Margonis, I., Papageorgiou, M. (2010).
  Coordinated ramp metering for freeway networks: a model-predictive
  hierarchical control approach. *Transportation Research Part C* 18, 311–331.
- Bellemans, T., De Schutter, B., De Moor, B. (2002). Model predictive control
  with repeated model fitting for ramp metering. *IEEE ITSC*.
  [Report](https://www.dcsc.tudelft.nl/~bdeschutter/pub/rep/02_010.pdf).
- Hegyi, A., De Schutter, B., Hellendoorn, J. (2005). Model predictive
  control for optimal coordination of ramp metering and variable speed
  limits. *Transportation Research Part C* 13, 185–209.
- Cao, Y., Nilsson, G., Coogan, S. (2021). On the impact of the capacity drop
  phenomenon for freeway traffic flow control.
  [arXiv 2106.10347](https://arxiv.org/abs/2106.10347).
- Frejo, J. R. D., De Schutter, B. (2019). Feed-forward ALINEA: a ramp
  metering control algorithm for nearby and distant bottlenecks. *IEEE T-ITS*
  20(7), 2448–2458. [Repository record](https://repository.tudelft.nl/record/uuid:e18a8fb2-981e-4ec8-a3f2-7de9ee20fd3a)
  (abstract only read).
- Han, Y., Ramezani, M., Hegyi, A., Yuan, Y., Hoogendoorn, S. (2020).
  Hierarchical ramp metering in freeways: an aggregated modeling and control
  approach. *Transportation Research Part C* 110, 1–19.
- Hansen, N. (2016). The CMA evolution strategy: a tutorial.
  [arXiv 1604.00772](https://arxiv.org/abs/1604.00772).
