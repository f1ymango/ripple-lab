# S5: metering with ramp queues kept within storage

**Date:** 30 Nov 2026. **Where this sits:** Phase 1, L0 (the engine's
storage guardrail), plus a closing check on the Phase 3 metering thread
(S3–S4), done early. See [COMPASS.md](../COMPASS.md).
**Question:** S4's optimisers stored up to about 1,500 vehicles on ramps
that hold 120 each, while ALINEA kept to that limit
([closed-loop-metering-s4.md](closed-loop-metering-s4.md), finding 5). With
the same limit for everyone, what is left of their gain over ALINEA?
**Code:** [`ripple_lab/engine_unsim.py`](../ripple_lab/engine_unsim.py)
(`storage=True`, `JaxModel.step`),
[`experiments/s5_metering_with_storage.py`](../experiments/s5_metering_with_storage.py),
[tests](../tests/test_closed_loop.py). **Output:** [`results/s5/`](../results/s5/).

## Method

**The guardrail.** E1 already declares 120 vehicles of storage per ramp
(`rpl_storage`) and a `ramp_storage` guardrail; S1–S4 did not enforce it.
With `storage=True`, each 10-second step, every meter releases at least
enough to keep the vehicles at its ramp (origin queue plus the ramp stub)
within storage. That count changes only by arrivals and the release, so the
limit holds exactly (a first version that counted only the reported queue
overshot by up to 4 vehicles). This is ALINEA's queue override (Smaragdis
and Papageorgiou, 2003) applied every step, and the hard queue limit of
optimal-control metering (Kotsialos and Papageorgiou's AMOC). Controllers
optimise on top of it. It applies to plain rate control and to fraction
plans, and keeps gradients finite.

**The experiment.** Every model and every simulated run has the guardrail,
otherwise S3 and S4 are unchanged:

1. The no-drop optimum with storage (gradient descent), a lower bound.
2. S3's plan search (CMA-ES on 10-minute plans, two seeds, gradient polish).
3. S4's closed-loop comparison: no control, ALINEA, the plan open loop, the
   plan with density-tracking feedback, and MPC, on nominal demand and the
   same 10 demand realisations.

## Results

Delay in vehicle-hours, 10% capacity drop, 120 vehicles per ramp.

**Best plans (nominal demand):**

| | Normal | Incident |
|---|---:|---:|
| No control | 4,703.6 | 7,090.8 |
| ALINEA | 4,498.7 | 6,826.8 |
| CMA-ES + polish, storage kept | **4,113.8** (−9%) | **6,818.4** (−0.1%) |
| *same, unlimited storage (S3)* | *2,925.7* | *6,068.9* |
| Lower bound, no drop, storage kept | 1,675.2 | 3,937.7 |
| *Lower bound, no drop, unlimited storage* | *1,592.2* | *3,634.4* |

**Closed loop, median of 10 demand realisations (S4 with unlimited storage
in brackets):**

| | Normal | Incident |
|---|---:|---:|
| No control | 4,167 | 6,381 |
| ALINEA | 4,003 (4,001) | 6,133 (6,130) |
| Plan, open loop | 4,110 (3,665) | 6,552 (6,389) |
| Plan + feedback | 3,780 (3,855) | 6,277 (5,902) |
| **MPC** | **3,590** (2,727) | **6,170** (5,543) |

Largest total ramp queue now 119–121 vehicles on the normal peak for every
controller, and about 200–220 with the incident (summed over three ramps;
each stays within 120).

![storage effect](../results/s5/fig_s5_storage_effect.png)
![noise](../results/s5/fig_s5_noise.png)
![nominal](../results/s5/fig_s5_nominal.png)

Playback (nominal demand): [`results/s5/s5_playback.html`](../results/s5/s5_playback.html).

## Findings

1. **Most of the optimisers' gain came from storage a real ramp does not
   have.** On the normal peak the best plan goes from −35% against ALINEA
   (S3) to −9%. With the incident it goes from −11% to nothing: ALINEA is
   already as good as the best plan.
2. **MPC keeps a real but modest gain on the normal peak:** median −10%
   against ALINEA, better in 9 of 10 realisations (worse by 284 veh-h in one).
   With the incident it matches ALINEA within 1% in every realisation and is
   slightly worse in most.
3. **The open-loop plan and density tracking are worse than ALINEA once
   demand moves:** open loop is worse in 8 of 10 normal realisations and all
   10 with the incident; plan + feedback beats ALINEA in only 2 of 10 normal
   ones. S4's finding 4 stands.
4. **Ramp metering alone cannot reach most of the headroom.** The lower bound
   barely moves with storage (1,592 → 1,675), so the headroom is still there,
   but keeping the lane drop out of breakdown needs more vehicles held back
   than three ramps can store. Holding them elsewhere needs other levers:
   mainstream control by speed limits (E1b reached −19% in practice), or
   diverting traffic onto other routes. That is Ripple's multi-lever,
   network-wide case, measured on one corridor.
5. **The engine now enforces a guardrail the benchmark needs.** The Phase 3
   exit test is "without guardrail violations"; storage is the first such
   guardrail in the engine, and every result from S5 on respects it.

## What this does not cover

Same as S4: MPC reads the true state and knows the incident in advance; one
corridor; ramp storage is a single number per ramp (no spillback onto local
streets is modelled, because the limit prevents it). The result files carry
a "dirty" provenance stamp: the run started before this code was committed.

## Next

This closes the metering thread for Phase 1 (see COMPASS.md). Back to the
Phase 1 core: dynamic route choice in the engine, then E2 (UNsim against
SUMO). Multi-lever coordination (metering with speed limits, routing) is
Phase 3 work and returns there.

## Sources

- Smaragdis, E., Papageorgiou, M. (2003). Series of new local ramp metering
  strategies. *Transportation Research Record* 1856, 74–86.
- Kotsialos, A., Papageorgiou, M. (2004). Efficiency and equity properties of
  freeway network-wide ramp metering with AMOC. *Transportation Research
  Part C* 12, 401–420.
- S3 and S4 sources: [metering-with-drop-s3.md](metering-with-drop-s3.md),
  [closed-loop-metering-s4.md](closed-loop-metering-s4.md).
