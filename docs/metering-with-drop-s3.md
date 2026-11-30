# S3: optimal metering with a capacity drop in the model

**Date:** 29 Nov 2026. **Question:** S2 found that gradient descent on a meter
plan cannot hold its best plans once the model has a capacity drop
([ltm-capacity-drop-s2.md](ltm-capacity-drop-s2.md), finding 4). Can a search
that sees breakdowns find, and hold, better plans? **Code:**
[`ripple_lab/engine_unsim.py`](../ripple_lab/engine_unsim.py) (`optimise_cma`,
`refine`, `optimise(x0=...)`),
[`experiments/s3_metering_with_drop.py`](../experiments/s3_metering_with_drop.py),
[tests](../tests/test_engine_unsim.py). **Output:**
[`results/s3/`](../results/s3/).

## Literature

- **Cao, Nilsson and Coogan (2021)** model the drop with a binary
  congested/free state per cell, with hysteresis, and solve the metering
  problem as a mixed-integer program. Their analysis gives the shape of the
  optimal plan: first clear the bottleneck (temporarily holding ramps hard),
  then keep it just below breakdown. Controllers that ignore the drop can be
  far from optimal. The exact problem is slow: 445 s on 3 cells and 6,190 s on
  8 cells, so it is out of reach for E1 (24 cells, 2,160 steps).
- **Han et al. (2017)** and **Roncoli et al.** frame bottleneck control the
  same way: prevent the bottleneck from activating, to avoid the drop.
- **Suh, Simchowitz, Zhang and Tedrake (2022)**: exact gradients from a
  differentiable simulator are biased where the objective is discontinuous;
  zeroth-order estimates of a smoothed objective see the discontinuities, but
  their variance grows with the number of decision variables. Onoda et al.
  (2026) revisit this and stress variance control.
- **Papamichail et al. (2010)**: optimal open-loop plans (AMOC) are
  implemented with local feedback (ALINEA) underneath, in a hierarchy.

## Diagnosis

Gradient descent's best plan in S2 (3,073 veh-h) and its plateau (about
4,060) differ by 0.02% on average in the plan. Both break down at the lane
drop at minute 50. Under the good plan, inflow dips just enough to clear that
queue by minute 57; the drop releases and the bottleneck carries about
3,815 veh/h without breaking down until minute 164. Under the other, the queue
almost clears, does not, and the bottleneck discharges at 3,600 veh/h for
3½ hours. That is the hysteresis Cao et al. describe. Clearing the queue is
worth about 1,000 veh-h, but the gradient sees only "slightly less queue".

## What we tried

| Method | Normal peak (delay, veh-h) | Note |
|---|---:|---|
| Gradient descent, 1-min plan (S2) | plateau ≈ 4,050; best seen 3,073 | cannot hold its best |
| Gradient + penalty on flow held at nodes, annealed to zero | plateau 4,030–4,065 | the penalty saturates inside a queue (demand is capped at capacity), so it carries no signal |
| Zeroth-order smoothing (Gaussian, 32 antithetic pairs), 1-min plan | 4,641 after 200 iterations | 1,080 dimensions: too noisy, 1.2 s per iteration |
| Gradient descent, 10-min plan | plateau 4,056 | coarseness alone does not help |
| **CMA-ES, 10-min plan** | **2,954** | sees the jumps; 108 dimensions is small enough |

CMA-ES (Hansen, 2016) is a zeroth-order, population-based search. Each
generation of 32 plans is simulated in one batched (`vmap`) JAX call.

## S3 method

For each peak: CMA-ES on 10-minute fraction plans (12,800 simulations, two
seeds), then the best plan refined to 1-minute periods and polished with
projected Adam (300 iterations, keeping the best plan). Each plan is then
scored under 32 random perturbations (Gaussian, sd 0.01 in meter fraction per
minute), to see whether it is robust or sits on a knife edge.

## Results

Delay in vehicle-hours, 10% drop in the model.

| | Normal | Incident |
|---|---:|---:|
| No control | 4,703.6 | 7,090.8 |
| ALINEA | 4,496.6 | 6,823.6 |
| Gradient descent (S2), best plan seen | 3,122.3 | 6,097.6 |
| CMA-ES, 10-min plan (seed 1 / seed 2) | 2,953.9 / 2,978.7 | 6,080.2 / 6,105.0 |
| **CMA-ES + gradient polish** | **2,925.7** | **6,068.9** |
| … versus ALINEA | −35% | −11% |
| … perturbed (median of 32) | 3,540 | 6,072 |
| Lower bound: no-drop optimum | 1,592.2 | 3,634.4 |

Time: about 3.5 minutes per CMA-ES run, 9 s per polish, on a laptop CPU.

![progress](../results/s3/fig_s3_progress.png)
![plans](../results/s3/fig_s3_plans.png)
![robustness](../results/s3/fig_s3_robustness.png)

## Findings

1. **A search that sees breakdowns finds much better plans.** On the normal
   peak, CMA-ES plus polish reaches 2,926 veh-h: 35% below ALINEA and below
   anything gradient descent found. Two seeds agree within 1%, so the result
   is not luck.
2. **The plan has the shape the literature predicts.** It holds the km-9 ramp
   low from minute 50 to 140, keeping the lane drop just below breakdown,
   and postpones the breakdown by about 75 minutes. It then releases the ramp
   queues at full rate late in the peak. It does not avoid breakdown
   altogether, so the gap to the 1,592 bound is partly real (the bound has no
   drop) and partly search that is not finished: CMA-ES was still improving
   when its budget ran out.
3. **Open-loop plans near breakdown are fragile.** Small perturbations
   (sd 0.01 per minute) move the normal plan's delay to a median of 3,540
   (range 2,933 to 3,876). That is still well below ALINEA and S2's plan
   (perturbed median 4,040), but a plan that lives just below breakdown needs
   feedback to stay there. This is why AMOC-style plans are run with ALINEA
   underneath (Papamichail et al., 2010), and it points to receding-horizon
   control.
4. **With the incident, there is little to gain over gradients.** The closure
   forces a breakdown that no meter plan can prevent, so there is no hidden
   "clear the queue" plan; CMA-ES and gradients land within 0.5% (6,069 vs
   6,098), and the plan is robust.
5. **Two things that did not work, and why.** A penalty on held flow carries
   no gradient inside a queue, because a link's demand is capped at its
   capacity. Zeroth-order smoothing on the full 1-minute plan has too many
   dimensions.

## Next

1. **Closed loop:** run the plan with feedback, either ALINEA tracking the
   optimised plan's density targets, or receding-horizon re-optimisation
   (MPC) with CMA-ES warm-started from the previous plan. Measure under
   demand noise, not just plan noise. *Done as S4
   ([write-up](closed-loop-metering-s4.md)): MPC is robust, but plan tracking
   is not. The optimisers still need ramp-storage limits.*
2. A longer CMA-ES budget, or a cheaper zeroth-order method that exploits the
   gradient where it is reliable (Suh et al.'s α-order estimator), to close
   the gap to the bound.
3. Then E2 on a network with route choice.

## Sources

- Cao, Y., Nilsson, G., Coogan, S. (2021). On the impact of the capacity drop
  phenomenon for freeway traffic flow control.
  [arXiv 2106.10347](https://arxiv.org/abs/2106.10347).
- Suh, H. J. T., Simchowitz, M., Zhang, K., Tedrake, R. (2022). Do
  differentiable simulators give better policy gradients? *ICML*.
  [arXiv 2202.00817](https://arxiv.org/abs/2202.00817).
- Onoda et al. (2026). Does "Do differentiable simulators give better policy
  gradients?" give better policy gradients? *ICLR*.
  [arXiv 2604.18161](https://arxiv.org/abs/2604.18161).
- Hansen, N. (2016). The CMA evolution strategy: a tutorial.
  [arXiv 1604.00772](https://arxiv.org/abs/1604.00772). Implementation: the
  `cma` package (pycma, BSD-3).
- Papamichail, I., Kotsialos, A., Margonis, I., Papageorgiou, M. (2010).
  Coordinated ramp metering for freeway networks: a model-predictive
  hierarchical control approach. *Transportation Research Part C* 18,
  311–331.
- Han, Y., Hegyi, A., Yuan, Y., Hoogendoorn, S., Papageorgiou, M., Roncoli, C.
  (2017). Resolving freeway jam waves by discrete first-order model-based
  predictive control of variable speed limits. *Transportation Research Part
  C* 77, 405–420.
