# Ripple map from the world model: gradient against perturbation

**Phase 2, layer L3.** Written 24 Dec 2026, 05:55, before any of its runs.
Delegated decision: [overnight log](overnight-2026-12-24.md).

## Question

The roadmap asks whether the world model's gradients can screen levers for
the ripple map. Two ways to compute the map from the world model, against
UNsim as the reference:

- **perturbation**: pull each lever and predict again, drivers re-route;
- **gradient**: the first-order effect. Reverse mode gives the change in cost
  for every link at once; forward mode gives each lever's footprint. Route
  choices are held at the unperturbed ones (a switch of route has no
  derivative), so this is a small-change, *instant* effect.

## Runs

The nine held-out districts of E3; the world model is frozen. One situation
each: every origin at demand level 1.1, no incident. Levers act from minute 15
to 60, one at a time, on links drawn at random (seed 90,000 + district) among
the inner links that carry at least 60 vehicles in that hour:

- **narrow**: 40 links lose 25% of their capacity;
- **close**: 20 links that leave every trip a way are shut (perturbation only:
  a closure is not a small change).

J is the time spent in minutes 15-60, waiting to enter included. Footprint as
in [v1.1](ripple-map-v1-1.md): links whose vehicle-hours change by more than
max(2, 5% of |dJ|), with their sign.

## Declared tests (the bars of v1.1)

| Measure | Pass |
|---|---|
| Sign of dJ, on levers whose true abs(dJ) exceeds max(2 veh-h, 2% of J) | at least 0.8 |
| Spearman correlation of dJ over a district's levers of one kind, median | at least 0.7 |
| Footprint overlap (Jaccard, by sign) on levers with a true footprint, mean | at least 0.5 |

For narrow by gradient, narrow by perturbation, close by perturbation.
Known answers first (tests/test_ripple_world.py): forward and reverse mode
agree; both agree with a small finite difference where no route changes.

**Expected:** perturbation passes. The gradient finds the binding links but
gives exactly zero where a link has spare capacity that 25% would use up, and
misses re-routing, so its rank and footprint may fail. If so, it is reported
as a screen for binding links only.

## Results (24 Dec 2026, held-out cities, run once)

[Results](../results/ripple_world/held-out.json).

| | Levers (clear effect) | Sign | Rank, median | Footprint overlap (levers) | |
|---|---|---|---|---|---|
| narrow, by gradient | 360 (27) | 41% | 0.55 | 0.22 (26) | **fails all three** |
| narrow, by perturbation | 360 (27) | 100% | 0.94 | 0.92 (26) | passes |
| close, by perturbation | 167 (73) | 96% | 0.97 | 0.87 (110) | passes |

As expected, the gradient is exactly zero for 330 of 360 levers: a link with
spare capacity has no first-order effect, and a 25% cut is not a small change.
For most of these the cut truly does nothing (perturbation gives exactly zero for
310), but the gradient also misses 20 that matter, and those decide its scores.
The sign scores of narrow levers rest on only 27 levers with a clear effect.

It is also no cheaper. In JAX, compile time included, 40 forward-mode gradients
take 28 s and perturbing all 60 levers takes the same. Compiled in C, the world
model perturbs **every** inner link in 0.02 s (median district); there is no C
version of the gradient to compare with. The ripple map is therefore computed by
perturbation; gradients are kept only as a tool for binding links.
