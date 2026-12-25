# Overnight log, 24 Dec 2026

The project lead delegated the night's decisions (24 Dec 2026, about 03:05)
and asked for work to continue past Phase 2 where time allows. This page
records each delegated decision with its reason, in order. Rules that did not
change: nothing invented, targets declared before runs and never loosened
afterwards, held-out cities used once, no claim about real roads, no merge to
`main` and no release without the lead's review.

## Agreed beforehand with the project lead

- **Cities.** Training: Barcelona, Paris, Tokyo, Chicago, London, Berlin,
  Melbourne, Buenos Aires, Singapore. Validation: Toronto, Prague. Held out,
  used once: Hong Kong, Utrecht, Rome. Reserve, for one retry: Rotterdam,
  Lisbon, Taipei.
- **Demand level** 0.5-1.3: about 80% of runs at or below 1.0, 20% above.
  Gridlocked runs stay in and are also reported separately.
- **Timing** on this PC (Ryzen 7 9800X3D, 8 cores / 16 threads; RTX 5070),
  not the laptop named in the Phase 2 plan. Both sides on the same machine.
- CPU and GPU may both be used.
- If E3 is not met: per-network calibration, the roadmap's fallback.

## Delegated decisions

1. **Map source.** The Overpass servers answered 502, 504 or not at all, so
   districts come from BBBike city extracts (Hong Kong, Rome and Taipei:
   Geofabrik), the fallback agreed beforehand. The files' dates and SHA-256
   sums are recorded with the district list.
2. **Road classes.** Motorway to unclassified; residential and service
   streets are left out, because every trip crosses the district and these
   streets carry local access. This narrows plan G2 ("OSMnx's drive network").
3. **District size.** The largest radius in 1,100, 1,000, ... 600 m that
   gives at most 400 links, one rule for all cities.
4. **Levers.** Entry gates, speed limits, lane closures, link closures with
   diversion, and route advice (a cost added to a link in drivers' route
   choice, UNsim's toll input). Signals stay with the fixed-split grids: spec
   v0.2 does not combine them with route choice.
5. **World model form.** UXsim's compiled mode runs these districts in 40-90 ms
   per simulated hour, so the 100x speed exit leaves about a millisecond of
   one core per rollout. The model therefore keeps an aggregate link
   transmission core (exact conservation at the engine's step) and learns
   what an aggregate model lacks: how drivers split at junctions and how
   links discharge. This is the roadmap's rule that learning concentrates on
   the parts physics leaves open. Its value over the same core without
   learning is measured, not assumed.

6. **No learned correction in the world model.** After five repairs of its
   physics core, training a graph network on top gave nothing on the validation
   cities, so the frozen model has none ([E3, section 5](e3-world-model.md)).
   Learning moved to where physics gives no answer: how to control.
7. **Junction shares are refreshed 13 times per five minutes**, most often right
   after a route update, not once per minute. Following drivers first-in,
   first-out instead of as a mixed tank per link predicted slightly better
   (99.5% against 98.4% of runs within 15% on the hardest districts) at several
   times the cost, and was dropped.
8. **C instead of Numba** for the fast copy of the world model, compiled on
   first use by the Zig toolchain from PyPI, because no C compiler can be
   assumed on Windows.
9. **Work beyond Phase 2.** The supervisor, E4 and E6 are Phase 3 items on the
   roadmap; the project lead asked for work not to stop at Phase 2.
10. **UXsim as a second city** in E4. The supervisor's world model shares
    UNsim's physics, so gains on UNsim alone would say little about a city that
    behaves differently.

## Findings

1. **UNsim's route search stops early on irregular networks.** It relaxes
   sqrt(nodes) + 10 times, so a fastest way with more links than that is not
   found. Found when the world model, which searches to the end, disagreed
   with UNsim on two districts even at light demand (Toa Payoh: 2 of 24 runs
   within 15%; City of London: 15 of 24). The adapter now searches to the
   end in the JAX step, and the Python mode refuses networks where even a
   free-flow trip is longer than UNsim's limit (tests/test_route_search.py).
   All truth runs were made after this fix.
2. **UNsim's merges are not even-handed with three or more feeders.** Where
   one road leaves a junction, each feeder gets an equal share, but capacity
   some feeders leave unused goes to the others in link order. The world
   model copies this, since UNsim is its truth.
3. **The truth is predictable, so errors are mistakes.** With each origin's
   demand changed by about 0.1%, UNsim's own link counts move by 0.6% and
   total time by 0.02% (median) on the eight hardest development districts
   (`experiments/predictability.py`). The first world model was 18% off on
   counts there. Following the first wrong link of each bad run to its cause
   led to five repairs of the physics core, none of them learned: the
   moving-jam queue states, the drop setting in within the step and lasting
   until the queue is gone, finding 2, the moment within a step at which a
   queue's tail arrives, and refreshing junction splits more often right
   after a route update.
4. **Learning did not help before the physics was right.** A pilot network
   trained on the first core lowered its training loss but was worse than no
   learning on the validation cities (94.9% of runs within 15%, against
   96.5%). After the repairs the unlearned model is at 99.7%.
5. **District checks** ([results](../results/scenario_generators/districts.json),
   33 training and validation districts). S2, S4, S6, S7 and S8 pass. S5
   (conservation to 1e-9 of the largest count) fails on five districts: the
   largest gap at any junction and step is 1.3e-6 vehicles, and it closes by
   the end of the run.
6. **Demand near capacity is a cliff.** On a 4x4 grid at demand level 1, UNsim's
   own total time over 90 minutes is 575, 614, 1,752, 2,619 or 5,372 veh-h for
   demand within 5% of the same day. No model can foresee one such day; below
   the cliff the world model agrees to the vehicle-hour. This is why the
   supervisor plans on many guesses and why results are given over many days.
7. **Marginal-cost guidance backfires.** Advice equal to the present delay on
   each link made total time 3% to 33% worse on the validation districts inside
   the world model at almost every gain, because everyone is sent to the same
   detour until the next update.
8. **A loophole closed before the held-out run.** UNsim turns a speed limit into
   a lower capacity but does not simulate the slower drive
   ([finding 2 there](speed-limits-unsim.md#findings)). The first supervisor
   did not charge for it. The first held-out run of E4 was stopped a few minutes
   after its start, before any of its numbers were read, the charge was added to
   the world model, the outcomes and the baselines, and the baselines were
   tuned again.

9. **An independent review before the held-out run** (a second agent, told to
   refute the claims) found no leak of the future and no lost vehicles, and these
   faults, all fixed before any held-out day: the "no sensors" variants of E6
   still fed exact occupancy to the local rule; feedback controllers read
   noise-free measurements; the guidance baseline's best gain lay at the edge of
   its grid; baselines were tuned on UNsim only; entry queues were compared by
   the largest in the network, not entry by entry; results of the chosen
   configuration were not recorded. It also asked for plainer words on E3 and the
   ripple map, now in those pages. Not changed: "realistic" knowledge still
   assumes the size of the noise and the range of incident lengths are known, and
   the nine held-out districts serve E3, the ripple map and E4, once each.

10. **Building a district twice could give slightly different streets.** Found
   after the results, by repeating E4 from a clean copy. OSMnx passes the tags
   of a merged street through a Python set, whose order changes from run to run,
   and the converter took the first street class it was given. All recorded runs
   used one cached build, so they agree with each other
   ([checksums](../scenarios/osm_districts.sha256)). The converter now takes the
   smallest class whatever the order. Against the cached networks this changes
   the class of 13 streets in 10 of 48 districts and no layout. The results were
   not rerun on the new networks.

11. **A second independent review, after the results**, recomputed every number of
   E4's section 5 from the stored rows and confirmed them, and found no leak of
   the future. It corrected the text: the smaller gain under other junction
   priorities had been blamed on the planner's wrong belief, which the rows
   contradict; one validation table was run after the held-out runs, not before;
   the supervisor's 20 harmed days on UXsim against 10 for its own rule had not
   been said in words; tuned gains still lie at the edge of the grid, which
   finding 9 had called fixed.

12. **E4 repeats.** Both main held-out runs were repeated from a clean copy of the
   frozen commit, with the nine districts rebuilt from the map extracts
   ([comparison](../results/e4/repeat.json)). In the six districts whose streets
   came out the same, all 768 runs per city give the recorded total time to the
   last digit. In the other three (Mong Kok, Termini, Aberdeen: one or two
   streets of another class, finding 10) single days change by up to 29% on
   UNsim and 43% on UXsim, and the supervisor's total hardly: -28.5% instead of
   -28.4%, and -6.4% instead of -6.1%. The recorded runs stay the result. The clean copy
   also showed that several processes compiling the world model at once stopped
   a first run on Windows; fixed, with a test.

## Literature read or consulted that night

Read in full or in large part:

- Seo (2026), *End-to-end differentiable network traffic simulation with
  dynamic route choice*, [arXiv 2604.11380](https://arxiv.org/abs/2604.11380):
  UNsim's own paper; gradients of route shares, tolls on 2,500 links.
- Nguyen, Lima Azevedo, Toledo and Rodrigues (2026), *Learned network dynamics
  for model predictive traffic signal control under incidents*,
  [arXiv 2611.27435](https://arxiv.org/abs/2611.27435): the nearest neighbour.
  A graph network predicts queues for a planner with an acceptance test; one
  network at a time, signals only. The acceptance idea is used here.
- Saroj, Myers and Niu (2026), *A graph neural network surrogate model for
  incident-based travel time prediction under limited sensor data*,
  [arXiv 2609.14678](https://arxiv.org/abs/2609.14678).
- Horie and Mitsume (2024), *Graph neural PDE solvers with conservation and
  similarity-equivariance*, [arXiv 2405.16183](https://arxiv.org/abs/2405.16183):
  building conservation in is what carries over to unseen shapes. Our result
  agrees, more bluntly: with the physics right, nothing was left to learn.

Consulted through abstracts and search results only: message-passing PDE
solvers and the pushforward trick ([2202.03376](https://arxiv.org/abs/2202.03376));
graph metamodels of assignment ([2505.11230](https://arxiv.org/abs/2505.11230),
[2603.06763](https://arxiv.org/abs/2603.06763),
[2501.11057](https://arxiv.org/abs/2501.11057)); two-layer perimeter and
max-pressure control ([2210.10453](https://arxiv.org/abs/2210.10453)); perimeter
gating (Keyvan-Ekbatani et al., 2012; Geroliminis et al., 2013); overreaction to
route guidance (Ben-Akiva, de Palma and Kaysi, 1991); scenario-based and min-max
model predictive control of traffic (TU Delft,
[report 14-035](https://www.dcsc.tudelft.nl/~bdeschutter/pub/rep/14_035.pdf)),
the family the supervisor's guesses belong to. No paper was found that combines
a conserving fast model, whole-network lever screening and tests on unseen
cities; the search was one night's.

## What the night leaves open

- **For the project lead:** which span closes the speed exit of Phase 2
  ([E3, section 6](e3-world-model.md#6-results-24-dec-2026-held-out-cities-run-once));
  the review of this branch; whether to open Phase 3; whether to post the two
  upstream notes on UNsim (route search depth, merge leftovers).
- **Also for the project lead: publish the converted districts?** Only this
  machine holds the exact map extracts, and their providers replace them, so
  nobody else can repeat E3 or E4 to the digit (and see finding 10). Committing the converted
  networks (under 5 MB) would fix that, but it publishes a derived database
  under ODbL, which the generators plan reserves for the lead. Until then, keep
  a copy of `data/osm/raw`. The two playback pages already show the streets of
  two districts, with the credit.
- **Held-out cities are spent** for E3, the ripple map and E4. A next model or
  controller needs the reserve (Rotterdam, Lisbon, Taipei), which was never run,
  or new cities.
- **Not done:** signals on city districts, SUMO as a third city, tuned
  max-pressure, supervisor versions trained on several simulators.
