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
