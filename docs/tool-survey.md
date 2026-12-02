# Phase 0 tool and literature survey

**Date:** 28 Nov 2026. **Purpose:** before Phase 1, check what open tools and
standards already exist, so Ripple Lab builds on them instead of rebuilding
them, and confirm the gap the proposal claims. Sources were found by web
search. Most were read as abstracts, package pages or project sites; anything
we adopt is checked against its repository first.

## Findings

| Tool or standard | What it is | Relevance to Ripple | Source |
|---|---|---|---|
| **UNsim** (Toru Seo) | End-to-end **differentiable** network simulator in JAX: link transmission model, general node models, dynamic user-optimum route choice. Gradients with respect to fundamental-diagram parameters, OD demand, merge priorities and (with fixed turning rates) diverge ratios. One run plus gradient took about 0.8 s; the authors optimised about 15,000 time-dependent tolls on Chicago-Sketch. Apache 2.0, on PyPI as `unsim`. | **Closest existing match to our planned Phase 1 engine** (network, route choice, gradients). Signal control and capacity drop were not confirmed; those may be what we add. | [arXiv 2604.11380](https://arxiv.org/abs/2604.11380), [wiki](https://github.com/toruseo/UNsim/wiki), [PyPI](https://pypi.org/project/unsim/) |
| **UXsim** (Toru Seo) | Pure-Python macroscopic and mesoscopic simulator (kinematic-wave model with triangular diagram), dynamic user-optimum-like route choice, signals, inflow control, route guidance, pricing. MIT. | Fast cross-check engine with route choice; already in our tool table. | [GitHub](https://github.com/toruseo/UXsim), [arXiv 2309.17114](https://arxiv.org/pdf/2309.17114), [JOSS](https://www.theoj.org/joss-papers/joss.07617/10.21105.joss.07617.pdf) |
| **GMNS** (Zephyr Foundation) | Open **standard** for routable road networks: node and link tables with lanes, free speed and capacity (veh/h/lane); `link_tod` for time-of-day changes; `segment` for changes along part of a link. | **Basis for our scenario specification.** Time-of-day and segment overrides map directly to incidents, lane control and speed limits. | [link spec](https://zephyr-data-specs.github.io/GMNS/spec/link), [link_tod](https://zephyr-data-specs.github.io/GMNS/spec/link_tod), [segment](https://zephyr-data-specs.github.io/GMNS/spec/segment), [GitHub](https://www.github.com/zephyr-data-specs/GMNS) |
| **sumoITScontrol** | Python package of classical controllers for SUMO via TraCI, including ALINEA, HERO and METALINE ramp metering and variable speed limits, aimed at reproducible baselines. | Ready-made reference controllers for our SUMO verification tier. (2026 preprint.) | [SUMO preprint](https://sumo.dlr.de/preprints/pre-print-3284.pdf) |
| **LightSim** (Su and Deng, 2026; added 2 Dec 2026) | Pure-Python (NumPy) cell transmission model simulator for signal-control research, MIT, `pip install lightsim`. Gymnasium and PettingZoo interfaces; seven built-in signal controllers (fixed-time, Webster, SOTL, max-pressure and variants, green wave); reports controller rankings that match SUMO's. Signals only, fixed turn ratios, no capacity drop, not differentiable (from the paper; repository not read). | The closest neighbour to Ripple Lab's benchmark for signals. Ripple Lab differs in its other levers (metering, closures, speed limits), route choice, the capacity drop and gradients. | [arXiv 2602.21852](https://arxiv.org/abs/2602.21852) |
| **I-24 VSL offline RL** (Lab-Work) | Offline reinforcement-learning code with a dataset from a field-deployed variable speed limit system. | A possible **real-data source for problem A** alongside NDW. | [GitHub](https://github.com/Lab-Work/i24-vsl-orl) |
| **Flow** (UC Berkeley) | Benchmarking framework for traffic control with deep RL on SUMO and Aimsun; benchmarks centre on mixed-autonomy (automated vehicles). | Benchmark design reference; different focus (vehicle control, not authority levers). | [project](https://flow-project.github.io), [arXiv 1710.05465](https://arxiv.org/abs/1710.05465v1) |
| **LibSignal**, **RESCO** | Open RL benchmarks for traffic signal control (LibSignal: SUMO and CityFlow, PyTorch; RESCO: SUMO, realistic scenarios). | Baselines and benchmark conventions for signal control; signals only. | [LibSignal](https://arxiv.org/abs/2211.10649v2), [NeurIPS](https://neurips.cc/virtual/2022/58372) |
| **XMob** (Google Research) | Differentiable mesoscopic simulation in JAX. | Related work; licence and availability not confirmed. | [Google Research](https://research.google/pubs/xmob-accelerated-differentiable-mesoscopic-traffic-simulation-in-jax/) |

## The gap, re-checked

No surveyed tool combines **network-wide, multi-lever control** (signals,
metering, speed limits, lanes, closures) **with route-choice response**,
**a ripple (sensitivity) view of each lever**, and an **open benchmark** with
physical validity checks. The pieces exist separately: differentiable network
engines (UNsim), standard network data (GMNS), classical controllers
(sumoITScontrol), signal benchmarks (LibSignal, RESCO). Ripple Lab's
contribution is the combination and the ripple map, not a new simulator.

## Consequences for the plan

1. **Scenario specification (Phase 0):** adopt GMNS naming and units for
   nodes and links, and express incidents and lane or speed changes as
   time-of-day or segment overrides. See
   [`scenario-spec.md`](scenario-spec.md).
2. **Phase 1 engine — decision needed:** start with a short spike that
   evaluates UNsim against our corridor results (E1) before writing our own
   network engine. If it fits, Ripple Lab moves from PyTorch to JAX and
   contributes what is missing (capacity drop, signals, levers) upstream or as
   an extension. If not, we keep our own engine and use UNsim for comparison.
   *Spike done (S1, 29 Nov 2026): it fits; see
   [`engine-spike-s1.md`](engine-spike-s1.md).*
3. **Verification tier:** use sumoITScontrol's classical controllers on SUMO
   rather than reimplementing them there.
4. **Real data for problem A:** add the I-24 VSL dataset to the data survey
   as a candidate beside NDW.
