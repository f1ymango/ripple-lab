# Benchmark environments, metrics and leaderboard format

Phase 1, benchmark layer; checklist row "Gymnasium/PettingZoo environment
API, metrics, leaderboard format" (roadmap section 9: "Gymnasium/PettingZoo-
compatible environment API; published metrics and a leaderboard format").
Built 1 Dec 2026 while the E2b rerun ran.

## Literature

- **Gymnasium** is the maintained single-agent interface. Since v0.26 `step`
  returns `terminated` (the task ended) apart from `truncated` (a time limit
  cut it), because learners must bootstrap after truncation but not after
  termination ([Farama](https://farama.org/Gymnasium-Terminated-Truncated-Step-API),
  [time limits](https://gymnasium.farama.org/main/tutorials/handling_time_limits/)).
- **PettingZoo**'s parallel API is the multi-agent counterpart, one agent per
  controllable element; its `parallel_api_test` checks conformance.
- **RESCO** (Ault and Sharon, NeurIPS Datasets and Benchmarks 2021) is the
  closest traffic benchmark: SUMO behind a Gym interface, fixed scenarios,
  and published baselines (fixed time, greedy, max pressure) next to
  learners ([paper](https://datasets-benchmarks-proceedings.neurips.cc/paper/2021/hash/f0935e4cd5920aa6c7c996a5ee53a70f-Abstract-round1.html),
  [repository](https://github.com/UnivOfAlabama-BittleResearchGroup/RESCO)).
  We copy that shape: baselines are leaderboard rows run through the same
  interface as any submission.
- **Freeway control has no standard environment**; studies use their own
  SUMO wrappers or research code (e.g. MPC-based RL for ramp metering,
  [arXiv 2311.08820](https://arxiv.org/abs/2311.08820); SUMO studies of
  combined metering and speed limits). HighwayEnv models merging vehicles,
  not metering.

## Environments (`ripple_lab/env.py`, `pip install gymnasium pettingzoo`)

**`RippleEnv(scenario)`**, Gymnasium. One agent sets every lever once per
control period (default 60 s). The engine is UNsim's JAX step with the LTM
capacity drop, exactly as `Engine.run(drop="ltm")`.

| | |
|---|---|
| Action | `Box(0, 1, (levers,))`, levers in order meters, speed limits, signals. A meter releases that share of its ramp's capacity; a speed limit is 20 + a (free speed − 20) km/h, so 1 means no control. A signal is asked for stage `floor(a x stages)` and obeys through its own minimum green and intergreen. `act_to_levers` / `levers_to_act` convert. |
| Observation | lane density (veh/km/lane) of every road piece; per meter, vehicles waiting and arriving demand (veh/h); per signal, the green stage (0 in the intergreen), seconds of green and vehicles queued on each approach; elapsed share of the horizon. `env.observation` keeps the full `Observation` that the lab's controllers use. |
| Reward | minus (vehicle-hours in the period + speed-limit crossing delay the LTM does not simulate). |
| End | `terminated` at the scenario's horizon (the task's end, not a time limit); `info["episode"]` then holds the totals and the guardrail. |
| Noise | `reset(seed=s, options={"noise": {...}})` draws S4's multiplicative demand noise for that episode; without it the episode is deterministic. |

**`RippleParallelEnv(scenario)`**, PettingZoo parallel. One agent per lever
with a one-element action, sharing the reward. Local observation: lane
density of the lever's `measure` pieces (a meter without one: the first road
piece after its merge); a meter adds its waiting vehicles and demand, a
speed limit the densities of its area; then the elapsed share.

## Metrics and scoring

- **Score** (lower is better): total time spent + `limit_delay_veh_h`
  (veh-h), the negative of the episode return.
- **Ranking:** on noisy demand, paired by seed against "no control" (same
  seeds, same noise), so the level noise common to all controllers cancels.
  Report mean and sd of the paired differences. Deterministic demand is
  reported alongside.
- **Guardrail:** `storage_excess_veh`, the most vehicles any metered ramp
  held above its `rpl_storage`, sampled once per control period. A row with
  1 vehicle or more is flagged and not ranked against compliant rows. All
  overflow counts, whatever its cause (project lead, 1 Dec 2026).

## Leaderboard format (`ripple-leaderboard/0.1`)

`results/benchmark/leaderboard.json`: `{"format", "code_version", "rows"}`;
each row:

```
scenario, variant, controller, kind ("baseline" | "submission"), engine,
control_period_s,
deterministic: {score_veh_h, total_time_spent_veh_h, limit_delay_veh_h, storage_excess_veh},
noisy: {seeds, noise, scores_veh_h, score_mean_veh_h, score_sd_veh_h, storage_excess_max_veh}
```

## Known answers (declared before the tests ran)

1. Gymnasium's `check_env` and PettingZoo's `parallel_api_test` pass.
2. An episode with every action at 1 (no control) sums to exactly minus the
   engine's time spent from `Engine.run(drop="ltm")`; the parallel
   environment gives the same.
3. ALINEA through the environment gives the same time spent as ALINEA on
   the engine, on E1 normal and incident.
4. A held speed limit: the episode's crossing delay equals the engine's
   `limit_delay_veh_h`, and the return is minus their sum.
5. The same noise seed gives the same episode; another seed a different
   one; no noise returns to the deterministic demand.
6. (24 Dec 2026, with the signal levers) Max-pressure through the
   environment gives its own `Engine.run` time spent, on the isolated junction
   and on the 2x2 grid; the API checks pass with signals. All pass
   ([tests](../tests/test_env.py)). With signals the engine step is 1 s; use a
   control period of 5-10 s.

## Results (1 Dec 2026)

[`tests/test_env.py`](../tests/test_env.py): 9 tests, all pass, answers 2-4
equal to 1e-9 relative. One engine fix found on the way: an observation at
the horizon read demand one step past the end of the profile (now 0).

Baselines ([`experiments/benchmark_baselines.py`](../experiments/benchmark_baselines.py),
[`results/benchmark/`](../results/benchmark/)), E1, noisy seeds 0-4:

| Variant | Controller | Deterministic score | Paired vs no control (mean ± sd) | Storage excess (veh) |
|---|---|---:|---:|---:|
| normal | no control | 6,458.0 | 0 | 0 |
| normal | fixed meters 600 | 6,181.6 | −190.8 ± 27.2 | **200.4** (flagged) |
| normal | fixed meters 450 | 6,858.3 | +1,044.9 ± 859.0 | **688.8** (flagged) |
| normal | fixed meters 300 | 14,557.8 | +8,603.4 ± 1,135.8 | **1,288.8** (flagged) |
| normal | ALINEA | 6,251.1 | −179.8 ± 42.6 | 0.2 |
| incident | no control | 8,845.2 | 0 | 0 |
| incident | fixed meters 600 | 8,915.0 | +70.2 ± 83.3 | **257.4** (flagged) |
| incident | fixed meters 450 | 10,168.7 | +1,524.6 ± 380.6 | **688.8** (flagged) |
| incident | fixed meters 300 | 15,923.1 | +7,429.6 ± 768.9 | **1,288.8** (flagged) |
| incident | ALINEA | 8,578.1 | −257.4 ± 13.0 | **76.4** (flagged) |
| normal | fixed meters 600 + queue override | 6,241.1 | −141.1 ± 10.2 | 0 |
| normal | **ALINEA + queue override** | 6,253.2 | **−178.0 ± 42.0** | 0 |
| incident | fixed meters 600 + queue override | 9,015.7 | +184.0 ± 62.6 | **13.9** (flagged) |
| incident | ALINEA + queue override | 8,581.3 | −254.3 ± 12.8 | **75.8** (flagged) |

![baselines](../results/benchmark/fig_baselines.png)

**Findings.**

1. **The guardrail decides the board.** On the normal peak a fixed 600 veh/h
   meter scores slightly better than ALINEA (−191 vs −180 veh-h) only by
   storing 200 vehicles more than the ramps hold. Without the guardrail the
   leaderboard would reward that.
2. **Plain ALINEA also overflows on the incident** (76 vehicles): it has no
   queue override. The queue-override rows below test the obvious fix.
3. **Pairing matters.** Level noise moves every controller's score by about
   ±800 veh-h; paired by seed, ALINEA's gain is −180 ± 43 (normal) and
   −257 ± 13 (incident).
4. The deterministic ALINEA gain (−207 veh-h on the normal peak) matches
   E2's UNsim figure, as answer 3 requires.

### Queue-override rows (added 1 Dec 2026)

The queue override (Smaragdis and Papageorgiou 2003; the engine's
`storage=True` from S5) releases at least what keeps each ramp's queue
within its storage, whatever the controller asks: `RippleEnv(sc,
storage=True)`, flagged `queue_override` in the row.

Declared before running: (a) the environment reproduces
`Engine.run(storage=True)` exactly; (b) no ramp exceeds its storage; (c) an
override row scores between its plain controller and no control.

- (a) holds (1e-9), normal and incident.
- **(b) fails on the incident.** With ALINEA + override, ramp 1 holds up to
  176 vehicles against 120. The override opens the meter, but by then the
  incident's queue has reached ramp 1's merge, and the ramp discharges only
  what the merge accepts (about 695 veh/h on average while over storage,
  against 1,800 capacity). The override can stop a meter from holding
  vehicles back; it cannot push them into a jammed merge. With no control
  the same ramp peaks at 94 vehicles, because it never built a backlog. The
  test now checks what does hold: a ramp is over storage only while its
  merge, not the meter, limits it.
- (c) holds for ALINEA (normal −178 vs −180 and 0; incident −254 vs −257
  and 0) and for fixed 600 on the normal peak (−141 vs −191 and 0), but
  **not for fixed 600 on the incident**: +184, worse than both plain fixed
  600 (+70) and no control.

**What the rows say.**

1. **On the normal peak, ALINEA + queue override is the best compliant
   baseline**, −178 ± 42 veh-h. The fixed meter's apparent lead disappears
   once it must respect storage (−191 → −141).
2. **On the incident no metering baseline is compliant.** A meter that
   stores vehicles early can leave a backlog that a later jam at the merge
   traps. Staying within storage there needs a controller that anticipates
   the spillback (release earlier) or a guardrail defined on what the meter
   controls.

**Decision (project lead, 1 Dec 2026): the guardrail counts all overflow**,
whatever its cause. A ramp's neighbours see the queue either way, and a
meter-caused-only rule would let a controller stockpile vehicles early and
blame a later jam. So on the incident no baseline is compliant yet; a
controller that anticipates spillback is the open challenge.

**Not done here:** RL training, a fully JAX-vectorised environment, a
SUMO-backed environment, a submission script, finite observation bounds
(Gymnasium warns about the infinite upper bound; densities are bounded by jam
density, queues are not).
