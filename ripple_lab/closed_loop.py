"""Closed-loop ramp metering on the UNsim engine with the capacity drop.

S3 found that optimised open-loop meter plans sit just below breakdown and
are fragile (docs/metering-with-drop-s3.md, finding 3). Two ways to close the
loop, both from the literature:

* :class:`PlanTracking`: the hierarchy of Papamichail, Kotsialos, Margonis and
  Papageorgiou (2010). An optimiser fixes the plan; local feedback underneath
  tracks it. Here each meter releases the plan's rate (feed-forward) plus an
  integral correction on the gap between the plan's predicted bottleneck
  density and the measured one (ALINEA's law with a time-varying setpoint).
* :class:`RecedingHorizon`: model-predictive control (Bellemans, De Schutter and
  De Moor, 2002; Hegyi, De Schutter and Hellendoorn, 2005; Cao, Nilsson and
  Coogan, 2021). Every few minutes, re-optimise the plan over a finite
  horizon from the current state with CMA-ES, warm-started from the shifted
  previous plan, and apply its first part.

:func:`demand_factors` draws the demand uncertainty both are tested against.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .engine_unsim import Engine, JaxModel, Observation


def demand_factors(engine: Engine, rng: np.random.Generator, level_sd: float = 0.05, block_sd: float = 0.05,
                   block_s: float = 600.0, phi: float = 0.8) -> np.ndarray:
    """Multiplicative demand errors, origins x steps.

    Per origin: exp(a + b(t)), with a ~ N(0, level_sd^2) a level error for the
    whole peak and b an AR(1) process on ``block_s`` blocks (stationary sd
    ``block_sd``, coefficient ``phi``), linearly interpolated between blocks.
    """
    n, T = len(engine.origins), engine.tsize
    blocks = int(np.ceil(T * engine.dt / block_s)) + 1
    b = np.zeros((n, blocks))
    b[:, 0] = rng.normal(0.0, block_sd, n)
    for j in range(1, blocks):
        b[:, j] = phi * b[:, j - 1] + rng.normal(0.0, block_sd * np.sqrt(1 - phi ** 2), n)
    t = np.arange(T) * engine.dt / block_s
    level = rng.normal(0.0, level_sd, (n, 1))
    return np.exp(level + np.stack([np.interp(t, np.arange(blocks), row) for row in b]))


@dataclass
class PlanSchedule:
    """Open loop: release a fixed rate per control period (veh/h)."""

    rates: dict[str, np.ndarray]  # lever_id -> veh/h per period
    period_s: float = 60.0

    def __call__(self, obs: Observation) -> dict[str, float]:
        m = int(round(obs.t_s / self.period_s))
        return {lv: float(r[min(m, len(r) - 1)]) for lv, r in self.rates.items()}


@dataclass
class PlanTracking:
    """Feed-forward plan rate plus integral feedback on the plan's densities.

    r(m) = r_plan(m) + c(m),  c(m) = c(m-1) + gain * (rho_plan(m) - rho(m)),

    with rho the largest lane density over a meter's measured pieces (as
    ALINEA's breakdown guard) and c kept so r stays within [min_rate, cap].
    """

    rates: dict[str, np.ndarray]  # lever_id -> plan veh/h per period
    targets: dict[str, np.ndarray]  # lever_id -> plan density (veh/km/lane) per period
    measure: dict[str, list[str]]  # lever_id -> piece names
    caps: dict[str, float]
    gain: float = 40.0  # veh/h per veh/km/lane, ALINEA's
    min_rate: float = 0.0
    period_s: float = 60.0
    _c: dict[str, float] = field(default_factory=dict, repr=False)

    def __call__(self, obs: Observation) -> dict[str, float]:
        m = int(round(obs.t_s / self.period_s))
        out = {}
        for lv, plan in self.rates.items():
            i = min(m, len(plan) - 1)
            rho = max(obs.lane_density[p] for p in self.measure[lv])
            c = self._c.get(lv, 0.0) + self.gain * (self.targets[lv][i] - rho)
            r = float(np.clip(plan[i] + c, self.min_rate, self.caps[lv]))
            self._c[lv] = r - plan[i]
            out[lv] = r
        return out


@dataclass
class RecedingHorizon:
    """MPC: every ``every_s``, CMA-ES over a ``horizon_s`` fraction plan in
    ``model``'s control periods, from the observed state, under ``model``'s
    (forecast) demand; then release the predicted meter flows until the next
    re-optimisation. The warm start and its shift are always among the
    candidates, so a re-optimisation never predicts worse than keeping the
    previous plan."""

    model: JaxModel  # fraction control, drop=True, on the forecast demand
    horizon_s: float = 7200.0
    every_s: float = 600.0
    evaluations: int = 640
    popsize: int = 16
    sigma0: float = 0.15
    seed: int = 1
    levers: list[str] = field(default_factory=list)
    seconds: float = 0.0
    predicted: list[float] = field(default_factory=list, repr=False)
    _plan: np.ndarray | None = field(default=None, repr=False)
    _release: np.ndarray | None = field(default=None, repr=False)
    _k_start: int = field(default=0, repr=False)

    def __post_init__(self):
        e = self.model.e
        self.levers = self.levers or list(e.meters)
        self.n_steps = int(round(self.horizon_s / e.dt))
        self.periods = int(np.ceil(self.n_steps / self.model.steps_per_period))
        self.single, self.batch = self.model.horizon(self.n_steps)
        self.steps_every = int(round(self.every_s / e.dt))

    def _optimise(self, carry, dropped, k0) -> None:
        import time

        import cma

        jnp = self.model.jnp
        t0 = time.perf_counter()
        n_m = len(self.model.meter_caps)
        if self._plan is None:
            warm = np.full((n_m, self.periods), 0.9)
        else:
            shift = int(round(self.every_s / self.model.steps_per_period / self.model.e.dt))
            warm = np.concatenate([self._plan[:, shift:], np.repeat(self._plan[:, -1:], shift, axis=1)], axis=1)
        k0 = jnp.asarray(k0)

        def score(xs):
            return np.array(self.batch(jnp.asarray(np.stack(xs)), carry, dropped, k0))

        cands = [warm, np.ones_like(warm)]
        vals = score(cands)
        best_val, best = float(vals.min()), cands[int(vals.argmin())]
        es = cma.CMAEvolutionStrategy(warm.ravel(), self.sigma0,
                                      {"bounds": [0, 1], "popsize": self.popsize, "seed": self.seed,
                                       "maxfevals": self.evaluations, "verbose": -9})
        while not es.stop():
            xs = es.ask()
            vals = score([x.reshape(warm.shape) for x in xs])
            es.tell(xs, vals.tolist())
            j = int(vals.argmin())
            if vals[j] < best_val:
                best_val, best = float(vals[j]), xs[j].reshape(warm.shape)
        self._plan = np.asarray(best)
        _, rel = self.single(jnp.asarray(self._plan), carry, dropped, k0)
        self._release = np.array(rel)
        self._k_start = int(k0)
        self.predicted.append(best_val)
        self.seconds += time.perf_counter() - t0

    def __call__(self, obs: Observation) -> dict[str, float]:
        if obs.state is None:
            raise ValueError("RecedingHorizon needs the run's state: use Engine.run(..., drop='ltm')")
        carry, dropped, k = obs.state
        if self._release is None or k - self._k_start >= self.steps_every:
            self._optimise(carry, dropped, k)
        i = k - self._k_start
        per = int(round(60.0 / self.model.e.dt))  # release over the coming minute
        rel = self._release[:, i:i + per].mean(axis=1)
        return {lv: float(r) for lv, r in zip(self.levers, rel)}
