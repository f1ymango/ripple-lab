"""The ripple map from the world model (docs/ripple-map-gradient.md): what
pulling each lever does to the network's cost and where it is felt.

* :func:`perturbed`: pull every lever and predict again; drivers re-route.
* :func:`gradient`: first-order effects around the unperturbed plan, drivers
  keeping its routes. Reverse mode gives dJ / d(open share) for every link in
  one pass, forward mode each lever's footprint."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from . import world_model as wm


def _cost(g, r, arrivals, setting, start_min: int):
    """(vehicle-hours from ``start_min`` on, the same per link)."""
    _, on, _, spent, *_ = wm.rollout(g, r, arrivals, setting, w=wm.start(g, r))
    return jnp.sum(spent[start_min:]), jnp.sum(on[start_min:], axis=0) / 60


def perturbed(g, r, arrivals, settings, start_min: int = 15, chunk: int = 16):
    """``settings``: four (levers, links, periods) arrays, the first row the
    plan without a lever. Returns (dJ, vehicle-hours change per link)."""
    f = jax.jit(jax.vmap(lambda *s: _cost(g, r, jnp.asarray(arrivals), s, start_min)))
    rows = [f(*(x[k:k + chunk] for x in settings)) for k in range(0, len(settings[0]), chunk)]
    J, per = (np.concatenate([np.asarray(x[i], float) for x in rows]) for i in (0, 1))
    return J[1:] - J[0], per[1:] - per[0]


def slopes(g, r, arrivals, setting, start_min: int = 15):
    """dJ / d(open share) of every link and period, by reverse mode."""
    gate, open_, shut, advice = (jnp.asarray(x, jnp.float32) for x in setting)
    f = jax.jit(jax.grad(lambda o: _cost(g, r, jnp.asarray(arrivals), (gate, o, shut, advice), start_min)[0]))
    return np.asarray(f(open_), float)


def gradient(g, r, arrivals, setting, changes, start_min: int = 15, chunk: int = 8):
    """First-order effect of each change of the open shares, ``changes``
    (levers, links, periods). Returns (dJ, vehicle-hours change per link)."""
    gate, open_, shut, advice = (jnp.asarray(x, jnp.float32) for x in setting)

    def one(d):
        f = lambda o: _cost(g, r, jnp.asarray(arrivals), (gate, o, shut, advice), start_min)  # noqa: E731
        return jax.jvp(f, (open_,), (d,))[1]

    f = jax.jit(jax.vmap(one))
    rows = [f(jnp.asarray(changes[k:k + chunk], jnp.float32)) for k in range(0, len(changes), chunk)]
    return tuple(np.concatenate([np.asarray(x[i], float) for x in rows]) for i in (0, 1))
