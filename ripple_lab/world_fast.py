"""The world model compiled for speed: many candidate settings at once.

``world_fast.c`` holds the same arithmetic as
:func:`ripple_lab.world_model.rollout` (single precision) with 16
candidates side by side in every number, so each instruction advances 16.
Groups of 16 run on a pool of threads. The library is compiled for this CPU
on first use, by the Zig toolchain's C compiler (the ``fast`` extra) or the
compiler named in ``RIPPLE_CC``, and kept in ``build/`` under a name that
changes with the source. tests/test_world_fast.py holds it to the JAX version."""

from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import shlex
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import world_core as wc
from . import world_model as wm

LANES = 16
POLICY_F = 8  # measurements the local policy reads
STEP_S = 5.0
_F = np.float32
SOURCE = Path(__file__).with_name("world_fast.c")
BUILD = Path(__file__).resolve().parent.parent / "build" / "world_fast"
FLAGS = ["-O3", "-march=native", "-ffast-math", "-shared", "-std=gnu11"]


_ARRAYS = ("tf", "tw", "ts", "cap", "store", "coast", "qs", "free_s", "kc", "wave", "od", "origin", "exits", "mi", "mj", "first",
           "dest", "in_ptr", "out_ptr", "outs", "way_out", "place", "size", "up_at", "dn_at", "right")


class _Net(ctypes.Structure):
    _fields_ = ([(k, ctypes.c_int32) for k in ("rows", "n", "M", "D", "O", "J", "periods", "blocks", "hidden",
                                               "rounds", "node_rounds")]
                + [(k, ctypes.c_float) for k in ("drop", "eps", "avoid", "step_s", "none", "share", "follow")]
                + [(k, ctypes.c_void_p) for k in _ARRAYS + ("net", "said")])


@lru_cache(1)
def library():
    """The compiled kernel. Raises RuntimeError where there is no compiler."""
    cc = shlex.split(os.environ["RIPPLE_CC"]) if "RIPPLE_CC" in os.environ else [sys.executable, "-m", "ziglang", "cc"]
    key = hashlib.sha256(SOURCE.read_bytes() + repr((cc, FLAGS, platform.processor())).encode()).hexdigest()[:16]
    lib = BUILD / f"{key}{'.dll' if os.name == 'nt' else '.so'}"
    if not lib.exists():
        lib.parent.mkdir(parents=True, exist_ok=True)
        tmp = lib.with_name(f"{key}-{os.getpid()}{lib.suffix}")
        extra = [] if os.name == "nt" else ["-fPIC"]
        done = subprocess.run([*cc, *FLAGS, *extra, str(SOURCE), "-o", str(tmp)], capture_output=True, text=True)
        if done.returncode:
            raise RuntimeError(f"cannot compile {SOURCE.name} (install the 'fast' extra or set RIPPLE_CC): {done.stderr[-800:]}")
        try:
            os.replace(tmp, lib)
        except PermissionError:  # Windows: another process compiled the same kernel first and has it loaded
            if not lib.exists():
                raise
    dll = ctypes.CDLL(str(lib))
    dll.rollout.argtypes = ([ctypes.POINTER(_Net), ctypes.c_void_p] + [ctypes.c_int32] * 4 + [ctypes.c_void_p] * 9 + [ctypes.c_int32] * 2 + [ctypes.c_void_p] * 2
                                 + [ctypes.c_int32, ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p])
    dll.rollout.restype = None
    dll.memory.argtypes, dll.memory.restype = [ctypes.POINTER(_Net)], ctypes.c_int64
    return dll


_own = threading.local()  # each thread's working memory, kept between calls


def _work(size: int) -> int:
    if getattr(_own, "room", None) is None or _own.room.size < size:
        _own.room = np.empty(size, np.uint8)
    return _own.room.ctypes.data


@lru_cache(4)
def _pool(threads: int) -> ThreadPoolExecutor:
    return ThreadPoolExecutor(threads)


def prepare(g: wc.Graph, r: wm.Routes) -> dict:
    """Static arrays of a network. Links are renumbered by the junction they
    feed, so that a junction's work lies together in memory."""
    mi, mj = np.asarray(g.mi), np.asarray(g.mj)
    n = len(g.tf)
    ways = [np.sort(mj[mi == i]) for i in range(n)]
    junction, outs = np.full(n, n), []  # links that leave the network come last
    for i in range(n):  # links that share an onward link feed the same junction
        if len(ways[i]) and junction[i] == n:
            fed = [k for k in range(i, n) if len(np.intersect1d(ways[k], ways[i]))]
            junction[fed] = len(outs)
            outs.append(np.unique(np.concatenate([ways[k] for k in fed])))
    place = np.argsort(junction, kind="stable")
    new = np.argsort(place)
    J = len(outs)
    if max(len(x) for x in outs) > 64 or np.bincount(junction)[:J].max() > 64 or len(mi) > 0 and max(
            sum(len(ways[k]) for k in np.nonzero(junction == c)[0]) for c in range(J)) > 1024 or r.od.shape[1] > 128:
        raise ValueError("a junction with more links than world_fast.c has room for")
    order = np.lexsort((mj, new[mi]))
    mi, mj = new[mi[order]], mj[order]
    way = np.array([np.searchsorted(outs[junction[place[i]]], j) for i, j in zip(mi, mj)])
    ptr = lambda sizes: np.concatenate([[0], np.cumsum(sizes)]).astype(np.int32)  # noqa: E731
    f = lambda x: np.ascontiguousarray(x, _F)  # noqa: E731
    whole = lambda x: np.ascontiguousarray(x, np.int32)  # noqa: E731
    dest = np.where(r.ends_at.max(1) > 0.5, r.ends_at.argmax(1), -1)
    tf, tw = np.asarray(g.tf)[place], np.asarray(g.tw)[place]
    return dict(right=np.ones(n, _F), **{k: f(np.asarray(getattr(g, k))[place]) for k in ("tf", "tw", "ts", "cap", "store", "coast", "qs")},
                **{k: f(np.asarray(getattr(r, k))[place]) for k in ("free_s", "kc", "wave")}, od=f(r.od),
                origin=whole(np.asarray(g.origin)[place]), exits=whole(np.asarray(g.exit)[place]), dest=whole(dest[place]),
                mi=whole(mi), mj=whole(new[mj]), first=whole(np.searchsorted(mi, np.arange(n + 1))),
                in_ptr=ptr(np.bincount(junction, minlength=n + 1)[:J]), out_ptr=ptr([len(x) for x in outs]),
                outs=whole(new[np.concatenate(outs)]), way_out=whole(way), place=whole(place),
                up_at=ptr(np.ceil(tf).astype(int) + 3), dn_at=ptr(np.ceil(tw).astype(int) + 3))


def told(pre: dict, share: float = 1.0, follow: float = 1.0, right=None) -> dict:
    """The network with its drivers and junctions as they are: ``share`` of the
    drivers look at the times again every period, all of them count ``follow`` of the
    shown advice, and where roads compete for one they go in proportion
    to ``right`` (links; default equal). Its capacity drop is a matter of
    :func:`ripple_lab.world_data.graph` and ``pre["drop"]``."""
    out = {**pre, "share": share, "follow": follow}
    if right is not None:
        out["right"] = np.ascontiguousarray(np.asarray(right)[pre["place"]], _F)
    return out


def doubted(pre: dict, rng, size: float) -> dict:
    """The network with doubt about its physics: capacities and drivers' view of
    travel times off by a log-normal factor per link (``size``), and any
    capacity drop between none and the usual one doubled."""
    n = len(pre["tf"])
    out = dict(pre)
    c = np.exp(rng.normal(0, size, n)).astype(_F)
    for k in ("cap", "qs"):
        out[k] = pre[k] * c
    view = np.exp(rng.normal(0, 2 * size, n)).astype(_F)
    for k in ("free_s", "wave"):
        out[k] = pre[k] * view
    out["drop"] = float(rng.uniform(0, 2 * wc.DROP))
    return out


def weights(params: dict) -> np.ndarray:
    """All weights in one row, in the order world_fast.c reads them."""
    flat = lambda q: [np.asarray(q["w"], _F).ravel(), np.asarray(q["b"], _F).ravel()]  # noqa: E731
    rows = flat(params["enc"]) + flat(params["enc2"])
    for q in params["rounds"]:
        rows += flat(q["down"]) + flat(q["up"]) + flat(q["mix"])
    return np.concatenate(rows + flat(params["move"]) + flat(params["move_out"]) + flat(params["link_out"]))


def rollout(pre: dict, arrivals, setting, params: dict | None = None, minutes: int | None = None,
            threads: int | None = None, policy=None, start: int = 0, lines: bool = False, seen=None, shared: int = 0, said=None, trace: bool = False):
    """Time spent per candidate and minute (candidates, minutes) in vehicle-
    hours, and vehicles on links at the end. ``arrivals`` (candidates or 1,
    steps, origins); ``setting`` four (candidates, links, periods) arrays,
    and perhaps a fifth: hours added per vehicle entering a link (the slower
    crossing under a speed limit);
    ``minutes`` whole periods. ``policy`` (candidates, weights): a local policy
    per candidate (:mod:`ripple_lab.local_policy`), acting from period
    ``start``; ``said`` (links,): minutes of advice it showed just before, which it
    remembers (default none). ``seen``: measured vehicles (on links, waiting at origins), two
    arrays (periods so far + 1, links or origins) at the start of each period,
    which correct every candidate's run; with a first axis of its own each candidate
    reads its own record. ``pre["share"]``: share of the drivers who
    look at the times again every period (default all); more of the kind in
    :func:`told`. ``shared``: the first so many periods
    are the same for all candidates and are run once; a policy must not start
    earlier. With ``trace``, last of all (candidates, periods, 2, links): vehicles on each
    link at the end of every period, and vehicles that left it within. With ``lines``, also the longest wait (vehicles) at each origin per
    candidate. A last, partly filled group costs as much as a full one."""
    dll = library()
    minutes = arrivals.shape[1] // 12 if minutes is None else minutes
    if minutes % wm.PERIOD:
        raise ValueError(f"minutes must be a multiple of {wm.PERIOD}")
    plain = lambda x: np.ascontiguousarray(x, _F)  # noqa: E731
    setting = [plain(x) for x in setting]
    N, n = len(setting[0]), len(pre["tf"])
    if arrivals.shape[1] != 12 * minutes:
        arrivals = arrivals[:, :12 * minutes]
    arrivals = plain(arrivals)
    w = weights(params) if params is not None else None
    size = np.array(wm.BLOCKS, np.int32)
    ptr = lambda x: x.ctypes.data  # noqa: E731
    said = None if said is None else plain(np.asarray(said)[pre["place"]])
    net = _Net(rows=int(pre["up_at"][-1] + pre["dn_at"][-1]), n=n, M=len(pre["mi"]), D=pre["od"].shape[1],
               O=pre["od"].shape[0], J=len(pre["in_ptr"]) - 1, periods=minutes // wm.PERIOD, blocks=len(size),
               hidden=0 if w is None else params["enc"]["w"].shape[1], rounds=0 if w is None else len(params["rounds"]),
               node_rounds=wc.ROUNDS, drop=pre.get("drop", wc.DROP), eps=wc.EPS, avoid=wm.AVOID_S, step_s=STEP_S, none=wc.NONE, share=pre.get("share", 1.0),
               follow=pre.get("follow", 1.0),
               net=None if w is None else ptr(w), said=None if said is None else ptr(said), size=ptr(size), **{k: ptr(pre[k]) for k in _ARRAYS if k != "size"})
    spent, on, line = np.empty((N, minutes), _F), np.empty((N, n), _F), np.empty((N, len(pre["od"])), _F)
    hidden = 0
    if policy is not None:
        policy = plain(policy)
        hidden, odd = divmod(policy.shape[1] - 2 * (POLICY_F + 1), POLICY_F + 3)
        if odd or hidden < 0 or policy.shape[1] > 512:
            raise ValueError("not the weights of a local policy")
    room = dll.memory(ctypes.byref(net))
    slow = setting.pop() if len(setting) == 5 else None
    data = [ptr(arrivals)] + [ptr(x) for x in setting] + [ptr(spent), ptr(on), ptr(line), None if policy is None else ptr(policy), hidden, start]
    if seen is not None:
        seen = [plain(x) for x in seen]
        data += [ptr(seen[0]), ptr(seen[1]), seen[0].shape[-2] - 1]
    else:
        data += [None, None, 0]

    records = len(seen[0]) if seen is not None and seen[0].ndim == 3 else 1
    if records > 1 and (shared or records != N):
        raise ValueError("one record per candidate, and no shared past")
    if trace and shared:
        raise ValueError("the shared past is not traced")
    traced = np.empty((N, net.periods, 2, n), _F) if trace else None
    last = [None if slow is None else ptr(slow), records, None if traced is None else ptr(traced)]
    past = None
    if shared:
        if policy is not None and start < shared:
            raise ValueError("the policy acts within the shared past")
        past = np.empty(room + 256, np.uint8)
        dll.rollout(ctypes.byref(net), _work(room), N, 0, len(arrivals), setting[0].shape[2], *data, ptr(past), 0, shared,
                    *last)

    def group(k):
        dll.rollout(ctypes.byref(net), _work(room), N, k, len(arrivals), setting[0].shape[2], *data,
                    None if past is None else ptr(past), 1, shared, *last)

    threads = threads or os.cpu_count()
    starts = range(0, N, LANES)
    if threads == 1 or N <= LANES:
        for k in starts:
            group(k)
    else:
        list(_pool(threads).map(group, starts))
    return (spent, on) + ((line,) if lines else ()) + ((traced,) if trace else ())
