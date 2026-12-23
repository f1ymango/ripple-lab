"""The world model compiled for speed: many candidate settings at once.

The same arithmetic as :func:`ripple_lab.world_model.rollout` (single
precision, two sweeps), written as plain loops over links and movements with
``LANES`` candidates side by side in the innermost one, so each instruction
advances 16 candidates. Compiled by Numba; one group of candidates per
thread. tests/test_world_fast.py holds it to the JAX version."""

from __future__ import annotations

import numpy as np
from numba import njit, prange

from . import world_core as wc
from . import world_model as wm

LANES = 16
BIG = np.float32(1e9)
_F = np.float32


def prepare(g: wc.Graph, r: wm.Routes) -> dict:
    """Static arrays, with movements grouped by the link they leave and by
    the junction they cross."""
    mi, mj = np.asarray(g.mi), np.asarray(g.mj)
    n = len(g.tf)
    order = np.lexsort((mj, mi))
    mi, mj = mi[order], mj[order]
    first = np.searchsorted(mi, np.arange(n + 1))
    # junctions: links that share onward links
    junction = np.full(n, -1)
    count = 0
    for i in range(n):
        if first[i] == first[i + 1] or junction[i] >= 0:
            continue
        outs = set(mj[first[i]:first[i + 1]])
        for k in range(i, n):
            if first[k] < first[k + 1] and outs & set(mj[first[k]:first[k + 1]]):
                junction[k] = count
        count += 1
    ins = [np.nonzero(junction == c)[0] for c in range(count)]
    outs = [np.unique(np.concatenate([mj[first[i]:first[i + 1]] for i in x])) for x in ins]
    ptr = lambda xs: np.concatenate([[0], np.cumsum([len(x) for x in xs])]).astype(np.int32)  # noqa: E731
    cat = lambda xs: np.concatenate(xs).astype(np.int32)  # noqa: E731
    H = 1
    while H < int(np.ceil(max(g.tf.max(), g.tw.max()))) + 2:
        H *= 2
    f = lambda x: np.ascontiguousarray(x, _F)  # noqa: E731
    dest = np.where(r.ends_at.max(1) > 0.5, r.ends_at.argmax(1), -1).astype(np.int32)
    return dict(H=H, tf=f(g.tf), tw=f(g.tw), cap=f(g.cap), store=f(g.store), origin=np.asarray(g.origin, np.int32),
                exit=np.asarray(g.exit, np.bool_), mi=mi.astype(np.int32), mj=mj.astype(np.int32), first=first.astype(np.int32),
                in_ptr=ptr(ins), ins=cat(ins), out_ptr=ptr(outs), outs=cat(outs),
                free_s=f(r.free_s), kc=f(r.kc), wave=f(r.wave), dest=dest, od=f(r.od), order=order)


@njit(fastmath=True, cache=True)
def _onward(cost, first, mj, dest, D, V, goes):
    """Cost to go V[link, destination, lane] and the chosen movement."""
    n = len(first) - 1
    V[:] = BIG
    for i in range(n):
        if dest[i] >= 0:
            for b in range(LANES):
                V[i, dest[i], b] = cost[i, b]
    best = np.empty(LANES, np.float32)
    for sweep in range(200):
        moved = False
        for back in range(n):  # alternate the order: long ways settle in fewer sweeps
            i = back if sweep % 2 else n - 1 - back
            if first[i] == first[i + 1]:
                continue
            for d in range(D):
                best[:] = V[mj[first[i]], d]
                for m in range(first[i] + 1, first[i + 1]):
                    j = mj[m]
                    for b in range(LANES):
                        best[b] = min(best[b], V[j, d, b])
                worst = _F(0.0)
                for b in range(LANES):
                    v = min(cost[i, b] + best[b], BIG)
                    worst = max(worst, V[i, d, b] - v)
                    V[i, d, b] = min(V[i, d, b], v)
                moved |= worst > 0
        if not moved:
            break
    for i in range(n):
        for d in range(D):
            for b in range(LANES):
                m1 = -1
                v = BIG / 2
                for m in range(first[i], first[i + 1]):
                    if V[mj[m], d, b] < v:
                        v, m1 = V[mj[m], d, b], m
                goes[i, d, b] = m1


@njit(fastmath=True, cache=True)
def _split(mix, goes, first, beta, D):
    n = len(first) - 1
    for i in range(n):
        a, z = first[i], first[i + 1]
        if a == z:
            continue
        beta[a:z] = 0
        for d in range(D):
            for b in range(LANES):
                m = goes[i, d, b]
                if m >= 0:
                    beta[m, b] += mix[i, d, b]
        for b in range(LANES):
            t = _F(0.0)
            for m in range(a, z):
                t += beta[m, b]
            for m in range(a, z):
                beta[m, b] = beta[m, b] / t if t > 1e-6 else _F(1.0 / (z - a))


@njit(fastmath=True, cache=True)
def _group(H, tf, tw, cap, store, origin, exit_, mi, mj, first, in_ptr, ins, out_ptr, outs, free_s, kc, wave, dest, od,
           arrivals, gate, open_, shut, advice, lean, sends, takes, use_net, minutes, spent, on_end, net):
    n, D, O, P = len(tf), od.shape[1], od.shape[0], len(mi)
    up, dn = np.zeros((H, n, LANES), np.float32), np.zeros((H, n, LANES), np.float32)
    queue = np.zeros((O, LANES), np.float32)
    held, full = np.zeros((n, LANES), np.float32), np.zeros((n, LANES), np.float32)
    mix = np.full((n, D, LANES), _F(1.0 / D), np.float32)
    V, goes = np.empty((n, D, LANES), np.float32), np.zeros((n, D, LANES), np.int32)
    beta, moved = np.zeros((P, LANES), np.float32), np.zeros((P, LANES), np.float32)
    cost, see = np.empty((n, LANES), np.float32), np.empty((n, LANES), np.float32)
    send, recv = np.empty((n, LANES), np.float32), np.empty((n, LANES), np.float32)
    out, into, lam = np.empty((n, LANES), np.float32), np.empty((n, LANES), np.float32), np.empty((n, LANES), np.float32)
    co, ci, ca = np.empty((n, LANES), np.float32), np.empty((n, LANES), np.float32), np.empty((n, LANES), np.float32)
    total, top = np.empty((n, LANES), np.float32), np.empty((n, LANES), np.float32)
    rest, weight = np.empty((n, LANES), np.float32), np.empty((n, LANES), np.float32)
    up0, size = np.empty((n, LANES), np.float32), np.empty(LANES, np.float32)
    load, tank = np.zeros((n, D, LANES), np.float32), np.empty((n, D, LANES), np.float32)
    lf, ln = np.floor(tf).astype(np.int64), np.floor(tw).astype(np.int64)
    k = 0  # step; row k % H holds the counts now
    ref = _F(0.0)
    for t in range(minutes):
        p = t // 5
        now = k % H
        for i in range(n):
            for b in range(LANES):
                x = max(up[now, i, b] - dn[now, i, b], _F(1e-6))
                slow = wave[i] * x / max(store[i] - x, _F(1e-3) * store[i])
                see[i, b] = free_s[i] if x <= kc[i] else max(slow, free_s[i])
                up0[i, b] = up[now, i, b]
        if t % 5 == 0:
            for i in range(n):
                for b in range(LANES):
                    cost[i, b] = see[i, b] + advice[i, p, b] + _F(wm.AVOID_S) * shut[i, p, b]
                    ca[i, b] = cap[i] * open_[i, p, b]
                    co[i, b] = min(ca[i, b], cap[i] * gate[i, p, b])
                    ci[i, b] = _F(0.0) if shut[i, p, b] > 0.5 else ca[i, b]
            _onward(cost, first, mj, dest, D, V, goes)
            _split(mix, goes, first, beta, D)
            if use_net:
                _net(net, up, dn, queue, held, full, now, H, see, cost, beta, co, ci, tf, tw, cap, store, kc, free_s,
                     origin, exit_, mi, mj, first, lean, sends, takes, k)
                for i in range(n):
                    for b in range(LANES):
                        co[i, b] *= sends[i, b]
                        ca[i, b] *= sends[i, b]
                        ci[i, b] *= takes[i, b]
        else:
            _split(mix, goes, first, beta, D)
        if use_net:
            for i in range(n):
                a, z = first[i], first[i + 1]
                for b in range(LANES):
                    s = _F(0.0)
                    for m in range(a, z):
                        s += beta[m, b] * lean[m, b]
                    if s > 1e-6:
                        for m in range(a, z):
                            beta[m, b] = beta[m, b] * lean[m, b] / s
        moved[:] = 0
        spent[t] = 0
        for _ in range(12):
            now, nxt = k % H, (k + 1) % H
            for b in range(LANES):
                size[b] = 0
            for i in range(n):
                f1, f2 = tf[i] - lf[i], tw[i] - ln[i]
                # now + 1 - delay, between two whole steps (0 before the start)
                a1, b1 = k + 1 - lf[i], k - lf[i]
                a2, b2 = k + 1 - ln[i], k - ln[i]
                ua, ub, da, db = up[a1 % H, i], up[b1 % H, i], dn[a2 % H, i], dn[b2 % H, i]
                wa1, wb1 = _F(1 - f1) if a1 >= 0 else ref, _F(f1) if b1 >= 0 else ref
                wa2, wb2 = _F(1 - f2) if a2 >= 0 else ref, _F(f2) if b2 >= 0 else ref
                for b in range(LANES):
                    U, Q = up[now, i, b], dn[now, i, b]
                    size[b] += U - Q
                    fr = max(ua[b] * wa1 + ub[b] * wb1 - Q, _F(0.0))
                    sl = _F(1 - wc.DROP) * ca[i, b]
                    send[i, b] = min(fr, min(sl, co[i, b]) if (held[i, b] > 0.5 and fr > sl) else co[i, b])
                    rc = max(da[b] * wa2 + db[b] * wb2 + store[i] - U, _F(0.0))
                    recv[i, b] = min(rc, _F(1 - wc.DROP) * ci[i, b] if full[i, b] > 0.5 else ci[i, b])
                    into[i, b] = 0
                    total[i, b] = 0
            for o in range(O):
                for b in range(LANES):
                    size[b] += queue[o, b]
            for b in range(LANES):
                spent[t, b] += size[b] * _F(5.0 / 3600)
            for c in range(len(in_ptr) - 1):
                _junction(ins[in_ptr[c]:in_ptr[c + 1]], outs[out_ptr[c]:out_ptr[c + 1]], first, mj, beta, send, recv, out,
                          into, total, lam, top, rest, weight, moved)
            for i in range(n):
                if exit_[i]:
                    for b in range(LANES):
                        out[i, b] = send[i, b]
                o = origin[i]
                if o >= 0:
                    for b in range(LANES):
                        w = queue[o, b] + arrivals[k, o, b]
                        e = min(w, recv[i, b])
                        queue[o, b] = w - e
                        into[i, b] += e
                for b in range(LANES):
                    held[i, b] = out[i, b] < send[i, b] * _F(1 - 1e-4) - _F(1e-5)
                    full[i, b] = total[i, b] > recv[i, b] * _F(1 + 1e-4) + _F(1e-5)
                    up[nxt, i, b] = up[now, i, b] + into[i, b]
                    dn[nxt, i, b] = dn[now, i, b] + out[i, b]
            k += 1
        # destinations after the minute
        now = k % H
        for _ in range(2):
            for i in range(n):
                o = origin[i]
                for d in range(D):
                    share = od[o, d] if o >= 0 else ref
                    for b in range(LANES):
                        tank[i, d, b] = load[i, d, b] + share * (up[now, i, b] - up0[i, b])
            for i in range(n):
                for m in range(first[i], first[i + 1]):
                    j = mj[m]
                    size[:] = 0
                    for d in range(D):
                        for b in range(LANES):
                            size[b] += mix[i, d, b] * _F(goes[i, d, b] == m)
                    for b in range(LANES):
                        size[b] = moved[m, b] / max(size[b], _F(1e-9))
                    for d in range(D):
                        for b in range(LANES):
                            tank[j, d, b] += mix[i, d, b] * size[b] * _F(goes[i, d, b] == m)
            for i in range(n):
                size[:] = 0
                for d in range(D):
                    for b in range(LANES):
                        size[b] += tank[i, d, b]
                for d in range(D):
                    for b in range(LANES):
                        mix[i, d, b] = tank[i, d, b] / max(size[b], _F(1e-4)) if size[b] > _F(1e-4) else mix[i, d, b]
        for i in range(n):
            for d in range(D):
                for b in range(LANES):
                    load[i, d, b] = mix[i, d, b] * (up[now, i, b] - dn[now, i, b])
    for i in range(n):
        for b in range(LANES):
            on_end[i, b] = up[k % H, i, b] - dn[k % H, i, b]


@njit(fastmath=True, cache=True)
def _junction(ins, outs, first, mj, beta, send, recv, out, into, total, lam, top, rest, weight, moved):
    """Node model (:func:`world_core.node_flows`) of one junction."""
    for i in ins:
        for m in range(first[i], first[i + 1]):
            j = mj[m]
            for b in range(LANES):
                total[j, b] += send[i, b] * beta[m, b]
    any_over = _F(0.0)
    for j in outs:
        for b in range(LANES):
            any_over = max(any_over, total[j, b] - recv[j, b])
    for i in ins:
        for b in range(LANES):
            out[i, b] = send[i, b]
    if any_over > 0:
        for j in outs:
            for b in range(LANES):
                lam[j, b] = BIG
        for _ in range(wc.ROUNDS):
            for j in outs:
                for b in range(LANES):
                    top[j, b] = rest[j, b] = weight[j, b] = 0
            for i in ins:
                for m in range(first[i], first[i + 1]):
                    j = mj[m]
                    for b in range(LANES):
                        if beta[m, b] > wc.EPS and total[j, b] > recv[j, b]:
                            top[j, b] = max(top[j, b], out[i, b])
            for i in ins:
                for m in range(first[i], first[i + 1]):
                    j = mj[m]
                    for b in range(LANES):
                        at = beta[m, b] > wc.EPS and out[i, b] >= min(lam[j, b], top[j, b]) - _F(wc.EPS)
                        rest[j, b] += _F(0.0) if at else out[i, b] * beta[m, b]
                        weight[j, b] += beta[m, b] if at else _F(0.0)
            for j in outs:
                for b in range(LANES):
                    if total[j, b] > recv[j, b]:
                        lam[j, b] = max(recv[j, b] - rest[j, b], _F(0.0)) / max(weight[j, b], _F(wc.EPS))
            for i in ins:
                for b in range(LANES):
                    out[i, b] = send[i, b]
                for m in range(first[i], first[i + 1]):
                    j = mj[m]
                    for b in range(LANES):
                        if beta[m, b] > wc.EPS:
                            out[i, b] = min(out[i, b], lam[j, b])
        for j in outs:
            for b in range(LANES):
                rest[j, b] = 0
        for i in ins:
            for m in range(first[i], first[i + 1]):
                for b in range(LANES):
                    rest[mj[m], b] += out[i, b] * beta[m, b]
        for j in outs:
            for b in range(LANES):
                rest[j, b] = recv[j, b] / max(rest[j, b], _F(wc.EPS)) if rest[j, b] > recv[j, b] else _F(1.0)
        for i in ins:
            for b in range(LANES):
                top[i, b] = 1
            for m in range(first[i], first[i + 1]):
                for b in range(LANES):
                    if beta[m, b] > wc.EPS:
                        top[i, b] = min(top[i, b], rest[mj[m], b])
            for b in range(LANES):
                out[i, b] *= top[i, b]
    for i in ins:
        for m in range(first[i], first[i + 1]):
            j = mj[m]
            for b in range(LANES):
                x = out[i, b] * beta[m, b]
                moved[m, b] += x
                into[j, b] += x


@njit(fastmath=True, cache=True)
def _dense(w, c, x, y):
    """y[out, lane] = x[in, lane] through one layer."""
    a, z = w.shape
    for o in range(z):
        for b in range(LANES):
            y[o, b] = c[o]
    for i in range(a):
        for o in range(z):
            v = w[i, o]
            for b in range(LANES):
                y[o, b] += v * x[i, b]


@njit(fastmath=True, cache=True)
def _gelu(y):
    for o in range(y.shape[0]):
        for b in range(LANES):
            x = y[o, b]
            y[o, b] = _F(0.5) * x * (_F(1.0) + np.tanh(_F(0.7978845608) * (x + _F(0.044715) * x * x * x)))


@njit(fastmath=True, cache=True)
def _net(net, up, dn, queue, held, full, now, H, see, cost, beta, co, ci, tf, tw, cap, store, kc, free_s, origin, exit_, mi,
         mj, first, lean, sends, takes, k):
    """:func:`ripple_lab.closure.correct`, layer by layer."""
    (e1w, e1b, e2w, e2b, dw, db, uw, ub, xw, xb, mw, mb, ow, ob, lw, lb) = net
    n, W = len(tf), e1w.shape[1]
    h = np.empty((n, W, LANES), np.float32)
    x, y = np.empty((e1w.shape[0], LANES), np.float32), np.empty((W, LANES), np.float32)
    back = 12
    then = (k - back) % H
    fresh = k < back
    thr = np.empty((2, n, LANES), np.float32)
    for i in range(n):
        q = max(cap[i], _F(1e-6))
        for b in range(LANES):
            U, Q = up[now, i, b], dn[now, i, b]
            on = U - Q
            fin = (U - (_F(0.0) if fresh else up[then, i, b])) / (back * q)
            fout = (Q - (_F(0.0) if fresh else dn[then, i, b])) / (back * q)
            thr[0, i, b], thr[1, i, b] = on / max(store[i], _F(1e-6)), fout
            wait = queue[origin[i], b] if origin[i] >= 0 else _F(0.0)
            x[0, b] = thr[0, i, b]
            x[1, b] = min(on / max(kc[i], _F(1e-6)), _F(5.0)) / _F(5.0)
            x[2, b] = on > kc[i]
            x[3, b], x[4, b], x[5, b], x[6, b] = fin, fout, held[i, b], full[i, b]
            x[7, b] = np.log1p(wait / max(store[i], _F(1e-6)))
            x[8, b] = np.log1p(min(see[i, b] / free_s[i], _F(100.0)) - _F(1.0))
            x[9, b], x[10, b] = co[i, b] / q, ci[i, b] / q
            x[11, b], x[12, b] = np.log(tf[i]) / _F(3.0), np.log(tw[i]) / _F(3.0)
            x[13, b], x[14, b] = exit_[i], origin[i] >= 0
            x[15, b] = np.log1p(max(cost[i, b] - see[i, b], _F(0.0)) / free_s[i]) / _F(5.0)
        _dense(e1w, e1b, x, y)
        _gelu(y)
        _dense(e2w, e2b, y, h[i])
        _gelu(h[i])
    din = np.zeros(n, np.float32)
    for m in range(len(mj)):
        din[mj[m]] += 1
    down, upw = np.empty((n, W, LANES), np.float32), np.empty((n, W, LANES), np.float32)
    a_d, a_u = np.empty((n, W, LANES), np.float32), np.empty((n, W, LANES), np.float32)
    big = np.empty((3 * W, LANES), np.float32)
    for q in range(dw.shape[0]):
        for i in range(n):
            _dense(dw[q], db[q], h[i], a_d[i])
            _dense(uw[q], ub[q], h[i], a_u[i])
        down[:] = 0
        upw[:] = 0
        for m in range(len(mj)):
            i, j = mi[m], mj[m]
            s1, s2 = _F(1.0) / din[j], _F(1.0) / (first[i + 1] - first[i])
            for o in range(W):
                for b in range(LANES):
                    down[j, o, b] += a_d[i, o, b] * s1
                    upw[i, o, b] += a_u[j, o, b] * s2
        for i in range(n):
            big[:W], big[W:2 * W], big[2 * W:] = h[i], down[i], upw[i]
            _dense(xw[q], xb[q], big, y)
            _gelu(y)
            for o in range(W):
                for b in range(LANES):
                    h[i, o, b] += y[o, b]
    pair = np.empty((2 * W + 5, LANES), np.float32)
    one, two = np.empty((1, LANES), np.float32), np.empty((2, LANES), np.float32)
    for m in range(len(mj)):
        i, j = mi[m], mj[m]
        pair[:W], pair[W:2 * W] = h[i], h[j]
        ratio = min(max(cap[j], _F(1e-6)) / max(cap[i], _F(1e-6)), _F(4.0)) / _F(4.0)
        for b in range(LANES):
            pair[2 * W, b], pair[2 * W + 1, b] = beta[m, b], beta[m, b] * thr[1, i, b]
            pair[2 * W + 2, b], pair[2 * W + 3, b], pair[2 * W + 4, b] = thr[0, j, b], ratio, full[j, b]
        _dense(mw, mb, pair, y)
        _gelu(y)
        _dense(ow, ob, y, one)
        for b in range(LANES):
            lean[m, b] = np.exp(_F(1.5) * np.tanh(one[0, b]))
    for i in range(n):
        _dense(lw, lb, h[i], two)
        for b in range(LANES):
            sends[i, b] = np.exp(_F(0.15) * np.tanh(two[0, b]))
            takes[i, b] = np.exp(_F(0.15) * np.tanh(two[1, b]))


@njit(parallel=True, fastmath=True, cache=True)
def _all(H, tf, tw, cap, store, origin, exit_, mi, mj, first, in_ptr, ins, out_ptr, outs, free_s, kc, wave, dest, od,
         arrivals, gate, open_, shut, advice, use_net, minutes, spent, on_end, net):
    G, n = gate.shape[0], len(tf)
    for c in prange(G):
        _group(H, tf, tw, cap, store, origin, exit_, mi, mj, first, in_ptr, ins, out_ptr, outs, free_s, kc, wave, dest, od,
               arrivals[c], gate[c], open_[c], shut[c], advice[c], np.ones((len(mi), LANES), np.float32),
               np.ones((n, LANES), np.float32), np.ones((n, LANES), np.float32), use_net, minutes, spent[c], on_end[c], net)


def weights(params: dict | None) -> tuple:
    from . import closure

    p = params or closure.init(0)
    w = lambda x: np.ascontiguousarray(x, _F)  # noqa: E731
    st = lambda k, a: np.ascontiguousarray(np.stack([np.asarray(q[k][a]) for q in p["rounds"]]), _F)  # noqa: E731
    out = []
    for k in ("enc", "enc2"):
        out += [w(p[k]["w"]), w(p[k]["b"])]
    for k in ("down", "up", "mix"):
        out += [st(k, "w"), st(k, "b")]
    for k in ("move", "move_out", "link_out"):
        out += [w(p[k]["w"]), w(p[k]["b"])]
    return tuple(out)


def rollout(pre: dict, arrivals, setting, params: dict | None = None, minutes: int | None = None):
    """Time spent per candidate and minute (candidates, minutes) in vehicle-
    hours, and vehicles on links at the end. ``arrivals`` (candidates, steps,
    origins); ``setting`` four (candidates, links, periods) arrays. A last,
    partly filled group is completed by repeating its last candidate."""
    N = len(arrivals)
    minutes = arrivals.shape[1] // 12 if minutes is None else minutes
    idx = np.minimum(np.arange(-(-N // LANES) * LANES), N - 1).reshape(-1, LANES)
    lay = lambda x: np.ascontiguousarray(np.moveaxis(np.asarray(x, _F)[idx], 1, -1))  # noqa: E731
    spent = np.zeros((len(idx), minutes, LANES), _F)
    on = np.zeros((len(idx), len(pre["tf"]), LANES), _F)
    _all(*(pre[k] for k in ("H", "tf", "tw", "cap", "store", "origin", "exit", "mi", "mj", "first", "in_ptr", "ins", "out_ptr",
                            "outs", "free_s", "kc", "wave", "dest", "od")), lay(arrivals), *(lay(x) for x in setting),
         params is not None, minutes, spent, on, weights(params))
    flat = lambda x: np.moveaxis(x, -1, 1).reshape(-1, x.shape[1])[:N]  # noqa: E731
    return flat(spent), flat(on)
