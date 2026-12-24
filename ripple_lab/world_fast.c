/* The world model for many candidate settings at once; see world_fast.py.
 *
 * The arithmetic of ripple_lab/world_model.py's rollout (single precision)
 * as plain loops over links and movements. Every number is a vector V
 * of 16 lanes, one candidate per lane. Needs GCC or Clang vector extensions. */
#include <stdint.h>
#include <string.h>
#if defined(__x86_64__)
#include <immintrin.h>
#endif

#define L 16
#define BIG 1e9f
typedef float V __attribute__((vector_size(64)));
typedef int32_t I __attribute__((vector_size(64)));
typedef const int32_t *restrict Ints;
typedef const float *restrict Floats;

static inline V all(float x) { return x - (V){0}; }
static inline V pick(I c, V a, V b) { return (V)((c & (I)a) | (~c & (I)b)); }
static inline V least(V a, V b) { return pick(a < b, a, b); }
static inline V most(V a, V b) { return pick(a > b, a, b); }
#ifdef __clang__
static inline int any(I c) { return __builtin_reduce_or(c) != 0; }
#else
static inline int any(I c) { int32_t s = 0; for (int b = 0; b < L; b++) s |= c[b]; return s != 0; }
#endif

/* exp, log and tanh to a few units in the last place */
static inline V vexp(V x) {
    x = most(least(x, all(80.f)), all(-80.f));
    I n = __builtin_convertvector(x * 1.44269504f + pick(x < all(0), all(-.5f), all(.5f)), I);
    V f = __builtin_convertvector(n, V);
    V r = x - f * 0.693359375f + f * 2.12194440e-4f;
    V p = ((((1.9875691e-4f * r + 1.3981999e-3f) * r + 8.3334519e-3f) * r + 4.1665796e-2f) * r + 1.6666666e-1f) * r + 0.5f;
    return (p * r * r + r + 1.f) * (V)((n + 127) << 23);
}
static inline V vlog(V x) {
    I u = (I)x, e = ((u >> 23) & 255) - 126;
    V m = (V)((u & 0x007fffff) | 0x3f000000);
    I low = m < all(0.70710678f);
    e += low;
    m = pick(low, m + m, m) - 1.f;
    V f = __builtin_convertvector(e, V), z = m * m;
    V y = ((((((((7.0376836e-2f * m - 1.1514610e-1f) * m + 1.1676998e-1f) * m - 1.2420140e-1f) * m + 1.4249322e-1f) * m
              - 1.6668057e-1f) * m + 2.0000714e-1f) * m - 2.4999993e-1f) * m + 3.3333331e-1f) * m * z;
    return m + (y - 0.5f * z) + f * 0.693147181f;
}
static inline V vtanh(V x) {
    V e = vexp(x + x);
    return pick(x > all(20.f), all(1.f), (e - 1.f) / (e + 1.f));
}
static inline V gelu(V x) { return 0.5f * x * (1.f + vtanh(0.7978845608f * (x + 0.044715f * x * x * x))); }

typedef struct {
    int32_t rows, n, M, D, O, J, periods, blocks, hidden, rounds, node_rounds; /* sizes */
    float drop, eps, avoid, step_s, none, share, follow; /* follow: share of the shown advice that drivers count */
    const float *tf, *tw, *ts, *cap, *store, *coast, *qs, *free_s, *kc, *wave, *od;
    const int32_t *origin, *exits, *mi, *mj, *first, *dest;
    /* junction c: fed by links in_ptr[c] .. in_ptr[c + 1] - 1, leaving by outs[out_ptr[c] ..];
     * movement m takes the way_out[m]-th of these */
    const int32_t *in_ptr, *out_ptr, *outs, *way_out;
    const int32_t *place; /* the caller's number of each link */
    const int32_t *size; /* steps of each block of a period */
    const int32_t *up_at, *dn_at; /* each link's own ring of past counts: rows at[i] .. at[i + 1] - 1 */
    const float *right; /* each link's right of way: competing links go in proportion to it */
    const float *net; /* weights in the order of world_fast.weights, or NULL */
    const float *said; /* minutes of advice the local policy last showed on each link, or NULL for none */
} Net;

typedef struct {
    V *up, *dn, *U, *Q, *U0, *Q0, *queue, *held, *full, *mix, *load, *C, *beta, *sum, *gone, *cost, *see, *send, *recv, *out, *into,
        *gap, *grow, *wait, *co, *ci, *ca, *free, *age, *mark, *was, *lean, *sends, *takes, *h, *downs, *ups, *ad, *au;
    I *goes;
    V *turn; /* (movements, destinations): share of the drivers for d who take m; only if some keep their way */
    int32_t *to; /* (links, destinations): the movement all lanes take, -1 for none, MIXED if they differ */
    int32_t *seen, *met; /* link i has carried drivers for the destinations seen[i * D ..], met[i] of them */
    int8_t *has; /* (links, destinations): is it in that list */
    int32_t *busy; /* (links,) a queue or a slowed discharge in some lane */
    float *din;
} Work;

/* cheapest way on from every link to every destination */
static void onward(const Net *N, const V *cost, V *restrict C, I *restrict goes) {
    int n = N->n, D = N->D;
    Ints first = N->first, mj = N->mj;
    for (int k = 0; k < n * D; k++) C[k] = all(BIG);
    for (int i = 0; i < n; i++) if (N->dest[i] >= 0) C[i * D + N->dest[i]] = cost[i];
    for (int sweep = 0; sweep < 200; sweep++) {
        I moved = {0};
        for (int q = 0; q < n; q++) { /* alternate the order: long ways settle sooner */
            int i = sweep % 2 ? q : n - 1 - q, a = first[i], z = first[i + 1];
            if (a == z) continue;
            V *own = C + i * D;
            for (int d = 0; d < D; d++) {
                V best = C[mj[a] * D + d];
                for (int m = a + 1; m < z; m++) best = least(best, C[mj[m] * D + d]);
                best = least(best + cost[i], own[d]);
                moved |= best < own[d];
                own[d] = best;
            }
        }
        if (!any(moved)) break;
    }
    for (int i = 0; i < n; i++)
        for (int d = 0; d < D; d++) {
            V best = all(BIG / 2);
            I at = (I){0} - 1;
            for (int m = first[i]; m < first[i + 1]; m++) {
                V v = C[mj[m] * D + d];
                I c = v < best;
                best = pick(c, v, best);
                at = (c & m) | (~c & at);
            }
            goes[i * D + d] = at;
        }
}

#define MIXED -2
static void targets(const Net *N, const I *goes, int32_t *restrict to) {
    for (int k = 0; k < N->n * N->D; k++) to[k] = any(goes[k] != goes[k][0]) ? MIXED : goes[k][0];
}

/* a share of the drivers takes the new ways, the others keep theirs */
static void mingle(const Net *N, Work *w, float share) {
    for (int i = 0; i < N->n; i++)
        for (int m = N->first[i]; m < N->first[i + 1]; m++)
            for (int d = 0; d < N->D; d++) {
                V *t = w->turn + (size_t)m * N->D + d, now = pick(w->goes[i * N->D + d] == m, all(1), all(0));
                *t = share < 1 ? share * now + (1.f - share) * *t : now; /* the memory is not cleared */
            }
}

/* per movement, the sum of mix over the destinations that take it */
static inline void taking(const Net *N, const Work *w, int i, V *restrict sum) {
    int D = N->D, a = N->first[i], z = N->first[i + 1];
    const V *restrict mix = w->mix + i * D;
    Ints to = w->to + i * D, seen = w->seen + i * D;
    for (int m = a; m < z; m++) sum[m] = all(0);
    if (N->share < 1) {
        for (int m = a; m < z; m++)
            for (int q = 0; q < w->met[i]; q++) sum[m] += w->turn[(size_t)m * D + seen[q]] * mix[seen[q]];
        return;
    }
    for (int q = 0; q < w->met[i]; q++) {
        int d = seen[q], m = to[d];
        if (m >= 0) sum[m] += mix[d];
        else if (m == MIXED)
            for (m = a; m < z; m++) sum[m] += (V)((w->goes[i * D + d] == m) & (I)mix[d]);
    }
}

static void split(const Net *N, const Work *w) {
    V *restrict beta = w->beta;
    for (int i = 0; i < N->n; i++) {
        int a = N->first[i], z = N->first[i + 1];
        if (a == z) continue;
        taking(N, w, i, beta);
        V t = {0};
        for (int m = a; m < z; m++) t += beta[m];
        I some = t > all(1e-6f);
        V inv = 1.f / pick(some, t, all(1.f));
        for (int m = a; m < z; m++) beta[m] = pick(some, beta[m] * inv, all(1.f / (z - a)));
    }
}

/* add drivers for destination d to link j */
static inline void meet(const Net *N, Work *w, int j, int d, V x) {
    int c = j * N->D + d;
    if (!w->has[c]) {
        if (!any(x > all(0))) return;
        w->has[c] = 1;
        w->seen[j * N->D + w->met[j]++] = d;
    }
    w->load[c] += x;
}

/* x[in] -> y[out] through one layer; returns the weights after it */
static inline const float *dense(const float *w, int in, int out, const V *restrict x, V *restrict y) {
    const float *c = w + in * out;
    for (int o = 0; o < out; o++) y[o] = all(c[o]);
    for (int i = 0; i < in; i++) {
        V xi = x[i];
        for (int o = 0; o < out; o++) y[o] += xi * w[i * out + o];
    }
    return c + out;
}
static inline int size(int in, int out) { return in * out + out; }


/* the learned correction, as ripple_lab/closure.py */
static void correct(const Net *N, Work *w) {
    int n = N->n, W = N->hidden;
    const V *U = w->U, *Q = w->Q, *U0 = w->U0, *Q0 = w->Q0; /* now and a minute ago */
    V x[16], y[64], big[3 * 64 + 8];
    V *thick = w->gap, *flow = w->grow;
    const float *e1 = N->net, *e2 = e1 + size(16, W), *rd = e2 + size(W, W);
    int block = 2 * size(W, W) + size(3 * W, W);
    const float *mv = rd + N->rounds * block, *mo = mv + size(2 * W + 5, W), *lo = mo + size(W, 1);
    for (int i = 0; i < n; i++) {
        float q = N->cap[i] > 1e-6f ? N->cap[i] : 1e-6f, st = N->store[i] > 1e-6f ? N->store[i] : 1e-6f;
        float kc = N->kc[i] > 1e-6f ? N->kc[i] : 1e-6f, r = 1.f / (12 * q);
        V on = U[i] - Q[i];
        thick[i] = on / st;
        flow[i] = (Q[i] - Q0[i]) * r;
        V wait = N->origin[i] >= 0 ? w->queue[N->origin[i]] : all(0);
        x[0] = thick[i];
        x[1] = least(on / kc, all(5.f)) / 5.f;
        x[2] = pick(on > all(N->kc[i]), all(1.f), all(0));
        x[3] = (U[i] - U0[i]) * r;
        x[4] = flow[i];
        x[5] = w->held[i];
        x[6] = w->full[i];
        x[7] = vlog(1.f + wait / st);
        x[8] = vlog(least(w->see[i] / N->free_s[i], all(100.f)));
        x[9] = w->co[i] / q;
        x[10] = w->ci[i] / q;
        x[11] = vlog(all(N->tf[i])) / 3.f;
        x[12] = vlog(all(N->tw[i])) / 3.f;
        x[13] = all(N->exits[i] ? 1.f : 0.f);
        x[14] = all(N->origin[i] >= 0 ? 1.f : 0.f);
        x[15] = vlog(1.f + most(w->cost[i] - w->see[i], all(0)) / N->free_s[i]) / 5.f;
        dense(e1, 16, W, x, y);
        for (int o = 0; o < W; o++) y[o] = gelu(y[o]);
        V *h = w->h + i * W;
        dense(e2, W, W, y, h);
        for (int o = 0; o < W; o++) h[o] = gelu(h[o]);
    }
    for (int q = 0; q < N->rounds; q++) {
        const float *dw = rd + q * block, *uw = dw + size(W, W), *xw = uw + size(W, W);
        for (int i = 0; i < n; i++) {
            dense(dw, W, W, w->h + i * W, w->ad + i * W);
            dense(uw, W, W, w->h + i * W, w->au + i * W);
        }
        memset(w->downs, 0, sizeof(V) * n * W);
        memset(w->ups, 0, sizeof(V) * n * W);
        for (int m = 0; m < N->M; m++) {
            int i = N->mi[m], j = N->mj[m];
            float s1 = 1.f / w->din[j], s2 = 1.f / (N->first[i + 1] - N->first[i]);
            for (int o = 0; o < W; o++) {
                w->downs[j * W + o] += w->ad[i * W + o] * s1;
                w->ups[i * W + o] += w->au[j * W + o] * s2;
            }
        }
        for (int i = 0; i < n; i++) {
            V *h = w->h + i * W;
            memcpy(big, h, sizeof(V) * W);
            memcpy(big + W, w->downs + i * W, sizeof(V) * W);
            memcpy(big + 2 * W, w->ups + i * W, sizeof(V) * W);
            dense(xw, 3 * W, W, big, y);
            for (int o = 0; o < W; o++) h[o] += gelu(y[o]);
        }
    }
    /* the movement layer's part that depends on one end only, once per link */
    for (int i = 0; i < n; i++) {
        V *a = w->ad + i * W, *b = w->au + i * W, *h = w->h + i * W;
        for (int o = 0; o < W; o++) a[o] = b[o] = all(0);
        for (int q = 0; q < W; q++)
            for (int o = 0; o < W; o++) {
                a[o] += h[q] * mv[q * W + o];
                b[o] += h[q] * mv[(W + q) * W + o];
            }
        V two[2];
        dense(lo, W, 2, h, two);
        w->sends[i] = vexp(0.15f * vtanh(two[0]));
        w->takes[i] = vexp(0.15f * vtanh(two[1]));
    }
    const float *me = mv + 2 * W * W, *mc = me + 5 * W;
    for (int m = 0; m < N->M; m++) {
        int i = N->mi[m], j = N->mj[m];
        float qi = N->cap[i] > 1e-6f ? N->cap[i] : 1e-6f, qj = N->cap[j] > 1e-6f ? N->cap[j] : 1e-6f, ratio = qj / qi;
        V e[5] = {w->beta[m], w->beta[m] * flow[i], thick[j], all((ratio < 4.f ? ratio : 4.f) / 4.f), w->full[j]};
        V s = all(mo[W]);
        for (int o = 0; o < W; o++) {
            V v = w->ad[i * W + o] + w->au[j * W + o] + mc[o];
            for (int q = 0; q < 5; q++) v += e[q] * me[q * W + o];
            s += gelu(v) * mo[o];
        }
        w->lean[m] = vexp(1.5f * vtanh(s));
    }
}

/* counts at step k + 1 - delay from the ring h; nothing before the start */
static inline V back(const V *h, int size, int k, float delay) {
    int l = (int)delay, a = k + 1 - l, b = k - l;
    float f = delay - l;
    return (a >= 0 ? h[a % size] * (1.f - f) : all(0)) + (b >= 0 ? h[b % size] * f : all(0));
}

/* world_core.step's limit(): most vehicles that can have entered link i by k + ahead */
static inline V limit(const Net *N, const Work *w, int i, int k, float ahead) {
    V t = w->age[i] + ahead;
    V far = back(w->dn + N->dn_at[i], N->dn_at[i + 1] - N->dn_at[i], k, N->tw[i] + 1.f - ahead) + N->store[i];
    return pick(t >= all(N->tw[i]), far, w->mark[i] + N->qs[i] * t + N->coast[i]);
}

/* Junction solution: outflow out[a] of a feeders from what they send[a] and what the z
 * ways out can take, recv[z]; total[z] receives what is directed at each. beta and way
 * run over the feeders' movements, at[q] .. at[q + 1] - 1 for feeder q; right[q] is
 * its right of way, and lam[j] the flow per unit of it that way out j allows.
 * world_core.node_flows and merge_flows. Returns whether any way out is overloaded. */
static inline int solve(const Net *N, int a, int z, Ints at, Ints way, Floats right, const V *restrict beta, const V *restrict send,
                        const V *restrict recv, V *restrict out, V *restrict total) {
    const V eps = all(N->eps), nil = all(0), one = all(1.f);
    int base = at[0], end = at[a];
    I over = {0};
    for (int j = 0; j < z; j++) total[j] = nil;
    for (int q = 0; q < a; q++) {
        out[q] = send[q];
        for (int m = at[q]; m < at[q + 1]; m++) total[way[m]] += send[q] * beta[m];
    }
    for (int j = 0; j < z; j++) over |= total[j] > recv[j];
    if (!any(over)) return 0;
    if (z == 1) { /* one way out: shares by right, what is left in link order */
        float rights = 0;
        for (int q = 0; q < a; q++) rights += right[q];
        V share = recv[0] / rights, left = recv[0];
        for (int q = 0; q < a; q++) left -= least(send[q], share * right[q]);
        for (int q = 0; q < a; q++) {
            V base = least(send[q], share * right[q]), more = send[q] - base;
            out[q] = base + most(least(left, more), nil);
            left -= more;
        }
        return 1;
    }
    V lam[64], top[64], rest[64], weight[64];
    I used[1024];
    for (int m = base; m < end; m++) used[m - base] = beta[m] > eps;
    for (int j = 0; j < z; j++) lam[j] = all(BIG);
    int settled = 0;
    for (int round = 0; round < N->node_rounds && !settled; round++) {
        I change = {0};
        for (int j = 0; j < z; j++) top[j] = rest[j] = weight[j] = nil;
        for (int q = 0; q < a; q++)
            for (int m = at[q]; m < at[q + 1]; m++) top[way[m]] = most(top[way[m]], pick(used[m - base], out[q] / right[q], nil));
        for (int j = 0; j < z; j++) top[j] = least(lam[j], top[j]) - eps;
        for (int q = 0; q < a; q++)
            for (int m = at[q]; m < at[q + 1]; m++) {
                int j = way[m];
                I full = used[m - base] & (out[q] / right[q] >= top[j]);
                rest[j] += pick(full, nil, out[q] * beta[m]);
                weight[j] += pick(full, beta[m] * right[q], nil);
            }
        for (int j = 0; j < z; j++) {
            V was = lam[j];
            lam[j] = pick(total[j] > recv[j], most(recv[j] - rest[j], nil) / most(weight[j], eps), was);
            change |= lam[j] != was;
        }
        settled = !any(change);
        for (int q = 0; q < a; q++) {
            V x = send[q];
            for (int m = at[q]; m < at[q + 1]; m++) x = least(x, pick(used[m - base], lam[way[m]] * right[q], all(BIG)));
            out[q] = x;
        }
    }
    for (int j = 0; j < z; j++) rest[j] = nil;
    for (int q = 0; q < a; q++)
        for (int m = at[q]; m < at[q + 1]; m++) rest[way[m]] += out[q] * beta[m];
    for (int j = 0; j < z; j++) rest[j] = pick(rest[j] > recv[j], recv[j] / most(rest[j], eps), one);
    for (int q = 0; q < a; q++) {
        V x = one;
        for (int m = at[q]; m < at[q + 1]; m++) x = least(x, pick(used[m - base], rest[way[m]], one));
        out[q] *= x;
    }
    return 1;
}

static inline I shorted(V out, V send) { return out < send * (1.f - 1e-4f) - 1e-5f; }

/* one junction in step k: flows, with the capacity drop from the moment it sets in */
static inline void junction(const Net *N, Work *w, int c) {
    int i0 = N->in_ptr[c], a = N->in_ptr[c + 1] - i0, z = N->out_ptr[c + 1] - N->out_ptr[c];
    Ints outs = N->outs + N->out_ptr[c], at = N->first + i0, way = N->way_out;
    const V nil = all(0), one = all(1.f);
    const float keep = 1.f - N->drop;
    const V *restrict beta = w->beta;
    V recv[64], total[64], *send = w->send + i0, *out = w->out + i0;
    for (int j = 0; j < z; j++) recv[j] = w->recv[outs[j]];
    int over = solve(N, a, z, at, way, N->right + i0, beta, send, recv, out, total);
    if (over) {
        V when[64], since[64], sent[64], share[64];
        I held[64], changed = {0};
        for (int j = 0; j < z; j++) {
            int l = outs[j];
            I full = total[j] > recv[j] * (1.f + 1e-4f) + 1e-5f;
            V t = nil, was = recv[j];
            w->full[l] = pick(full, one, nil);
            if (w->busy[l]) { /* a queue's tail arrives within the step */
                I felt = full & (w->wait[l] <= one) & (total[j] <= w->ci[l]);
                V closing = total[j] - w->grow[l];
                t = most(pick(w->gap[l] <= nil, nil, w->gap[l] / most(closing, all(1e-9f))), w->wait[l]);
                t = pick(felt & (t <= one), t, nil);
            }
            recv[j] = pick(full, least(was, t * total[j] + (one - t) * keep * w->ci[l]), was);
            changed |= recv[j] != was;
            when[j] = pick(full, t, all(BIG));
        }
        for (int q = 0; q < a; q++) {
            V s = all(BIG);
            for (int m = at[q]; m < at[q + 1]; m++) s = least(s, when[way[m]]);
            s = pick(s <= one, s, nil);
            held[q] = shorted(out[q], send[q]);
            sent[q] = send[q];
            send[q] = pick(held[q], least(send[q], s * send[q] + (one - s) * keep * w->ca[i0 + q]), send[q]);
            changed |= send[q] != sent[q];
            share[q] = s;
        }
        if (any(changed)) solve(N, a, z, at, way, N->right + i0, beta, send, recv, out, total);
        for (int q = 0; q < a; q++) {
            int i = i0 + q;
            held[q] |= shorted(out[q], send[q]);
            since[q] = pick(held[q], share[q], nil);
            I on = w->free[i] > keep * w->ca[i], old = w->age[i] < all(N->none / 2);
            I stop = held[q] | ((w->co[i] < all(N->cap[i] * (1.f - 1e-4f))) & (w->free[i] > w->co[i]));
            w->mark[i] = pick(old, w->mark[i], w->Q[i] + pick(held[q], least(since[q] * sent[q], out[q]), nil));
            w->age[i] = pick(stop | (old & on), pick(old, w->age[i] + 1.f, one - since[q]), all(N->none));
            w->held[i] = pick(held[q] | ((w->held[i] > all(0.5f)) & on), one, nil);
            w->busy[i] = any((w->age[i] < all(N->none / 2)) | (w->held[i] > nil));
        }
    } else
        for (int q = 0; q < a; q++) { /* nobody held here: queues only age or end */
            int i = i0 + q;
            I stop = (w->co[i] < all(N->cap[i] * (1.f - 1e-4f))) & (w->free[i] > w->co[i]);
            if (!w->busy[i] && !any(stop)) continue;
            I on = w->free[i] > keep * w->ca[i], old = w->age[i] < all(N->none / 2);
            w->mark[i] = pick(old, w->mark[i], w->Q[i]);
            w->age[i] = pick(stop | (old & on), pick(old, w->age[i] + 1.f, one), all(N->none));
            w->held[i] = pick((w->held[i] > all(0.5f)) & on, one, nil);
            w->busy[i] = any((w->age[i] < all(N->none / 2)) | (w->held[i] > nil));
        }
    V in[64];
    for (int j = 0; j < z; j++) in[j] = nil;
    for (int q = 0; q < a; q++)
        for (int m = at[q]; m < at[q + 1]; m++) in[way[m]] += out[q] * beta[m];
    for (int j = 0; j < z; j++) w->into[outs[j]] = in[j];
}

static void *room(char **p, size_t bytes) {
    void *x = *p;
    *p += (bytes + 63) / 64 * 64;
    return x;
}

/* Candidates k .. k+15 of a plain array [count][rows][wide], one per lane, the first
 * ``cols`` columns, rows in the order of ``place``; the last candidate again where
 * there are no more. */
static void gather(const float *x, int count, int rows, int wide, int cols, int k, const int32_t *place, V *restrict y) {
    for (int b = 0; b < L; b++) {
        const float *from = x + (size_t)(k + b < count ? k + b : count - 1) * rows * wide;
        float *restrict to = (float *)y + b;
        for (int r = 0; r < rows; r++)
            for (int c = 0; c < cols; c++) to[(r * cols + c) * L] = from[(place ? place[r] : r) * wide + c];
    }
}

/* the working memory of one group; with p = 0, its size in bytes */
static size_t layout(const Net *N, Work *w, char *start) {
    char *p = start;
    size_t n = N->n, D = N->D, W = N->net ? N->hidden : 0, v = sizeof(V);
    V **links[] = {&w->U, &w->Q, &w->send, &w->recv, &w->out, &w->into, &w->free, &w->co, &w->ci, &w->ca, &w->gone, &w->held,
                   &w->full, &w->age, &w->mark, &w->was, &w->gap, &w->grow, &w->wait, &w->cost, &w->see, &w->U0, &w->Q0, &w->sends, &w->takes};
    for (size_t q = 0; q < sizeof links / sizeof *links; q++) *links[q] = room(&p, n * v);
    w->up = room(&p, N->up_at[n] * v);
    w->dn = room(&p, N->dn_at[n] * v);
    w->queue = room(&p, N->O * v);
    w->beta = room(&p, N->M * v);
    w->sum = room(&p, N->M * v);
    w->lean = room(&p, N->M * v);
    w->busy = room(&p, n * 4);
    w->met = room(&p, n * 4);
    w->seen = room(&p, n * D * 4);
    w->has = room(&p, n * D);
    w->din = room(&p, n * 4);
    w->to = room(&p, n * D * 4);
    w->mix = room(&p, n * D * v);
    w->load = room(&p, n * D * v);
    w->C = room(&p, n * D * v);
    w->goes = room(&p, n * D * v);
    w->turn = room(&p, N->share < 1 ? (size_t)N->M * D * v : 0);
    V **wide[] = {&w->h, &w->downs, &w->ups, &w->ad, &w->au};
    for (int q = 0; q < 5; q++) *wide[q] = room(&p, n * W * v);
    return p - start;
}

/* bytes of working memory one group needs */
enum { POLICY_F = 8, POLICY_MOST = 512, MOST_D = 128 }; /* measurements and most weights of the local policy */

int64_t memory(const Net *N) {
    Work w;
    size_t steps = (size_t)N->periods * 60;
    return layout(N, &w, (char *)64) + 128 + sizeof(V) * (steps * N->O + (size_t)N->n * (5 * N->periods + 7) + 5 * N->periods + POLICY_MOST + 2 * N->O + 8);
}

/* The local policy: from eight measurements at a link to the advice shown for
 * it (minutes) and, where drivers enter, a change of its gate. A straight line
 * plus one hidden layer; every candidate has its own weights. */
static inline int policy_size(int H) { return 2 * (POLICY_F + 1) + H * (POLICY_F + 1) + 2 * H; }

static inline void act(const V *restrict q, int H, const V *restrict x, V *restrict say) {
    for (int c = 0; c < 2; c++) {
        say[c] = q[POLICY_F];
        for (int f = 0; f < POLICY_F; f++) say[c] += q[f] * x[f];
        q += POLICY_F + 1;
    }
    const V *restrict back = q + H * (POLICY_F + 1);
    for (int h = 0; h < H; h++) {
        V s = q[POLICY_F];
        for (int f = 0; f < POLICY_F; f++) s += q[f] * x[f];
        q += POLICY_F + 1;
        s = most(s, all(0));
        say[0] += back[2 * h] * s;
        say[1] += back[2 * h + 1] * s;
    }
}

/* Bring vehicles on links and waiting to measured numbers. Missing vehicles
 * join the queue at the link's end, or are spread along a link without one;
 * surplus ones leave in the same way. The destinations on a link keep their
 * shares. On a link this run has not used, drivers are
 * taken to head where all trips do, as far as the link leads there. */
static void correction(const Net *N, Work *w, const V *seen, const V *waiting, int k) {
    const int D = N->D;
    for (int i = 0; i < N->n; i++) {
        V on = w->U[i] - w->Q[i], want = seen[i], more = want - on, s = {0};
        if (!any(want >= all(1e-2f)) && !any(on > all(1e-2f))) continue;
        V *restrict mix = w->mix + i * D, *restrict load = w->load + i * D;
        int32_t *here = w->seen + i * D;
        for (int q = 0; q < w->met[i]; q++) s += mix[here[q]];
        I none = s < all(0.5f);
        if (any(none)) {
            V t = {0}, share[MOST_D];
            for (int d = 0; d < D; d++) {
                float x = 0;
                for (int o = 0; o < N->O; o++) x += N->od[(size_t)o * D + d];
                share[d] = pick(w->C[i * D + d] < all(BIG / 2), all(x), all(0));
                t += share[d];
            }
            more = pick(none & (t <= all(0)), all(0), more); /* leads nowhere: left as it is */
            for (int d = 0; d < D; d++) {
                V x = pick(none, share[d] / most(t, all(1e-9f)), all(0));
                if (!any(x > all(0))) continue;
                if (!w->has[i * D + d]) {
                    w->has[i * D + d] = 1;
                    here[w->met[i]++] = d;
                }
                mix[d] = pick(none, x, mix[d]);
            }
        }
        w->U[i] += more;
        V queued = pick(want > all(N->kc[i]), all(1.f), all(0));
        int size = N->up_at[i + 1] - N->up_at[i];
        for (int j = 0; j < size; j++) { /* j steps ago */
            float moving = 1.f - j / N->tf[i];
            w->up[N->up_at[i] + ((k - j) % size + size) % size] += more * most(queued, all(moving > 0 ? moving : 0));
        }
        on += more;
        s = all(0);
        for (int q = 0; q < w->met[i]; q++) s += load[here[q]];
        for (int q = 0; q < w->met[i]; q++) {
            int d = here[q];
            load[d] = pick(s > all(1e-2f), load[d] / most(s, all(1e-2f)), mix[d]) * on;
        }
    }
    for (int o = 0; o < N->O; o++) w->queue[o] = waiting[o];
}

/* Store a run's memory in ``past``, or bring it back. */
static void keep_or_take(void *past, int store, char *body, size_t size, V *before, V *late, V *said, V *spent, V *line, int n, int minutes, int O) {
    char *q = (char *)(((uintptr_t)past + 63) & ~(uintptr_t)63);
    void *part[] = {body, before, late, said, spent, line};
    size_t bytes[] = {size, n * sizeof(V), n * sizeof(V), n * sizeof(V), minutes * sizeof(V), O * sizeof(V)};
    for (int i = 0; i < 6; i++) {
        memcpy(store ? (void *)q : part[i], store ? part[i] : (void *)q, bytes[i]);
        q += bytes[i];
    }
}

/* Candidates k .. k+15 of count. Plain arrays: arrivals [as many or 1][steps][O];
 * gate, open, shut, advice [count][n][wide]; spent [count][minutes] and
 * on [count][n] receive the results, line [count][O] the longest wait at
 * each origin (vehicles). policy [count][policy_size(H)], or 0 for none, acts from
 * period ``from`` on top of the setting. seen [known + 1][n] and waiting
 * [known + 1][O]: vehicles measured on links and at origins at the start of
 * periods 1 to known, which correct the run. With shared > 0 the first
 * ``shared`` periods are the same for all candidates: a call with past_known = 0
 * runs them and stores them in ``past`` (memory(N) bytes, no results); calls
 * with past_known = 1 go on from there. slow [count][n][wide], or 0: hours
 * added to the time spent for every vehicle entering a link. records: 1, or count if every
 * candidate has its own seen and waiting. trace [count][P][2][n], or 0: vehicles on each link
 * at the end of every period and vehicles that left it within. work has memory(N) bytes. */
void rollout(const Net *N, void *work, int32_t count, int32_t k0, int32_t demands, int32_t wide, const float *arrivals_,
             const float *gate_, const float *open_, const float *shut_, const float *advice_, float *spent_, float *on_, float *line_,
             const float *policy_, int32_t H, int32_t from, const float *seen_, const float *waiting_, int32_t known, void *past, int32_t past_known, int32_t shared,
             const float *slow_, int32_t records, float *trace_) {
#if defined(__x86_64__)
    /* fractions of a vehicle below 1e-38 count as none: they cost 100 times as much */
    unsigned int mode = _mm_getcsr();
    _mm_setcsr(mode | 0x8040);
#endif
    const int n = N->n, M = N->M, D = N->D, O = N->O, P = N->periods, minutes = 5 * P;
    const float keep = 1.f - N->drop;
    const size_t v = sizeof(V);
    char *p = (char *)(((uintptr_t)work + 63) & ~(uintptr_t)63);
    Work w;
    char *const base = p;
    const size_t body = layout(N, &w, p);
    p += body;
    V *arrivals = room(&p, demands == 1 ? 0 : (size_t)P * 60 * O * v), *gate = room(&p, (size_t)n * P * v),
      *open = room(&p, (size_t)n * P * v), *shut = room(&p, (size_t)n * P * v), *advice = room(&p, (size_t)n * P * v),
      *spent = room(&p, minutes * v), *line = room(&p, O * v), /* the longest wait at each origin */
      *policy = room(&p, policy_ ? (size_t)policy_size(H) * v : 0), *before = room(&p, n * v), *late = room(&p, n * v),
      *said = room(&p, n * v), *full = room(&p, n * v),
      *slow = room(&p, slow_ ? (size_t)n * P * v : 0), *entered = room(&p, n * v), *now = room(&p, n * v), *wait = room(&p, O * v),
      *left = room(&p, n * v);
    if (policy_) gather(policy_, count, policy_size(H), 1, 1, k0, 0, policy);
    memset(before, 0, n * v);
    memset(late, 0, n * v);
    memset(said, 0, n * v);
    if (demands > 1) gather(arrivals_, demands, P * 60, O, O, k0, 0, arrivals);
    gather(gate_, count, n, wide, P, k0, N->place, gate);
    gather(open_, count, n, wide, P, k0, N->place, open);
    gather(shut_, count, n, wide, P, k0, N->place, shut);
    gather(advice_, count, n, wide, P, k0, N->place, advice);
    if (slow_) gather(slow_, count, n, wide, P, k0, N->place, slow);
    memset(line, 0, O * v);
    int k = 0; /* step */
    const int resume = shared > 0 && past_known;
    if (resume) {
        keep_or_take(past, 0, base, body, before, late, said, spent, line, n, minutes, O);
        k = shared * 60;
    } else {
    V *zero[] = {w.U, w.Q, w.U0, w.Q0, w.held, w.full, w.mark, w.into, w.out};
    for (size_t q = 0; q < sizeof zero / sizeof *zero; q++) memset(zero[q], 0, n * v);
    memset(w.up, 0, N->up_at[n] * v);
    memset(w.dn, 0, N->dn_at[n] * v);
    memset(w.queue, 0, O * v);
    memset(w.busy, 0, n * sizeof(int32_t));
    memset(w.din, 0, n * sizeof(float));
    memset(w.load, 0, (size_t)n * D * v);
    memset(spent, 0, minutes * v);
    for (int i = 0; i < n; i++) w.age[i] = all(N->none);
    for (int m = 0; m < M; m++) w.din[N->mj[m]] += 1.f;
    memset(w.mix, 0, (size_t)n * D * v);
    memset(w.met, 0, n * sizeof(int32_t));
    memset(w.has, 0, (size_t)n * D);
    }
    for (int per = resume ? shared : 0; per < P; per++) {
        if (shared > 0 && !resume && per == shared) { /* the past is over: keep it for the candidates */
            keep_or_take(past, 1, base, body, before, late, said, spent, line, n, minutes, O);
            break;
        }
        if (per > 0 && per <= known) {
            for (int b = 0; b < L; b++) {
                size_t r = records == 1 ? 0 : (size_t)(k0 + b < records ? k0 + b : records - 1) * (known + 1);
                for (int i = 0; i < n; i++) now[i][b] = seen_[(r + per) * n + N->place[i]];
                for (int o = 0; o < O; o++) wait[o][b] = waiting_[(r + per) * O + o];
            }
            correction(N, &w, now, wait, k);
        }
        if (trace_) memcpy(left, w.Q, n * v);
        for (int i = 0; i < n; i++) {
            V x = most(w.U[i] - w.Q[i], all(1e-6f));
            V slow = N->wave[i] * x / most(N->store[i] - x, all(1e-3f * N->store[i]));
            V sh = shut[i * P + per], op = open[i * P + per];
            w.see[i] = pick(x <= all(N->kc[i]), all(N->free_s[i]), most(slow, all(N->free_s[i])));
            w.cost[i] = w.see[i] + N->follow * advice[i * P + per] + N->avoid * sh;
            w.ca[i] = N->cap[i] * op;
            w.co[i] = least(w.ca[i], N->cap[i] * gate[i * P + per]);
            w.ci[i] = pick(sh > all(0.5f), all(0), w.ca[i]);
        }
        if (policy_) {
            if (N->said && per == from)
                for (int i = 0; i < n; i++) said[i] = all(N->said[i]);
            for (int i = 0; i < n; i++) full[i] = (w.U[i] - w.Q[i]) / N->store[i];
            for (int i = 0; i < n; i++) {
                int a = N->first[i], z = N->first[i + 1];
                V x[POLICY_F], ahead = {0}, slow = (w.see[i] - N->free_s[i]) / 60.f, say[2];
                for (int m = a; m < z; m++) ahead = most(ahead, full[N->mj[m]]);
                x[0] = least(slow, all(10.f));
                x[1] = full[i];
                x[2] = ahead;
                x[3] = (w.Q[i] - before[i]) / (60.f * N->cap[i]);
                x[4] = least(late[i], all(10.f));
                x[5] = said[i];
                x[6] = all(N->free_s[i] / 60.f);
                x[7] = open[i * P + per];
                late[i] = slow;
                before[i] = w.Q[i];
                if (per < from || a == z) continue;
                act(policy, H, x, say);
                if (N->origin[i] >= 0)
                    w.co[i] = least(w.co[i], N->cap[i] * least(most(1.f + say[1], all(0.2f)), all(1.f)));
                else {
                    said[i] = least(most(say[0], all(0)), all(5.f)); /* minutes */
                    w.cost[i] += 60.f * N->follow * said[i];
                }
            }
        }
        onward(N, w.cost, w.C, w.goes);
        targets(N, w.goes, w.to);
        if (N->share < 1) mingle(N, &w, per ? N->share : 1.f); /* everyone chooses at the start */
        if (N->net) {
            split(N, &w);
            correct(N, &w);
            for (int i = 0; i < n; i++) {
                w.co[i] *= w.sends[i];
                w.ca[i] *= w.sends[i];
                w.ci[i] *= w.takes[i];
            }
        }
        if (slow_) memcpy(entered, w.U, n * v);
        for (int block = 0; block < N->blocks; block++) {
            split(N, &w);
            if (N->net)
                for (int i = 0; i < n; i++) {
                    V s = {0};
                    int a = N->first[i], z = N->first[i + 1];
                    for (int m = a; m < z; m++) s += w.beta[m] * w.lean[m];
                    I some = s > all(1e-6f);
                    V inv = 1.f / pick(some, s, all(1.f));
                    for (int m = a; m < z; m++) w.beta[m] = pick(some, w.beta[m] * w.lean[m] * inv, w.beta[m]);
                }
            if (N->net && k % 60 == 48) { /* the learned part looks a minute back */
                memcpy(w.U0, w.U, n * v);
                memcpy(w.Q0, w.Q, n * v);
            }
            for (int i = 0; i < n; i++) {
                w.gone[i] = all(0);
                w.was[i] = w.U[i];
            }
            for (int q = 0; q < N->size[block]; q++, k++) {
                V there = {0};
                for (int i = 0; i < n; i++) {
                    V U = w.U[i], Q = w.Q[i];
                    there += U - Q;
                    V fr = w.free[i] = most(back(w.up + N->up_at[i], N->up_at[i + 1] - N->up_at[i], k, N->tf[i]) - Q, all(0));
                    V can = w.co[i], room = w.ci[i];
                    if (w.busy[i]) {
                        V sl = keep * w.ca[i];
                        can = pick((w.held[i] > all(0.5f)) & (fr > sl), least(sl, can), can);
                        V l0 = limit(N, &w, i, k, 0.f), l1 = limit(N, &w, i, k, 1.f);
                        w.gap[i] = l0 - U;
                        w.grow[i] = l1 - l0;
                        w.wait[i] = pick(w.age[i] < all(N->none / 2), N->ts[i] - w.age[i], all(BIG));
                        room = pick(w.wait[i] <= all(1.f), least(most(l1 - U, all(0)), room), room);
                    }
                    w.send[i] = least(fr, can);
                    w.recv[i] = room;
                }
                for (int o = 0; o < O; o++) {
                    there += w.queue[o];
                    line[o] = most(line[o], w.queue[o]);
                }
                spent[k / 12] += there * (N->step_s / 3600.f);
                for (int c = 0; c < N->J; c++) junction(N, &w, c);
                for (int i = 0; i < n; i++) {
                    V out = N->exits[i] ? w.send[i] : w.out[i], in = w.into[i];
                    int o = N->origin[i];
                    if (o >= 0) {
                        V wait = w.queue[o] + (demands == 1 ? all(arrivals_[k * O + o]) : arrivals[k * O + o]), e = least(wait, w.recv[i]);
                        w.queue[o] = wait - e;
                        in += e;
                    }
                    w.gone[i] += out;
                    w.U[i] += in;
                    w.Q[i] += out;
                    w.up[N->up_at[i] + (k + 1) % (N->up_at[i + 1] - N->up_at[i])] = w.U[i];
                    w.dn[N->dn_at[i] + (k + 1) % (N->dn_at[i + 1] - N->dn_at[i])] = w.Q[i];
                }
            }
            /* destinations after the block: each link a mixed tank */
            for (int i = 0; i < n; i++) {
                int a = N->first[i], z = N->first[i + 1];
                if (N->origin[i] >= 0) { /* what entered goes where its origin's demand goes */
                    const float *od = N->od + (size_t)N->origin[i] * D;
                    V in = w.U[i] - w.was[i];
                    for (int d = 0; d < D; d++)
                        if (od[d] > 0) meet(N, &w, i, d, in * od[d]);
                }
                if (a == z || !any(w.gone[i] > all(0))) continue;
                taking(N, &w, i, w.sum);
                for (int m = a; m < z; m++) w.sum[m] = w.gone[i] * w.beta[m] / most(w.sum[m], all(1e-9f));
                for (int q = 0; q < w.met[i]; q++) {
                    int d = w.seen[i * D + q], m = w.to[i * D + d];
                    V x = w.mix[i * D + d];
                    if (N->share < 1)
                        for (m = a; m < z; m++) meet(N, &w, N->mj[m], d, x * w.turn[(size_t)m * D + d] * w.sum[m]);
                    else if (m >= 0) meet(N, &w, N->mj[m], d, x * w.sum[m]);
                    else if (m == MIXED)
                        for (m = a; m < z; m++) meet(N, &w, N->mj[m], d, (V)((w.goes[i * D + d] == m) & (I)x) * w.sum[m]);
                }
            }
            for (int i = 0; i < n; i++) {
                V *restrict mix = w.mix + i * D, *restrict load = w.load + i * D, s = {0}, on = w.U[i] - w.Q[i];
                Ints seen = w.seen + i * D;
                int met = w.met[i];
                for (int q = 0; q < met; q++) s += load[seen[q]];
                I some = s > all(1e-4f);
                V inv = 1.f / most(s, all(1e-4f));
                for (int q = 0; q < met; q++) {
                    int d = seen[q];
                    V x = mix[d] = pick(some, load[d] * inv, mix[d]);
                    load[d] = x * on;
                }
            }
        }
        if (slow_) /* the slower crossing under a speed limit, which the link model leaves out */
            for (int i = 0; i < n; i++) spent[5 * per + 4] += (w.U[i] - entered[i]) * slow[i * P + per];
        if (trace_)
            for (int b = 0; b < L && k0 + b < count; b++) {
                float *to = trace_ + ((size_t)(k0 + b) * P + per) * 2 * n;
                for (int i = 0; i < n; i++) {
                    to[N->place[i]] = w.U[i][b] - w.Q[i][b];
                    to[n + N->place[i]] = w.Q[i][b] - left[i][b];
                }
            }
    }
    for (int b = 0; b < L && k0 + b < count; b++) {
        for (int t = 0; t < minutes; t++) spent_[(size_t)(k0 + b) * minutes + t] = spent[t][b];
        for (int o = 0; o < O; o++) line_[(size_t)(k0 + b) * O + o] = line[o][b];
        for (int i = 0; i < n; i++) on_[(size_t)(k0 + b) * n + N->place[i]] = w.U[i][b] - w.Q[i][b];
    }
#if defined(__x86_64__)
    _mm_setcsr(mode);
#endif
}
