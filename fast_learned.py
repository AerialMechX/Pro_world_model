"The MPC's learned pass (JEPA encoder, latent rollout, whole-body prober ensemble) as one compiled CPU function."
from __future__ import annotations

import math

import numpy as np
import torch
from numba import njit

SQRT_HALF = np.float32(1 / math.sqrt(2))

@njit(cache=True, fastmath=True, inline="always")
def _erf(a):
    x = min(max(a, np.float32(-4.0)), np.float32(4.0))
    x2 = x * x
    p = x2 * np.float32(-2.72614225801306e-10) + np.float32(2.77068142495902e-08)
    p = x2 * p + np.float32(-2.10102402082508e-06)
    p = x2 * p + np.float32(-5.69250639462346e-05)
    p = x2 * p + np.float32(-7.34990630326855e-04)
    p = x2 * p + np.float32(-2.95459980854025e-03)
    p = x2 * p + np.float32(-1.60960333262415e-02)
    q = x2 * np.float32(-1.45660718464996e-05) + np.float32(-2.13374055278905e-04)
    q = x2 * q + np.float32(-1.68282697438203e-03)
    q = x2 * q + np.float32(-7.37332916720468e-03)
    q = x2 * q + np.float32(-1.42647390514189e-02)
    return x * p / q

@njit(cache=True, fastmath=True, inline="always")
def _tanh(a):
    x = min(max(a, np.float32(-7.90531110763549805)), np.float32(7.90531110763549805))
    x2 = x * x
    p = x2 * np.float32(-2.76076847742355e-16) + np.float32(2.00018790482477e-13)
    p = x2 * p + np.float32(-8.60467152213735e-11)
    p = x2 * p + np.float32(5.12229709037114e-08)
    p = x2 * p + np.float32(1.48572235717979e-05)
    p = x2 * p + np.float32(6.37261928875436e-04)
    p = x2 * p + np.float32(4.89352455891786e-03)
    q = x2 * np.float32(1.19825839466702e-06) + np.float32(1.18534705686654e-04)
    q = x2 * q + np.float32(2.26843463243900e-03)
    q = x2 * q + np.float32(4.89352518554385e-03)
    return x * p / q

@njit(cache=True, fastmath=True, inline="always")
def _gelu(x):
    return np.float32(0.5) * x * (np.float32(1) + _erf(x * SQRT_HALF))

@njit(cache=True, fastmath=True, inline="always")
def _silu(x):
    return x * (np.float32(0.5) + np.float32(0.5) * _tanh(x * np.float32(0.5)))

@njit(cache=True, fastmath=True)
def _dense(x, w, b, out, act):
    """out = act(x @ w + b); w (in, out) contiguous. act: 0 none, 1 GELU, 2 SiLU."""
    n_in, n_out = w.shape
    for o in range(n_out):
        out[o] = b[o]
    for i in range(n_in):
        xi = x[i]
        if xi != 0:
            for o in range(n_out):
                out[o] += w[i, o] * xi
    if act == 1:
        for o in range(n_out):
            out[o] = _gelu(out[o])
    elif act == 2:
        for o in range(n_out):
            out[o] = _silu(out[o])

@njit(cache=True, fastmath=True)
def _layernorm(x, eps):
    n = x.shape[0]
    mean = np.float32(0)
    for i in range(n):
        mean += x[i]
    mean /= n
    var = np.float32(0)
    for i in range(n):
        d = x[i] - mean
        var += d * d
    scale = np.float32(1) / np.float32(math.sqrt(var / n + eps))
    for i in range(n):
        x[i] = (x[i] - mean) * scale

@njit(cache=True, fastmath=True)
def _causal_conv(x, w, b, dilation, out, act, mask):
    """x (T, Cin), w (K, Cin, Cout), out (T, Cout): out[t] = act(b + sum_k x[t - (K-1-k) d] @ w[k]),
    only at the steps t with mask[t] (the steps later layers read; the rest is never used)."""
    T, cin = x.shape
    K, _, cout = w.shape
    for t in range(T):
        if not mask[t]:
            continue
        for o in range(cout):
            out[t, o] = b[o]
        for k in range(K):
            s = t - (K - 1 - k) * dilation
            if s < 0:
                continue
            for i in range(cin):
                xi = x[s, i]
                for o in range(cout):
                    out[t, o] += w[k, i, o] * xi
        if act == 1:
            for o in range(cout):
                out[t, o] = _gelu(out[t, o])

@njit(cache=True, fastmath=True)
def _tcn(x, conv_w, conv_b, dilations, res_w, res_b, has_res, convs_per_block, conv_mask, block_mask, buffers):
    "CausalTCN forward; returns the last step's features (Cout,)."
    T = x.shape[0]
    blocks = len(dilations)
    a, h, r = buffers[0], buffers[1], buffers[2]
    cin = x.shape[1]
    a[:, :cin] = x
    for blk in range(blocks):
        cout = conv_b[blk * convs_per_block].shape[0]
        src = a[:, :cin]
        for c in range(convs_per_block):
            idx = blk * convs_per_block + c
            dst = h[:, :cout] if c % 2 == 0 else r[:, :cout]
            _causal_conv(src, conv_w[idx], conv_b[idx], dilations[blk], dst, 1, conv_mask[idx])
            src = dst

        out = src
        keep = block_mask[blk]
        if has_res[blk]:
            other = r[:, :cout] if convs_per_block % 2 == 1 else h[:, :cout]
            _causal_conv(a[:, :cin], res_w[blk], res_b[blk], 1, other, 0, keep)
            for t in range(T):
                if keep[t]:
                    for o in range(cout):
                        a[t, o] = _gelu(out[t, o] + other[t, o])
        else:
            for t in range(T):
                if keep[t]:
                    for o in range(cout):
                        a[t, o] = _gelu(out[t, o] + a[t, o])
        cin = cout
    return a[T - 1, :cin].copy()

def tcn_masks(T, dilations, kernel, convs_per_block):
    """Steps at which each conv output and each block output feeds the last step's features."""
    conv_mask = np.zeros((len(dilations) * convs_per_block, T), np.bool_)
    block_mask = np.zeros((len(dilations), T), np.bool_)
    need = {T - 1}
    for blk in reversed(range(len(dilations))):
        block_mask[blk, sorted(need)] = True
        out = set(need)
        for c in reversed(range(convs_per_block)):
            conv_mask[blk * convs_per_block + c, sorted(out)] = True
            out = {t - j * dilations[blk] for t in out for j in range(kernel)} - set(range(-10 ** 6, 0))
        need = out | need                     # conv input and the residual
    return conv_mask, block_mask

@njit(cache=True, fastmath=True)
def _rotate(q, v, inverse, out):
    sgn = np.float32(-1) if inverse else np.float32(1)
    x, y, z = sgn * q[1], sgn * q[2], sgn * q[3]
    ux = 2 * (y * v[2] - z * v[1])
    uy = 2 * (z * v[0] - x * v[2])
    uz = 2 * (x * v[1] - y * v[0])
    out[0] = v[0] + q[0] * ux + (y * uz - z * uy)
    out[1] = v[1] + q[0] * uy + (z * ux - x * uz)
    out[2] = v[2] + q[0] * uz + (x * uy - y * ux)

@njit(cache=True, fastmath=True)
def _pass(obs, past, state, plan, previous,
          obs_mean, obs_std, act_mean, act_std,
          s_w, s_b, s_dil, s_rw, s_rb, s_hasres, s_cm, s_bm, a_w, a_b, a_dil, a_rw, a_rb, a_hasres, a_cm, a_bm,
          convs_per_block,
          ctx_w, ctx_b, ctx_act,
          emb_w, emb_b, dl_w, dl_b, dl_act,
          p_w0, p_b0, p_w1, p_b1, p_w2, p_b2, bounds, tau, alpha, wn, zeta,
          joint_lower, joint_upper, rate_delay, joint_delay, dt, mass, eps, buffers):
    T = obs.shape[0]
    H = plan.shape[0]
    D = dl_w[len(dl_w) - 1].shape[1]       # latent size

    xs = np.empty((T, obs.shape[1]), np.float32)
    for t in range(T):
        for i in range(obs.shape[1]):
            xs[t, i] = (obs[t, i] - obs_mean[i]) / obs_std[i]
    xa = np.empty((T, past.shape[1]), np.float32)
    for t in range(T):
        for i in range(past.shape[1]):
            xa[t, i] = (past[t, i] - act_mean[i]) / act_std[i]
    fs = _tcn(xs, s_w, s_b, s_dil, s_rw, s_rb, s_hasres, convs_per_block, s_cm, s_bm, buffers)
    fa = _tcn(xa, a_w, a_b, a_dil, a_rw, a_rb, a_hasres, convs_per_block, a_cm, a_bm, buffers)
    h = np.empty(fs.shape[0] + fa.shape[0], np.float32)
    h[:fs.shape[0]] = fs
    h[fs.shape[0]:] = fa
    for layer in range(len(ctx_w)):
        nxt = np.empty(ctx_w[layer].shape[1], np.float32)
        _dense(h, ctx_w[layer], ctx_b[layer], nxt, ctx_act[layer])
        h = nxt
    z = h
    _layernorm(z, eps)

    A = act_mean.shape[0]
    na = np.empty((H, A), np.float32)
    for k in range(H):
        for i in range(A):
            v = plan[k, i] if i < 6 else np.float32(-1)
            na[k, i] = (v - act_mean[i]) / act_std[i]
    E = emb_w.shape[1]
    future = np.empty((H, D), np.float32)
    e = np.empty(E, np.float32)
    inp = np.empty(D + E, np.float32)
    for k in range(H):
        _dense(na[k], emb_w, emb_b, e, 1)
        inp[:D] = z
        inp[D:] = e
        hh = inp
        for layer in range(len(dl_w)):
            nxt = np.empty(dl_w[layer].shape[1], np.float32)
            _dense(hh, dl_w[layer], dl_b[layer], nxt, dl_act[layer])
            hh = nxt
        for i in range(D):
            z[i] = z[i] + hh[i]
        _layernorm(z, eps)
        future[k] = z

    M, n_in, hidden = p_w0.shape
    NC = p_w2.shape[2]

    F13 = 13
    pre = np.empty((M, H, hidden), np.float32)
    for m in range(M):
        for k in range(H):
            for o in range(hidden):
                pre[m, k, o] = p_b0[m, o]
            for i in range(D):
                xi = future[k, i]
                for o in range(hidden):
                    pre[m, k, o] += p_w0[m, i, o] * xi
            for i in range(6):
                xi = na[k, i]
                for o in range(hidden):
                    pre[m, k, o] += p_w0[m, D + F13 + i, o] * xi
            xi = np.float32(k / H)
            for o in range(hidden):
                pre[m, k, o] += p_w0[m, D + F13 + 6, o] * xi
    used = np.zeros((H, NC), np.float32)
    states = np.zeros((H, 18), np.float32)
    feat = np.empty(F13, np.float32)
    h1 = np.empty(hidden, np.float32)
    h2 = np.empty(hidden, np.float32)
    c = np.empty(NC, np.float32)
    bv = np.empty(3, np.float32)
    acc = np.empty(3, np.float32)
    f = np.empty(3, np.float32)
    inv_m = np.float32(1.0 / M)
    mid = np.empty(4, np.float32)
    for m in range(M):
        p = state[0:3].copy()
        v = state[3:6].copy()
        q = state[6:10].copy()
        w = state[10:13].copy()
        j = state[13:15].copy()
        jd = state[15:17].copy()
        thrust = state[17]
        j0 = state[13:15].copy()
        for k in range(H):

            _rotate(q, v, True, bv)
            feat[0] = math.sin(j[0]); feat[1] = math.sin(j[1])
            feat[2] = math.cos(j[0]); feat[3] = math.cos(j[1])
            feat[4] = jd[0] / 2; feat[5] = jd[1] / 2
            feat[6] = w[0]; feat[7] = w[1]; feat[8] = w[2]
            feat[9] = bv[0] / 2; feat[10] = bv[1] / 2; feat[11] = bv[2] / 2
            feat[12] = thrust / np.float32(30.)
            for o in range(hidden):
                h1[o] = pre[m, k, o]
            for i in range(F13):
                xi = feat[i]
                for o in range(hidden):
                    h1[o] += p_w0[m, D + i, o] * xi
            for o in range(hidden):
                h1[o] = _silu(h1[o])
            _dense(h1, p_w1[m], p_b1[m], h2, 2)
            _dense(h2, p_w2[m], p_b2[m], c, 0)
            for i in range(NC):
                c[i] = _tanh(c[i]) * bounds[i]
                used[k, i] += c[i] * inv_m

            if k < rate_delay:
                rc0, rc1, rc2, rc3 = previous[0], previous[1], previous[2], previous[3]
            else:
                rc0, rc1, rc2, rc3 = plan[k - rate_delay, 0], plan[k - rate_delay, 1], plan[k - rate_delay, 2], plan[k - rate_delay, 3]
            if k < joint_delay:
                jc0, jc1 = previous[4], previous[5]
            else:
                jc0, jc1 = plan[k - joint_delay, 4], plan[k - joint_delay, 5]
            qdd0 = wn[m, 0] ** 2 * (jc0 - j[0]) - 2 * zeta[m, 0] * wn[m, 0] * jd[0] + c[27]
            qdd1 = wn[m, 1] ** 2 * (jc1 - j[1]) - 2 * zeta[m, 1] * wn[m, 1] * jd[1] + c[28]
            nj0 = min(max(j[0] + (jd[0] + qdd0 * dt) * dt, joint_lower[0]), joint_upper[0])
            nj1 = min(max(j[1] + (jd[1] + qdd1 * dt) * dt, joint_lower[1]), joint_upper[1])
            njd0 = (nj0 - j[0]) / dt
            njd1 = (nj1 - j[1]) / dt
            e0, e1, e2 = rc0 - w[0], rc1 - w[1], rc2 - w[2]
            dj0, dj1 = j[0] - j0[0], j[1] - j0[1]

            nw0 = w[0] + (e0 / tau[m, 0] + c[0] * e0 + c[3] * qdd0 + c[4] * qdd1 + c[9] * dj0 + c[10] * dj1 + c[15]) * dt
            nw1 = w[1] + (e1 / tau[m, 1] + c[1] * e1 + c[5] * qdd0 + c[6] * qdd1 + c[11] * dj0 + c[12] * dj1 + c[16]) * dt
            nw2 = w[2] + (e2 / tau[m, 2] + c[2] * e2 + c[7] * qdd0 + c[8] * qdd1 + c[13] * dj0 + c[14] * dj1 + c[17]) * dt
            nthrust = thrust + (rc3 - thrust) * alpha[m]
            f[0] = c[18] * qdd0 + c[19] * qdd1 + c[24]
            f[1] = c[20] * qdd0 + c[21] * qdd1 + c[25]
            f[2] = (1 + c[29]) * nthrust / mass + c[22] * qdd0 + c[23] * qdd1 + c[26]

            hx = (w[0] + nw0) * np.float32(0.5) * (dt * np.float32(0.5))
            hy = (w[1] + nw1) * np.float32(0.5) * (dt * np.float32(0.5))
            hz = (w[2] + nw2) * np.float32(0.5) * (dt * np.float32(0.5))
            ang = math.sqrt(hx * hx + hy * hy + hz * hz)
            sinc = math.sin(ang) / ang if ang > 1e-12 else np.float32(1)
            dw, dx, dy, dz = math.cos(ang), hx * sinc, hy * sinc, hz * sinc
            rw = q[0] * dw - (q[1] * dx + q[2] * dy + q[3] * dz)
            rx = q[0] * dx + dw * q[1] + (q[2] * dz - q[3] * dy)
            ry = q[0] * dy + dw * q[2] + (q[3] * dx - q[1] * dz)
            rz = q[0] * dz + dw * q[3] + (q[1] * dy - q[2] * dx)
            nrm = max(math.sqrt(rw * rw + rx * rx + ry * ry + rz * rz), 1e-8)
            nq0, nq1, nq2, nq3 = rw / nrm, rx / nrm, ry / nrm, rz / nrm
            m0, m1, m2, m3 = q[0] + nq0, q[1] + nq1, q[2] + nq2, q[3] + nq3
            nrm = max(math.sqrt(m0 * m0 + m1 * m1 + m2 * m2 + m3 * m3), 1e-8)
            mid[0], mid[1], mid[2], mid[3] = m0 / nrm, m1 / nrm, m2 / nrm, m3 / nrm
            _rotate(mid, f, False, acc)
            acc[2] -= np.float32(9.81)
            for i in range(3):
                p[i] = p[i] + v[i] * dt + np.float32(0.5) * acc[i] * dt * dt
                v[i] = v[i] + acc[i] * dt
            q[0], q[1], q[2], q[3] = nq0, nq1, nq2, nq3
            w[0], w[1], w[2] = nw0, nw1, nw2
            j[0], j[1] = nj0, nj1
            jd[0], jd[1] = njd0, njd1
            thrust = nthrust
            for i in range(3):
                states[k, i] += p[i] * inv_m
                states[k, 3 + i] += v[i] * inv_m
                states[k, 10 + i] += w[i] * inv_m
            for i in range(4):
                states[k, 6 + i] += q[i] * inv_m
            for i in range(2):
                states[k, 13 + i] += j[i] * inv_m
                states[k, 15 + i] += jd[i] * inv_m
            states[k, 17] += thrust * inv_m
    return used, states

def _f32(t):
    return np.ascontiguousarray(t.detach().cpu().numpy(), dtype=np.float32)

def _activation_codes(seq):
    """Linear layers of an nn.Sequential MLP with the activation that follows each (0 none, 1 GELU, 2 SiLU)."""
    layers = list(seq)
    weights, biases, acts = [], [], []
    for i, layer in enumerate(layers):
        if isinstance(layer, torch.nn.Linear):
            nxt = layers[i + 1] if i + 1 < len(layers) else None
            code = 1 if isinstance(nxt, torch.nn.GELU) else 2 if isinstance(nxt, torch.nn.SiLU) else 0
            if isinstance(nxt, torch.nn.GELU) and nxt.approximate != "none":
                raise ValueError("tanh-approximate GELU not supported")
            weights.append(_f32(layer.weight.T))
            biases.append(_f32(layer.bias))
            acts.append(code)
    return weights, biases, np.array(acts, np.int64)

def _tcn_arrays(tcn):
    from numba.typed import List
    conv_w, conv_b, dil, res_w, res_b, has_res = List(), List(), [], List(), List(), []
    convs = None
    for block in tcn.blocks:
        cps = [m for m in block.net if m.__class__.__name__ == "CausalConv1d"]
        convs = len(cps)
        dil.append(cps[0].conv.dilation[0])
        for cp in cps:
            if cp.conv.dilation[0] != dil[-1]:
                raise ValueError("one dilation per block expected")
            conv_w.append(_f32(cp.conv.weight.permute(2, 1, 0)))         # (K, Cin, Cout)
            conv_b.append(_f32(cp.conv.bias))
        if isinstance(block.residual, torch.nn.Conv1d):
            res_w.append(_f32(block.residual.weight.permute(2, 1, 0)))
            res_b.append(_f32(block.residual.bias))
            has_res.append(True)
        else:
            cout = conv_b[-1].shape[0]
            res_w.append(np.zeros((1, 1, cout), np.float32))
            res_b.append(np.zeros(cout, np.float32))
            has_res.append(False)
    kernel = tcn.blocks[0].net[0].conv.kernel_size[0]
    return conv_w, conv_b, np.array(dil, np.int64), res_w, res_b, np.array(has_res), convs, kernel

class FastLearnedPass:
    def __init__(self, world, prober, horizon: int):
        from numba.typed import List
        model = world.model
        enc, pred = model.encoder, model.predictor
        if pred.kind != "residual_mlp":
            raise ValueError("FastLearnedPass supports the residual_mlp predictor only")
        for norm in (enc.output_norm, pred.output_norm):
            if not isinstance(norm, torch.nn.LayerNorm) or norm.elementwise_affine:
                raise ValueError("parameter-free LayerNorm expected on latents")
        self.eps = np.float32(enc.output_norm.eps)
        st, at = _tcn_arrays(enc.state_tcn), _tcn_arrays(enc.action_tcn)
        if st[6] != at[6]:
            raise ValueError("state and action TCN must use the same convs_per_block")
        self.horizon, self.history = int(horizon), int(world.history)
        cw, cb, ca = _activation_codes(enc.context_mlp)
        dw, db, da = _activation_codes(pred.delta)
        emb = pred.action_embedding
        if not isinstance(emb[1], torch.nn.GELU):
            raise ValueError("GELU action embedding expected")
        stats = world.stats
        cmax = max(max(b.shape[0] for b in st[1]), max(b.shape[0] for b in at[1]), len(world.names), 7)
        buffers = np.zeros((3, self.history, cmax), np.float32)
        to_list = lambda xs: List(xs)
        pr = prober
        self.args = (
            _f32(stats["observation_mean"]), _f32(stats["observation_std"]),
            _f32(stats["action_mean"]), _f32(stats["action_std"]),
            *st[:6], *tcn_masks(self.history, list(st[2]), st[7], st[6]),
            *at[:6], *tcn_masks(self.history, list(at[2]), at[7], at[6]), int(st[6]),
            to_list(cw), to_list(cb), ca,
            _f32(emb[0].weight.T), _f32(emb[0].bias), to_list(dw), to_list(db), da,
            _f32(pr.net[0].weight), _f32(pr.net[0].bias[:, 0]), _f32(pr.net[2].weight), _f32(pr.net[2].bias[:, 0]),
            _f32(pr.net[4].weight), _f32(pr.net[4].bias[:, 0]), _f32(pr.bounds),
            _f32(torch.exp(pr.log_rate_tau)), _f32((1 - torch.exp(-pr.dt / torch.exp(pr.log_thrust_tau)))[:, 0]),
            _f32(torch.exp(pr.log_joint_frequency)), _f32(torch.exp(pr.log_joint_damping)),
            _f32(pr.joint_lower), _f32(pr.joint_upper), int(pr.delay), int(pr.joint_delay),
            np.float32(pr.dt), np.float32(pr.mass), self.eps, buffers)
        if not pr.use_latent:
            raise ValueError("use_latent False is not supported")

    def __call__(self, observations, past_actions, state, plan, previous):
        f = lambda x: np.ascontiguousarray(np.asarray(x, dtype=np.float32))
        return _pass(f(observations), f(past_actions), f(state), f(plan), f(previous), *self.args)
