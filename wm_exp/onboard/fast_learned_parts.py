"""Compiled (numba) learned pass for the world models with the **part encoder** (split, per-part predictor, hybrid).

The base ``fast_learned.py`` runs the MPC's learned pass (encoder, 40-step latent rollout, whole-body prober ensemble)
as compiled CPU code, but only for the TCN encoder. This file adds the part encoder (per-part TCNs, part / time /
payload tokens, attention layers, split or pooled readout) and reuses everything else:

* the numba kernels (``_dense``, ``_layernorm``, ``_gelu``, ``_silu``, ``_tanh``, ``_rotate``) and weight packers
  (``_tcn_arrays``, ``_activation_codes``) are **imported** from ``fast_learned`` (not changed);
* ``_rollout_prober`` below is a **copy** of the second half of ``fast_learned._pass`` (latent rollout + prober
  ensemble + nominal dynamics), with the latent given instead of computed; keep it in step with ``_pass``.

Encoders: ``model/split_encoder.py`` ``PartEncoder`` (split readout, equal or uneven ``group_dims``, or pooled) and
``model/hybrid.py`` ``HybridEncoder`` (global TCN slice through the ``_tcn`` kernels + part blocks).
Predictors: ``residual_mlp`` and ``model/per_part_predictor.py`` ``parts_mlp`` (``_parts_future``).

``FastLearnedDispatch(world, prober, horizon)`` returns the base ``FastLearnedPass`` for TCN models and
``FastPartsPass`` for part-encoder models; ``onboard/wm_planner.py`` installs it as ``fast_learned.FastLearnedPass``
(used when the flight config has ``learned_backend: numba``). Inference only; the same maths as the torch model.
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit
from numba.typed import List

import fast_learned as pro_fast   # base repository module (must be on sys.path)
from fast_learned import (_activation_codes, _causal_conv, _dense, _f32, _gelu, _layernorm, _rotate, _silu, _tanh,
                          _tcn, _tcn_arrays, tcn_masks)

_PRO_PASS = pro_fast.FastLearnedPass   # the original, kept before the wrapper installs FastLearnedDispatch


# ----------------------------------------------------------------------------------------------- part encoder kernels
@njit(cache=True, fastmath=True)
def _tcn_rows(x, conv_w, conv_b, dilations, res_w, res_b, has_res, convs_per_block, conv_mask, block_mask, buffers,
              rows, out):
    """CausalTCN forward (as ``_tcn``), writing the features of the steps ``rows`` into ``out`` (len(rows), Cout)
    instead of only the last step (the part encoder's time tokens read several steps)."""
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
        keep = block_mask[blk]
        if has_res[blk]:
            other = r[:, :cout] if convs_per_block % 2 == 1 else h[:, :cout]
            _causal_conv(a[:, :cin], res_w[blk], res_b[blk], 1, other, 0, keep)
            for t in range(T):
                if keep[t]:
                    for o in range(cout):
                        a[t, o] = _gelu(src[t, o] + other[t, o])
        else:
            for t in range(T):
                if keep[t]:
                    for o in range(cout):
                        a[t, o] = _gelu(src[t, o] + a[t, o])
        cin = cout
    for m in range(rows.shape[0]):
        for o in range(cin):
            out[m, o] = a[rows[m], o]


def tcn_masks_at(T, dilations, kernel, convs_per_block, rows):
    """``tcn_masks`` for several output steps: which steps each conv / block must compute."""
    conv_mask = np.zeros((len(dilations) * convs_per_block, T), np.bool_)
    block_mask = np.zeros((len(dilations), T), np.bool_)
    need = set(int(r) for r in rows)
    for blk in reversed(range(len(dilations))):
        block_mask[blk, sorted(need)] = True
        out = set(need)
        for c in reversed(range(convs_per_block)):
            conv_mask[blk * convs_per_block + c, sorted(out)] = True
            out = {t - j * dilations[blk] for t in out for j in range(kernel)} - set(range(-10 ** 6, 0))
        need = out | need
    return conv_mask, block_mask


@njit(cache=True, fastmath=True)
def _layernorm_affine(x, w, b, eps, out):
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
        out[i] = (x[i] - mean) * scale * w[i] + b[i]


@njit(cache=True, fastmath=True)
def _tokens_to_latent(feats, proj_w, proj_b, tok_part, tok_time, part_emb, time_emb, payload,
                      n1w, n1b, n2w, n2b, in_w, in_b, out_w, out_b, m0w, m0b, m2w, m2b, masked, block,
                      heads, fw, fb, eps_tok, split, skip, ro_w, ro_b, group_tok, group_len, eps_lat, pooled_w,
                      pooled_b, pooled_act, z):
    """Part features -> tokens -> attention layers -> readout. feats (P*M, F) newest-first per part (row p*M + m),
    projected per part; tokens = projection + part embedding + time embedding, then the payload tokens.
    skip (readout_skip): each readout also gets the part's newest projected feature from before
    the embeddings and attention (split: group g's own part g, row g*M; pooled: all parts, after the payload)."""
    PM = feats.shape[0]
    dim = part_emb.shape[1]
    NP = payload.shape[0]
    N = PM + NP
    tok = np.empty((N, dim), np.float32)
    raw = np.empty((PM, dim), np.float32)
    for t in range(PM):
        p = tok_part[t]
        _dense(feats[t], proj_w[p], proj_b[p], tok[t], 0)
        for d in range(dim):
            raw[t, d] = tok[t, d]
        for d in range(dim):
            tok[t, d] += part_emb[p, d] + time_emb[tok_time[t], d]
    for k in range(NP):
        for d in range(dim):
            tok[PM + k, d] = payload[k, d]
    L = len(in_w)
    hd = dim // heads
    scale = np.float32(1.0 / math.sqrt(hd))
    y = np.empty((N, dim), np.float32)
    qkv = np.empty((N, 3 * dim), np.float32)
    att = np.empty((N, dim), np.float32)
    tmp = np.empty(dim, np.float32)
    s = np.empty(N, np.float32)
    for l in range(L):
        for t in range(N):
            _layernorm_affine(tok[t], n1w[l], n1b[l], eps_tok, y[t])
            _dense(y[t], in_w[l], in_b[l], qkv[t], 0)
        for hh in range(heads):
            q0, k0, v0 = hh * hd, dim + hh * hd, 2 * dim + hh * hd
            for i in range(N):
                mx = np.float32(-3.0e38)
                for j in range(N):
                    if masked[l] and block[i, j]:
                        s[j] = np.float32(-3.0e38)
                        continue
                    acc = np.float32(0)
                    for d in range(hd):
                        acc += qkv[i, q0 + d] * qkv[j, k0 + d]
                    s[j] = acc * scale
                    if s[j] > mx:
                        mx = s[j]
                tot = np.float32(0)
                for j in range(N):
                    if masked[l] and block[i, j]:
                        s[j] = np.float32(0)
                    else:
                        s[j] = math.exp(s[j] - mx)
                        tot += s[j]
                for d in range(hd):
                    acc = np.float32(0)
                    for j in range(N):
                        acc += s[j] * qkv[j, v0 + d]
                    att[i, hh * hd + d] = acc / tot
        for t in range(N):
            _dense(att[t], out_w[l], out_b[l], tmp, 0)
            for d in range(dim):
                tok[t, d] += tmp[d]
        hid = np.empty(m0w[l].shape[1], np.float32)
        for t in range(N):
            _layernorm_affine(tok[t], n2w[l], n2b[l], eps_tok, y[t])
            _dense(y[t], m0w[l], m0b[l], hid, 1)
            _dense(hid, m2w[l], m2b[l], tmp, 0)
            for d in range(dim):
                tok[t, d] += tmp[d]
    for t in range(N):
        _layernorm_affine(tok[t], fw, fb, eps_tok, y[t])
    if split:
        G = group_len.shape[0]
        start = 0
        for g in range(G):
            gd = ro_w[g].shape[1]           # group size (uneven with model.encoder.group_dims)
            n_in = group_len[g] * dim
            inp = np.empty(n_in + (dim if skip else 0), np.float32)
            for u in range(group_len[g]):
                for d in range(dim):
                    inp[u * dim + d] = y[group_tok[g, u], d]
            if skip:
                M = PM // part_emb.shape[0]   # time tokens per part; group g is part g
                for d in range(dim):
                    inp[n_in + d] = raw[g * M, d]
            out = np.empty(gd, np.float32)
            _dense(inp, ro_w[g], ro_b[g], out, 0)
            _layernorm(out, eps_lat)
            z[start:start + gd] = out
            start += gd
    else:   # pooled: newest token of every part, then the payload tokens -> MLP -> LayerNorm
        P = group_len.shape[0]
        inp = np.empty((P + NP + (P if skip else 0)) * dim, np.float32)
        for u in range(P):
            for d in range(dim):
                inp[u * dim + d] = y[group_tok[u, 0], d]
        for k in range(NP):
            for d in range(dim):
                inp[(P + k) * dim + d] = y[PM + k, d]
        if skip:
            for u in range(P):
                for d in range(dim):
                    inp[(P + NP + u) * dim + d] = raw[group_tok[u, 0], d]
        h = inp
        for layer in range(len(pooled_w)):
            nxt = np.empty(pooled_w[layer].shape[1], np.float32)
            _dense(h, pooled_w[layer], pooled_b[layer], nxt, pooled_act[layer])
            h = nxt
        _layernorm(h, eps_lat)
        z[:] = h


# --------------------------------------------- rollout + prober: copy of the second half of fast_learned._pass
@njit(cache=True, fastmath=True)
def _global_latent(xs, xa, s_w, s_b, s_dil, s_rw, s_rb, s_hasres, s_cm, s_bm, a_w, a_b, a_dil, a_rw, a_rb, a_hasres,
                   a_cm, a_bm, convs_per_block, ctx_w, ctx_b, ctx_act, eps, buffers):
    """The default TCN encoder on normalized inputs (hybrid encoder's global slice): the encoder half of fast_learned._pass."""
    fs = _tcn(xs, s_w, s_b, s_dil, s_rw, s_rb, s_hasres, convs_per_block, s_cm, s_bm, buffers)
    fa = _tcn(xa, a_w, a_b, a_dil, a_rw, a_rb, a_hasres, convs_per_block, a_cm, a_bm, buffers)
    h = np.empty(fs.shape[0] + fa.shape[0], np.float32)
    h[:fs.shape[0]] = fs
    h[fs.shape[0]:] = fa
    for layer in range(len(ctx_w)):
        nxt = np.empty(ctx_w[layer].shape[1], np.float32)
        _dense(h, ctx_w[layer], ctx_b[layer], nxt, ctx_act[layer])
        h = nxt
    _layernorm(h, eps)
    return h


@njit(cache=True, fastmath=True)
def _plan_actions(plan, act_mean, act_std):
    """Normalized 7-channel actions (H, A) of the plan, gripper command -1 (as fast_learned._pass)."""
    H = plan.shape[0]
    A = act_mean.shape[0]
    na = np.empty((H, A), np.float32)
    for k in range(H):
        for i in range(A):
            v = plan[k, i] if i < 6 else np.float32(-1)
            na[k, i] = (v - act_mean[i]) / act_std[i]
    return na


@njit(cache=True, fastmath=True)
def _rollout_prober(z, state, plan, previous, act_mean, act_std,
                    emb_w, emb_b, dl_w, dl_b, dl_act,
                    p_w0, p_b0, p_w1, p_b1, p_w2, p_b2, bounds, tau, alpha, wn, zeta,
                    joint_lower, joint_upper, rate_delay, joint_delay, dt, mass, eps):
    """residual_mlp predictor: the base rollout, then the prober."""
    na = _plan_actions(plan, act_mean, act_std)
    future = _residual_future(z, na, emb_w, emb_b, dl_w, dl_b, dl_act, eps)
    return _prober_pass(future, na, state, plan, previous, p_w0, p_b0, p_w1, p_b1, p_w2, p_b2, bounds, tau, alpha,
                        wn, zeta, joint_lower, joint_upper, rate_delay, joint_delay, dt, mass)


@njit(cache=True, fastmath=True)
def _residual_future(z, na, emb_w, emb_b, dl_w, dl_b, dl_act, eps):
    """Residual-MLP latent rollout: z <- LN(z + delta([z, e(a)])), H steps -> (H, D). Changes z in place."""
    H = na.shape[0]
    D = dl_w[len(dl_w) - 1].shape[1]       # latent size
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
    return future


@njit(cache=True, fastmath=True)
def _parts_future(z, na, mask, aw, ab, code, msg_w, msg_b, msg_act, node_w, node_b, block_norm, eps):
    """``parts_mlp`` rollout (predictor.py PartsStep + _BlockNorm), H steps -> (H, P*d). Changes z in place.

    Per step and block k: e_k = GELU((a ⊙ mask_k) W_k + b_k); m_k = mean_{j != k} phi([z_j, c_j, z_k, c_k]);
    z_k <- LN_k(z_k + f_k([z_k, e_k, m_k])) with f_k the k-th member of the batched node MLP (GELU between layers)."""
    H, A = na.shape
    P, _, E = aw.shape
    C = code.shape[1]
    D = z.shape[0]
    d = D // P
    Mdim = msg_w[len(msg_w) - 1].shape[1]
    future = np.empty((H, D), np.float32)
    emb = np.empty((P, E), np.float32)
    msg = np.empty((P, Mdim), np.float32)
    pair = np.empty(2 * (d + C), np.float32)
    nin = d + E + Mdim
    inp = np.empty(nin, np.float32)
    new = np.empty(D, np.float32)
    for k in range(H):
        for b in range(P):                                   # own command embeddings
            for o in range(E):
                acc = ab[b, 0, o]
                for i in range(A):
                    acc += na[k, i] * mask[b, i] * aw[b, i, o]
                emb[b, o] = _gelu(acc)
        for r in range(P):                                   # messages to receiver r
            for o in range(Mdim):
                msg[r, o] = 0.0
            for s_ in range(P):
                if s_ == r:
                    continue
                pair[:d] = z[s_ * d:(s_ + 1) * d]
                pair[d:d + C] = code[s_]
                pair[d + C:2 * d + C] = z[r * d:(r + 1) * d]
                pair[2 * d + C:] = code[r]
                hh = pair
                for layer in range(len(msg_w)):
                    nxt = np.empty(msg_w[layer].shape[1], np.float32)
                    _dense(hh, msg_w[layer], msg_b[layer], nxt, msg_act[layer])
                    hh = nxt
                for o in range(Mdim):
                    msg[r, o] += hh[o]
            for o in range(Mdim):
                msg[r, o] /= np.float32(P - 1)
        for b in range(P):                                   # per-part node MLPs
            inp[:d] = z[b * d:(b + 1) * d]
            inp[d:d + E] = emb[b]
            inp[d + E:] = msg[b]
            hh = inp
            last = len(node_w) - 1
            for layer in range(len(node_w)):
                nxt = np.empty(node_w[layer].shape[2], np.float32)
                _dense(hh, node_w[layer][b], node_b[layer][b, 0], nxt, 1 if layer < last else 0)
                hh = nxt
            for i in range(d):
                new[b * d + i] = z[b * d + i] + hh[i]
        if block_norm:
            for b in range(P):
                blk = new[b * d:(b + 1) * d].copy()
                _layernorm(blk, eps)
                new[b * d:(b + 1) * d] = blk
        z[:] = new
        future[k] = z
    return future


@njit(cache=True, fastmath=True)
def _prober_pass(future, na, state, plan, previous, p_w0, p_b0, p_w1, p_b1, p_w2, p_b2, bounds, tau, alpha, wn,
                 zeta, joint_lower, joint_upper, rate_delay, joint_delay, dt, mass):
    """Whole-body prober ensemble + nominal dynamics on predicted latents (H, D) -> (used, states)."""
    H, D = future.shape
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


# ------------------------------------------------------------------------------------------------------ python side
class FastPartsPass:
    """Same interface as ``fast_learned.FastLearnedPass``: ``(observations, past_actions, state, plan, previous) ->
    (used (H, 30), states (H, 18))``, for a world model whose encoder is ``model/split_encoder.py`` ``PartEncoder``."""

    def __init__(self, world, prober, horizon: int):
        import torch
        model = world.model
        enc, pred = model.encoder, model.predictor
        self.global_args = None
        if type(enc).__name__ == "HybridEncoder":   # global TCN slice (base kernels) + the part encoder below
            g = enc.global_encoder
            if g.branch_norms is not None or g.image_cnn is not None or g.state_tcn is None:
                raise ValueError("hybrid global encoder: branch norms / images / no state TCN not supported")
            st, at = _tcn_arrays(g.state_tcn), _tcn_arrays(g.action_tcn)
            if st[6] != at[6]:
                raise ValueError("state and action TCN must use the same convs_per_block")
            cw, cb, ca = _activation_codes(g.context_mlp)
            T_ = int(world.history)
            gmax = max(max(b.shape[0] for b in st[1]), max(b.shape[0] for b in at[1]), len(world.names), 7)
            self.global_args = (*st[:6], *tcn_masks(T_, list(st[2]), st[7], st[6]),
                                *at[:6], *tcn_masks(T_, list(at[2]), at[7], at[6]), int(st[6]),
                                List(cw), List(cb), ca, np.float32(g.output_norm.eps),
                                np.zeros((3, T_, gmax), np.float32))
            self.global_dim = int(enc.global_dim)
            enc = enc.part_encoder
        if pred.kind not in ("residual_mlp", "parts_mlp"):
            raise ValueError("FastPartsPass supports the residual_mlp and parts_mlp predictors only")
        if pred.kind == "residual_mlp" and (not isinstance(pred.output_norm, torch.nn.LayerNorm)
                                            or pred.output_norm.elementwise_affine):
            raise ValueError("parameter-free LayerNorm expected on predicted latents")
        self.history, self.horizon = int(world.history), int(horizon)
        T, M, S = self.history, enc.time_tokens, enc.stride
        rows = np.array(sorted({T - 1 - m * S for m in range(M)}), np.int64)
        self.rows = rows
        order = {int(r): i for i, r in enumerate(rows)}            # row in the per-part feature block
        self.pick = np.array([order[T - 1 - m * S] for m in range(M)], np.int64)   # newest first
        stats = world.stats
        self.obs_mean, self.obs_std = _f32(stats["observation_mean"]), _f32(stats["observation_std"])
        self.act_mean, self.act_std = _f32(stats["action_mean"]), _f32(stats["action_std"])
        self.parts = []
        cmax = 1
        for name in enc.names:
            arrays = _tcn_arrays(enc.tcns[name])
            conv_mask, block_mask = tcn_masks_at(T, list(arrays[2]), arrays[7], arrays[6], rows)
            obs_idx = getattr(enc, f"obs_{name}").cpu().numpy().astype(np.int64)
            act_idx = getattr(enc, f"act_{name}").cpu().numpy().astype(np.int64)
            cmax = max(cmax, len(obs_idx) + len(act_idx), *(b.shape[0] for b in arrays[1]))
            self.parts.append((obs_idx, act_idx, arrays[:6], int(arrays[6]), conv_mask, block_mask,
                               enc.tcns[name].output_dim))
        self.buffers = np.zeros((3, T, cmax), np.float32)
        P = len(enc.names)
        self.feat_dim = max(p[6] for p in self.parts)
        if any(p[6] != self.feat_dim for p in self.parts):
            raise ValueError("all part TCNs must have the same output width")
        L = List
        layers = list(enc.layers)
        mask_mode = enc.mask_mode
        masked = np.array([mask_mode == "chain" or (mask_mode == "alternate" and i % 2 == 0) for i in range(len(layers))])
        if mask_mode not in ("alternate", "chain", "full"):
            raise ValueError(f"mask {mask_mode} not supported")
        heads = layers[0].attention.num_heads
        dim = enc.part_embedding.shape[1]
        groups = enc.groups if enc.readout_mode == "split" else [(n, [p * M]) for p, n in enumerate(enc.names)]
        glen = np.array([len(t) for _, t in groups], np.int64)
        gtok = np.zeros((len(groups), int(glen.max())), np.int64)
        for g, (_, toks) in enumerate(groups):
            gtok[g, :len(toks)] = toks
        if enc.readout_mode == "split":
            ro_w = L([_f32(h.weight.T) for h in enc.readout]); ro_b = L([_f32(h.bias) for h in enc.readout])
            pw, pb, pa = L([np.zeros((1, 1), np.float32)]), L([np.zeros(1, np.float32)]), np.zeros(1, np.int64)
            eps_lat = np.float32(enc.group_norm.eps)
        else:
            ro_w, ro_b = L([np.zeros((1, 1), np.float32)]), L([np.zeros(1, np.float32)])
            w_, b_, a_ = _activation_codes(enc.readout)
            pw, pb, pa = L(w_), L(b_), a_
            eps_lat = np.float32(enc.output_norm.eps)
        payload = _f32(enc.payload) if enc.payload is not None else np.zeros((0, dim), np.float32)
        self.enc_args = (
            L([_f32(enc.project[n].weight.T) for n in enc.names]), L([_f32(enc.project[n].bias) for n in enc.names]),
            np.repeat(np.arange(P), M).astype(np.int64), np.tile(np.arange(M), P).astype(np.int64),
            _f32(enc.part_embedding), _f32(enc.time_embedding), payload,
            L([_f32(x.norm1.weight) for x in layers]), L([_f32(x.norm1.bias) for x in layers]),
            L([_f32(x.norm2.weight) for x in layers]), L([_f32(x.norm2.bias) for x in layers]),
            L([_f32(x.attention.in_proj_weight.T) for x in layers]), L([_f32(x.attention.in_proj_bias) for x in layers]),
            L([_f32(x.attention.out_proj.weight.T) for x in layers]), L([_f32(x.attention.out_proj.bias) for x in layers]),
            L([_f32(x.mlp[0].weight.T) for x in layers]), L([_f32(x.mlp[0].bias) for x in layers]),
            L([_f32(x.mlp[2].weight.T) for x in layers]), L([_f32(x.mlp[2].bias) for x in layers]),
            masked, enc.chain_mask.cpu().numpy().astype(np.bool_), int(heads),
            _f32(enc.final_norm.weight), _f32(enc.final_norm.bias), np.float32(layers[0].norm1.eps),
            enc.readout_mode == "split", bool(enc.readout_skip), ro_w, ro_b, gtok, glen, eps_lat, pw, pb, pa)
        self.latent_dim = int(model.latent_dim)
        self.part_dim = self.latent_dim - (self.global_dim if self.global_args is not None else 0)
        self.kind = pred.kind
        if pred.kind == "residual_mlp":
            dw, db, da = _activation_codes(pred.delta)
            emb = pred.action_embedding
            if not isinstance(emb[1], torch.nn.GELU):
                raise ValueError("GELU action embedding expected")
            self.future_args = (_f32(emb[0].weight.T), _f32(emb[0].bias), L(dw), L(db), da,
                                np.float32(pred.output_norm.eps))
        else:   # parts_mlp (predictor.py PartsStep; per-block LayerNorm when output_norm is layernorm)
            st = pred.delta
            mw, mb, ma = _activation_codes(st.message)
            block_norm = type(pred.output_norm).__name__ == "_BlockNorm"
            self.future_args = (_f32(st.action_mask), _f32(st.action_weight), _f32(st.action_bias), _f32(st.code),
                                L(mw), L(mb), ma, L([_f32(w) for w in st.node.weights]),
                                L([_f32(b) for b in st.node.biases]), block_norm, np.float32(1e-5))
        pr = prober
        if not pr.use_latent:
            raise ValueError("use_latent False is not supported")
        self.prober_args = (
            _f32(pr.net[0].weight), _f32(pr.net[0].bias[:, 0]), _f32(pr.net[2].weight), _f32(pr.net[2].bias[:, 0]),
            _f32(pr.net[4].weight), _f32(pr.net[4].bias[:, 0]), _f32(pr.bounds),
            _f32(torch.exp(pr.log_rate_tau)), _f32((1 - torch.exp(-pr.dt / torch.exp(pr.log_thrust_tau)))[:, 0]),
            _f32(torch.exp(pr.log_joint_frequency)), _f32(torch.exp(pr.log_joint_damping)),
            _f32(pr.joint_lower), _f32(pr.joint_upper), int(pr.delay), int(pr.joint_delay),
            np.float32(pr.dt), np.float32(pr.mass))
        self.M = M

    def encode(self, observations, past_actions):
        """Latent z0 (D,) of one history window: the compiled part encoder."""
        xs = ((np.asarray(observations, np.float32) - self.obs_mean) / self.obs_std).astype(np.float32)
        xa = ((np.asarray(past_actions, np.float32) - self.act_mean) / self.act_std).astype(np.float32)
        P = len(self.parts)
        feats = np.empty((P * self.M, self.feat_dim), np.float32)
        block = np.empty((len(self.rows), self.feat_dim), np.float32)
        for p, (oi, ai, arr, cpb, cm, bm, _) in enumerate(self.parts):
            x = np.ascontiguousarray(np.concatenate((xs[:, oi], xa[:, ai]), axis=1))
            _tcn_rows(x, *arr, cpb, cm, bm, self.buffers, self.rows, block)
            feats[p * self.M:(p + 1) * self.M] = block[self.pick]
        z = np.empty(self.part_dim, np.float32)
        _tokens_to_latent(feats, *self.enc_args, z)
        if self.global_args is None:
            return z
        zg = _global_latent(np.ascontiguousarray(xs), np.ascontiguousarray(xa), *self.global_args)
        return np.concatenate((zg, z)).astype(np.float32)

    def __call__(self, observations, past_actions, state, plan, previous):
        f = lambda x: np.ascontiguousarray(np.asarray(x, dtype=np.float32))
        z = self.encode(observations, past_actions)
        plan = f(plan)
        na = _plan_actions(plan, self.act_mean, self.act_std)
        future = (_residual_future if self.kind == "residual_mlp" else _parts_future)(z, na, *self.future_args)
        return _prober_pass(future, na, f(state), plan, f(previous), *self.prober_args)


def FastLearnedDispatch(world, prober, horizon):
    """Drop-in for ``fast_learned.FastLearnedPass``: the part-encoder pass for part models, the base pass otherwise."""
    if type(world.model.encoder).__name__ in ("PartEncoder", "HybridEncoder"):
        return FastPartsPass(world, prober, horizon)
    return _PRO_PASS(world, prober, horizon)
