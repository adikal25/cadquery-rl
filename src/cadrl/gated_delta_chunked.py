"""Chunked gated delta rule for training Qwen3.5 linear-attention layers on MLX.

mlx-lm runs the gated delta recurrence with a fused Metal kernel at inference, but in
training mode (the kernel has no VJP) it falls back to a Python loop over every token
that keeps a [B, H, Dv, Dk] float32 state per token for backprop. On Qwen3.5-4B that
runs at ~12 tokens/s and OOMs on a 48 GB Mac.

This module implements the standard chunkwise-parallel form (Yang et al., Gated Delta
Networks; flash-linear-attention ``naive_chunk_gated_delta_rule``) with ordinary
differentiable ops: parallel inside chunks of C tokens, recurrent across chunks, so only
T/C states are kept. The unit-lower-triangular inverse uses the nilpotent doubling
system is solved by forward substitution. (The nilpotent doubling identity
(I - N)^-1 = (I + N)(I + N^2)... is faster but loses all precision at C = 64 on
correlated keys; it is kept as ``solver="doubling"`` for small chunks.)

Recurrence (matches mlx_lm.models.gated_delta._gated_delta_step_ops, scalar gate):
    S <- g_t * S;  S <- S + beta_t * (v_t - S k_t) k_t^T;  y_t = S q_t
"""

from __future__ import annotations

import math

import mlx.core as mx
import mlx.nn as nn


def gated_delta_chunked(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    log_g: mx.array,
    beta: mx.array,
    state: mx.array | None = None,
    chunk: int = 32,
    solver: str = "substitution",
) -> tuple[mx.array, mx.array]:
    """q, k: [B,T,Hk,Dk]; v: [B,T,Hv,Dv]; log_g, beta: [B,T,Hv]; state: [B,Hv,Dv,Dk].

    Returns y: [B,T,Hv,Dv] (q.dtype) and the final state [B,Hv,Dv,Dk] (float32).
    """
    B, T, Hk, Dk = q.shape
    Hv, Dv = v.shape[-2:]
    out_dtype = q.dtype
    if (rep := Hv // Hk) > 1:
        q = mx.repeat(q, rep, -2)
        k = mx.repeat(k, rep, -2)
    C = chunk
    pad = (-T) % C
    f32 = mx.float32

    def prep(x: mx.array, fill: float = 0.0) -> mx.array:
        x = x.astype(f32)
        if pad:
            widths = [(0, 0), (0, pad)] + [(0, 0)] * (x.ndim - 2)
            x = mx.pad(x, widths, constant_values=fill)
        # [B, T', H, ...] -> [B, H, N, C, ...]
        x = mx.moveaxis(x, 2, 1)
        return x.reshape(B, Hv, -1, C, *x.shape[3:])

    # Padded steps have k = v = q = 0, beta = 0, log_g = 0: they leave the state untouched
    # and only follow the real tokens, so real outputs are unaffected.
    q, k, v = prep(q), prep(k), prep(v)
    lg, beta = prep(log_g), prep(beta)
    n_chunks = q.shape[2]

    decay = mx.cumsum(lg, axis=-1)  # [B,H,N,C], non-increasing
    tril = mx.tril(mx.ones((C, C), dtype=mx.bool_))
    strict = mx.tril(mx.ones((C, C), dtype=mx.bool_), k=-1)
    diff = decay[..., :, None] - decay[..., None, :]
    lmask = mx.where(tril, mx.exp(mx.where(tril, diff, 0.0)), 0.0)  # exp(decay_i - decay_j), j <= i

    kb = k * beta[..., None]
    vb = v * beta[..., None]
    a = mx.where(strict, (kb @ mx.swapaxes(k, -1, -2)) * lmask, 0.0)  # strictly lower
    rhs = mx.concatenate([kb * mx.exp(decay)[..., None], vb], axis=-1)  # [B,H,N,C,Dk+Dv]
    if solver == "doubling":
        # (I + A)^-1 = (I - Nm)^-1 = prod_k (I + Nm^(2^k)); accurate only for small chunks.
        eye = mx.eye(C, dtype=f32)
        nm = -a
        t_inv = eye + nm
        for _ in range(int(math.ceil(math.log2(C))) - 1):
            nm = nm @ nm
            t_inv = t_inv @ (eye + nm)
        sol = t_inv @ rhs
    else:
        # Forward substitution for (I + A) X = rhs: X_i = rhs_i - sum_{j<i} A_ij X_j (stable).
        rows = [rhs[..., 0, :]]
        for i in range(1, C):
            prev = mx.stack(rows, axis=-2)  # [..., i, D]
            rows.append(rhs[..., i, :] - (a[..., i : i + 1, :i] @ prev)[..., 0, :])
        sol = mx.stack(rows, axis=-2)
    w, u = sol[..., :Dk], sol[..., Dk:]  # [B,H,N,C,Dk], [B,H,N,C,Dv]
    aqk = (q @ mx.swapaxes(k, -1, -2)) * lmask  # [B,H,N,C,C], includes the diagonal

    s = mx.zeros((B, Hv, Dk, Dv), dtype=f32) if state is None else mx.swapaxes(state.astype(f32), -1, -2)
    outs = []
    for n in range(n_chunks):
        dn = decay[:, :, n]  # [B,H,C]
        v_new = u[:, :, n] - w[:, :, n] @ s
        outs.append((q[:, :, n] * mx.exp(dn)[..., None]) @ s + aqk[:, :, n] @ v_new)
        last = dn[..., -1]
        k_dec = k[:, :, n] * mx.exp(last[..., None] - dn)[..., None]
        s = s * mx.exp(last)[..., None, None] + mx.swapaxes(k_dec, -1, -2) @ v_new
    y = mx.stack(outs, axis=2).reshape(B, Hv, n_chunks * C, Dv)[:, :, :T]
    return mx.moveaxis(y, 1, 2).astype(out_dtype), mx.swapaxes(s, -1, -2)


def _log_g(A_log: mx.array, a: mx.array, dt_bias: mx.array) -> mx.array:
    # log of mlx_lm.models.gated_delta.compute_g, computed directly (no log(exp(.)) underflow).
    return -mx.exp(A_log.astype(mx.float32)) * nn.softplus(a + dt_bias)


def patch_qwen3_5_for_training(chunk: int = 32) -> None:
    """Route Qwen3.5 linear attention through the chunked form whenever mlx-lm would use the
    per-token ops loop (training mode, no padding mask, default gating). Inference is untouched."""
    import mlx_lm.models.qwen3_5 as q35

    original = q35.gated_delta_update
    if getattr(original, "_cadrl_patched", False):
        return

    def patched(q, k, v, a, b, A_log, dt_bias, state=None, mask=None, *, use_kernel=True, lower_bound=None, allow_neg_eigval=False):
        if use_kernel or mask is not None or lower_bound is not None:
            return original(q, k, v, a, b, A_log, dt_bias, state, mask, use_kernel=use_kernel, lower_bound=lower_bound, allow_neg_eigval=allow_neg_eigval)
        beta = mx.sigmoid(b)
        if allow_neg_eigval:
            beta = beta * 2.0
        return gated_delta_chunked(q, k, v, _log_g(A_log, a, dt_bias), beta, state, chunk=chunk)

    patched._cadrl_patched = True  # type: ignore[attr-defined]
    q35.gated_delta_update = patched
