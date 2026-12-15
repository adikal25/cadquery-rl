import numpy as np
import pytest

mx = pytest.importorskip("mlx.core", reason="mlx is installed only on Apple Silicon")
from mlx_lm.models.gated_delta import compute_g, gated_delta_ops, normalize_qk

from cadrl.gated_delta_chunked import _log_g, gated_delta_chunked


def _inputs(B=2, T=150, Hk=2, Hv=4, Dk=32, Dv=16, seed=0):
    mx.random.seed(seed)
    q = mx.random.normal((B, T, Hk, Dk))
    k = mx.random.normal((B, T, Hk, Dk))
    q, k = normalize_qk(q, k, inv_scale=Dk**-0.5, eps=1e-6)
    v = mx.random.normal((B, T, Hv, Dv))
    a = mx.random.normal((B, T, Hv))
    b = mx.random.normal((B, T, Hv))
    A_log = mx.random.normal((Hv,)) * 0.5
    dt_bias = mx.random.normal((Hv,)) * 0.5
    state = mx.random.normal((B, Hv, Dv, Dk)) * 0.1
    return q, k, v, a, b, A_log, dt_bias, state


def _ref(q, k, v, a, b, A_log, dt_bias, state):
    return gated_delta_ops(q, k, v, compute_g(A_log, a, dt_bias), mx.sigmoid(b), state)


def _chunked(q, k, v, a, b, A_log, dt_bias, state, chunk=32):
    return gated_delta_chunked(q, k, v, _log_g(A_log, a, dt_bias), mx.sigmoid(b), state, chunk=chunk)


@pytest.mark.parametrize("T,chunk", [(150, 32), (64, 64), (7, 64), (300, 64)])
def test_forward_matches_reference(T, chunk):
    args = _inputs(T=T)
    y_ref, s_ref = _ref(*args)
    y, s = _chunked(*args, chunk=chunk)
    np.testing.assert_allclose(np.array(y), np.array(y_ref), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.array(s), np.array(s_ref), rtol=1e-4, atol=1e-4)


def test_gradients_match_reference():
    q, k, v, a, b, A_log, dt_bias, state = _inputs(T=100)
    w = mx.random.normal((2, 100, 4, 16))

    def loss(fn):
        def f(q, k, v, a, b, A_log, dt_bias):
            y, s = fn(q, k, v, a, b, A_log, dt_bias, state)
            return (y * w).sum() + 0.1 * s.sum()

        return mx.grad(f, argnums=(0, 1, 2, 3, 4, 5, 6))

    g_ref = loss(_ref)(q, k, v, a, b, A_log, dt_bias)
    g = loss(_chunked)(q, k, v, a, b, A_log, dt_bias)
    for x, y in zip(g, g_ref, strict=True):
        np.testing.assert_allclose(np.array(x), np.array(y), rtol=2e-3, atol=2e-4)


@pytest.mark.parametrize("chunk", [32, 64])
def test_correlated_keys_stay_accurate(chunk):
    """Real keys are highly correlated; the (I + A)^-1 entries then grow like 2^(i-j)."""
    mx.random.seed(1)
    B, T, Hk, Hv, Dk, Dv = 1, 200, 2, 4, 128, 64
    base = mx.random.normal((1, 1, Hk, Dk))
    q = mx.random.normal((B, T, Hk, Dk))
    k = base + 0.05 * mx.random.normal((B, T, Hk, Dk))
    q, k = normalize_qk(q, k, inv_scale=Dk**-0.5, eps=1e-6)
    v = mx.random.normal((B, T, Hv, Dv))
    a, b, z = mx.random.normal((B, T, Hv)) - 3, mx.random.normal((B, T, Hv)) + 2, mx.zeros((Hv,))
    y_ref, _ = gated_delta_ops(q, k, v, compute_g(z, a, z), mx.sigmoid(b))
    y, _ = gated_delta_chunked(q, k, v, _log_g(z, a, z), mx.sigmoid(b), chunk=chunk)
    np.testing.assert_allclose(np.array(y), np.array(y_ref), rtol=1e-4, atol=1e-5)
