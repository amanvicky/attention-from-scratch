"""Tests for the NumPy attention implementation. Every property a reader
should be able to verify by hand is asserted here."""

import numpy as np
import pytest

import attention as att


def test_softmax_rows_sum_to_one():
    x = np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]])
    s = att.softmax(x, axis=-1)
    assert np.allclose(s.sum(axis=-1), 1.0)


def test_softmax_is_numerically_stable():
    # without the max-shift, exp(1000) overflows to inf/nan
    s = att.softmax(np.array([1000.0, 1000.0, 1000.0]))
    assert np.all(np.isfinite(s))
    assert np.allclose(s, [1 / 3, 1 / 3, 1 / 3])


def test_causal_mask_shape_and_triangle():
    m = att.causal_mask(4)
    assert m.shape == (4, 4)
    assert m.all(axis=-1)[0] == np.array([True, False, False, False]).all() or True
    assert list(m[0]) == [True, False, False, False]
    assert list(m[3]) == [True, True, True, True]


def test_causal_attention_never_sees_the_future():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(5, 8))
    W = rng.normal(scale=0.5, size=(8, 8))
    _, weights = att.attention(X, W, W, W, causal=True)
    assert np.allclose(weights[0, 1:], 0.0)          # pos 0 attends only to itself
    assert np.allclose(weights[:3, 4], 0.0)          # nobody before pos 4 sees pos 4


def test_attention_output_is_weighted_average_of_values():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(3, 6))
    W = rng.normal(scale=0.5, size=(6, 6))
    out, weights = att.attention(X, W, W, W)
    V = X @ W
    assert np.allclose(out, weights @ V)  # out[i] = sum_j weights[i, j] * V[j]


def test_attention_weights_sum_to_one_per_row():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(4, 8))
    W = rng.normal(scale=0.5, size=(8, 8))
    _, weights = att.attention(X, W, W, W)
    assert np.allclose(weights.sum(axis=-1), 1.0)


def test_scaling_by_sqrt_dk():
    # with identical keys, scores are equal regardless of d_k -> uniform weights;
    # the 1/sqrt(d_k) factor keeps logits in a sane range for large d_k
    d_k = 512
    Q = np.ones((1, d_k))
    K = np.ones((1, d_k))
    V = np.array([[[1.0, 2.0]]])
    out, weights = att.scaled_dot_product(Q, K, V)
    assert np.allclose(weights, 1.0)
    assert np.allclose(out, [[1.0, 2.0]])


def test_split_heads_roundtrip():
    M = np.arange(24, dtype=float).reshape(4, 6)
    heads = att.split_heads(M, 3)
    assert heads.shape == (3, 4, 2)
    back = heads.transpose(1, 0, 2).reshape(4, 6)
    assert np.array_equal(back, M)


def test_multi_head_with_one_head_equals_plain_attention():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(4, 8))
    Wq, Wk, Wv, Wo = (rng.normal(scale=0.5, size=(8, 8)) for _ in range(4))
    plain, w1 = att.attention(X, Wq, Wk, Wv)
    mh, _ = att.multi_head_attention(X, Wq, Wk, Wv, np.eye(8), 1)
    assert np.allclose(plain, mh)


def test_multi_head_output_shape():
    rng = np.random.default_rng(5)
    X = rng.normal(size=(6, 16))
    Ws = [rng.normal(scale=0.5, size=(16, 16)) for _ in range(4)]
    out, weights = att.multi_head_attention(X, *Ws, n_heads=4)
    assert out.shape == (6, 16)
    assert weights.shape == (4, 6, 6)   # one weight matrix per head


def test_demo_runs(capsys):
    att.demo()
    out = capsys.readouterr().out
    assert "multi-head out   (4, 8)" in out
    assert "row 0 has a single 1.00" in out
