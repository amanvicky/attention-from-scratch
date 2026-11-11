"""Self-attention and multi-head attention, built from scratch in NumPy.

No torch, no framework — just matrices, so every step can be printed and
checked by hand. Shapes follow (seq_len, d_model) throughout, batch is left
out on purpose: one sequence is easier to read.
"""

import numpy as np


def softmax(x, axis=-1):
    """Numerically stable softmax: shift by the row max before exponentiating,
    otherwise exp() overflows for even mildly large logits."""
    shifted = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(shifted)
    return e / np.sum(e, axis=axis, keepdims=True)


def causal_mask(seq_len):
    """True where position i may attend to position j (j <= i).
    Everything above the diagonal is the future — off limits."""
    return np.tril(np.ones((seq_len, seq_len), dtype=bool))


def scaled_dot_product(Q, K, V, mask=None):
    """The heart of attention.

    Q, K, V: (..., seq, d_k)
    scores = Q @ K^T / sqrt(d_k)  — (..., seq, seq) similarity matrix
    mask (bool): True = keep, False = set to -inf so softmax gives it 0
    returns (output (..., seq, d_v), weights (..., seq, seq))
    """
    d_k = Q.shape[-1]
    scores = Q @ np.swapaxes(K, -1, -2) / np.sqrt(d_k)
    if mask is not None:
        scores = np.where(mask, scores, -np.inf)
    weights = softmax(scores, axis=-1)
    return weights @ V, weights


def attention(X, Wq, Wk, Wv, causal=False):
    """Single-head self-attention: one X, three learned projections."""
    Q, K, V = X @ Wq, X @ Wk, X @ Wv
    mask = causal_mask(X.shape[0]) if causal else None
    return scaled_dot_product(Q, K, V, mask)


def split_heads(M, n_heads):
    """(seq, d_model) -> (n_heads, seq, d_head), one slice of the embedding
    per head."""
    seq, d_model = M.shape
    d_head = d_model // n_heads
    return M.reshape(seq, n_heads, d_head).transpose(1, 0, 2)


def multi_head_attention(X, Wq, Wk, Wv, Wo, n_heads, causal=False):
    """Multi-head self-attention.

    Each head reads its own slice of the embedding, so different heads can
    track different relationships in parallel. The outputs are concatenated
    back to d_model and mixed once more by Wo.
    """
    Qh = split_heads(X @ Wq, n_heads)
    Kh = split_heads(X @ Wk, n_heads)
    Vh = split_heads(X @ Wv, n_heads)
    mask = causal_mask(X.shape[0]) if causal else None
    out, weights = scaled_dot_product(Qh, Kh, Vh, mask)
    seq, d_model = X.shape
    concat = out.transpose(1, 0, 2).reshape(seq, d_model)
    return concat @ Wo, weights


def demo():
    """A tiny walk-through you can check by eye: 4 tokens, d_model 8,
    2 heads, causal masking."""
    rng = np.random.default_rng(0)
    seq, d_model, n_heads = 4, 8, 2

    X = rng.normal(size=(seq, d_model))
    Wq = rng.normal(scale=0.4, size=(d_model, d_model))
    Wk = rng.normal(scale=0.4, size=(d_model, d_model))
    Wv = rng.normal(scale=0.4, size=(d_model, d_model))
    Wo = rng.normal(scale=0.4, size=(d_model, d_model))

    print(f"input X          {X.shape}   (seq_len, d_model)")
    out, w = multi_head_attention(X, Wq, Wk, Wv, Wo, n_heads, causal=True)
    print(f"multi-head out   {out.shape}\n")

    # what one head pays attention to, position by position
    print("head 0 attention weights (rows = attending position, cols = attended):")
    h0 = w[0]
    for i, row in enumerate(h0):
        cells = "  ".join(f"{v:4.2f}" for v in row)
        print(f"  pos {i}:  {cells}")
    print("\nrow 0 has a single 1.00 — the first token can only attend to itself.")
    print("each row sums to 1: attention is a weighted average.")


if __name__ == "__main__":
    demo()
