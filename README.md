# attention-from-scratch

[![CI](https://github.com/amanvicky/attention-from-scratch/actions/workflows/ci.yml/badge.svg)](https://github.com/amanvicky/attention-from-scratch/actions/workflows/ci.yml)

Self-attention and multi-head transformers in **~90 lines of NumPy** — no torch, no framework, no API keys. Every matrix printed, every property asserted in tests. Built for the moment "just read the Attention Is All You Need paper" stops being helpful and you want to *see* the matrices move.

![attention.py demo in a terminal — a 4-token causal attention matrix](docs/attention-demo.png)

## The whole idea in five steps

The file does exactly this, in order:

1. **Project the input three ways** — `Q = X@Wq`, `K = X@Wk`, `V = X@Wv`. Query = what I'm looking for. Key = what I contain. Value = what I'll hand over if you attend to me.
2. **Score** — `Q @ Kᵀ / √d_k`: a (seq × seq) similarity matrix. The √d_k division keeps logits in a sane range as embeddings grow.
3. **Mask the future** — causal mode sets everything above the diagonal to `-inf`.
4. **Softmax each row** — similarities become weights that sum to 1.
5. **Weighted sum** — `weights @ V`: every position's new representation is a weighted average of the values it's allowed to see.

Multi-head is steps 1–5 run in parallel on *slices* of the embedding (`split_heads`), concatenated, then mixed once more by `Wo` — so different heads can track different relationships at the same time.

## Read the demo like a book

`python attention.py` runs a 4-token, 2-head, causal session and prints head 0's weights (the shot above). What to notice:

- **`pos 0: 1.00 0.00 0.00 0.00`** — the first token sees only itself; there is no future to attend to.
- **`pos 2: 0.29 0.36 0.36 0.00`** — position 2 spreads attention over positions 0–2 (rows sum to 1, the 0.00 is the masked future). The 1.01 you get if you add them is just two-decimal rounding.
- **Shape story**: input `(4, 8)` → output `(4, 8)`, with one `(4, 6)` weight matrix per head in between — attention never changes the shape, only the *content* of each position.

## What the tests assert

```bash
pytest tests/ -q      # 11 tests, ~0.1 s
```

- softmax rows sum to 1, and **survive logits of 1000** (the max-shift that prevents overflow)
- causal attention never sees the future: `weights[0, 1:] == 0`, `weights[:3, 4] == 0`
- output equals `weights @ V` — the weighted-average definition, end to end
- `split_heads` is a lossless reshape (round-trip)
- **multi-head with one head is byte-identical to plain attention**
- output/weights shapes for a 4-head run

## Run it

```bash
pip install numpy          # the only dependency
python attention.py        # the demo above
pytest tests/ -q           # the properties
```

## Honest scope

This is a teaching artifact, not a training stack — no backprop, no optimizer, no tokenizer. When the matrices make sense, the next step is a full tiny-GPT (Andrej Karpathy's nanoGPT is the classic), and the practical side is my [fine-tune-prep](https://github.com/amanvicky/fine-tune-prep) — because after understanding attention, everyone's next wall is dataset format.
