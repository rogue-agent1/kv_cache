#!/usr/bin/env python3
"""KV cache — key-value cache for efficient autoregressive transformer inference.

One file. Zero deps. Does one thing well.

Caches K and V projections from previous tokens so each new token only
computes attention over its own Q against all cached K/V. The optimization
that makes LLM inference practical. Includes paged attention simulation.
"""
import math, random, sys

def softmax(row):
    mx = max(row)
    exps = [math.exp(x - mx) for x in row]
    s = sum(exps)
    return [e/s for e in exps]

class KVCache:
    """Per-layer KV cache for one attention head."""
    def __init__(self, d_k):
        self.d_k = d_k
        self.keys = []    # list of key vectors
        self.values = []  # list of value vectors
        self.seq_len = 0

    def append(self, k, v):
        self.keys.append(k)
        self.values.append(v)
        self.seq_len += 1

    def get_keys(self):
        return self.keys

    def get_values(self):
        return self.values

    def memory_bytes(self):
        return self.seq_len * self.d_k * 2 * 4  # K+V, float32

class CachedAttention:
    """Attention with KV cache — only compute new token's Q."""
    def __init__(self, d_model, n_heads):
        self.d = d_model
        self.h = n_heads
        self.dk = d_model // n_heads
        self.caches = [KVCache(self.dk) for _ in range(n_heads)]
        # Random projection weights (normally learned)
        random.seed(42)
        self.Wq = [[random.gauss(0, 0.02) for _ in range(d_model)] for _ in range(d_model)]
        self.Wk = [[random.gauss(0, 0.02) for _ in range(d_model)] for _ in range(d_model)]
        self.Wv = [[random.gauss(0, 0.02) for _ in range(d_model)] for _ in range(d_model)]

    def _project(self, x, W):
        return [sum(x[j] * W[j][i] for j in range(len(x))) for i in range(len(W[0]))]

    def step(self, token_embedding):
        """Process one new token, using cached K/V for previous tokens."""
        q_full = self._project(token_embedding, self.Wq)
        k_full = self._project(token_embedding, self.Wk)
        v_full = self._project(token_embedding, self.Wv)

        output = []
        for h in range(self.h):
            s, e = h * self.dk, (h+1) * self.dk
            q = q_full[s:e]
            k = k_full[s:e]
            v = v_full[s:e]
            # Cache new K, V
            self.caches[h].append(k, v)
            # Attention: Q against all cached K
            all_k = self.caches[h].get_keys()
            all_v = self.caches[h].get_values()
            scale = math.sqrt(self.dk)
            scores = [sum(q[i]*ki[i] for i in range(self.dk)) / scale for ki in all_k]
            weights = softmax(scores)
            # Weighted sum of V
            head_out = [0.0] * self.dk
            for w, vi in zip(weights, all_v):
                for j in range(self.dk):
                    head_out[j] += w * vi[j]
            output.extend(head_out)
        return output

    def memory_usage(self):
        return sum(c.memory_bytes() for c in self.caches)

    def seq_len(self):
        return self.caches[0].seq_len if self.caches else 0

class PagedKVCache:
    """Paged attention: store KV in fixed-size pages (vLLM-style)."""
    PAGE_SIZE = 16  # tokens per page

    def __init__(self, d_k):
        self.d_k = d_k
        self.pages = []  # list of (keys_page, values_page)
        self.seq_len = 0

    def append(self, k, v):
        page_idx = self.seq_len // self.PAGE_SIZE
        if page_idx >= len(self.pages):
            self.pages.append(([], []))
        self.pages[page_idx][0].append(k)
        self.pages[page_idx][1].append(v)
        self.seq_len += 1

    def get_all_kv(self):
        keys, values = [], []
        for pk, pv in self.pages:
            keys.extend(pk)
            values.extend(pv)
        return keys, values

    def num_pages(self):
        return len(self.pages)

    def fragmentation(self):
        if not self.pages: return 0
        last_page_fill = len(self.pages[-1][0]) / self.PAGE_SIZE
        return 1 - last_page_fill

def main():
    random.seed(42)
    d_model, n_heads = 32, 4
    print("=== KV Cache for Transformer Inference ===\n")

    attn = CachedAttention(d_model, n_heads)

    # Simulate autoregressive generation
    tokens = []
    for step in range(20):
        emb = [random.gauss(0, 1) for _ in range(d_model)]
        out = attn.step(emb)
        tokens.append(out)

    print(f"Generated {len(tokens)} tokens")
    print(f"Cache: {attn.seq_len()} tokens cached")
    print(f"Memory: {attn.memory_usage():,} bytes ({attn.memory_usage()/1024:.1f} KB)")
    print(f"Output dim: {len(tokens[0])}")

    # Compare with/without cache
    print("\n--- Compute Savings ---")
    seq = 1000
    without_cache = seq * seq * d_model  # full recompute each step
    with_cache = sum(i * d_model for i in range(1, seq+1))  # only new Q vs cached K
    savings = 1 - with_cache / without_cache
    print(f"  Seq len {seq}: {savings:.0%} compute saved with KV cache")

    # Paged KV cache
    print("\n--- Paged KV Cache ---")
    paged = PagedKVCache(d_model // n_heads)
    for i in range(100):
        k = [random.gauss(0, 1) for _ in range(d_model // n_heads)]
        v = [random.gauss(0, 1) for _ in range(d_model // n_heads)]
        paged.append(k, v)
    print(f"  {paged.seq_len} tokens in {paged.num_pages()} pages (page_size={PagedKVCache.PAGE_SIZE})")
    print(f"  Last page fragmentation: {paged.fragmentation():.0%}")

if __name__ == "__main__":
    main()
