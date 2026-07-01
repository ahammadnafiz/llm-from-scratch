# PyTorch Shape Manipulation — The LLM/Transformer Field Guide

Goal: internalize shape manipulation deeply enough that you can read any transformer paper's pseudocode and implement it without guessing. Every section has runnable code. Run it, print shapes, break it on purpose, fix it.

---

## 0. The Mental Model You Actually Need

A tensor has `.shape` (sizes per dim) and `.stride()` (how many elements to skip to move one step along each dim). Most "weird" PyTorch behavior (view failing, transpose+view failing) comes from **stride**, not shape.

```python
import torch

x = torch.arange(24).reshape(2, 3, 4)
print(x.shape, x.stride())   # torch.Size([2,3,4]) (12,4,1)
print(x.is_contiguous())     # True
y = x.transpose(0, 1)        # shape (3,2,4), stride (4,12,1) -> NOT contiguous
print(y.is_contiguous())     # False
y.view(-1)                   # RuntimeError! view needs contiguous memory
y.reshape(-1)                # Works — reshape copies if needed
y.contiguous().view(-1)      # Works — explicit copy then view
```

**Rule of thumb:** `view`/`permute`/`transpose`/`expand` are metadata-only (free, no copy). `reshape`/`contiguous`/`repeat` may copy. In hot training loops, prefer the free ops; call `.contiguous()` only right before an op that demands it (e.g. some custom CUDA kernels, `.view()` after transpose).

---

## 1. The Core Toolkit

```python
x = torch.randn(2, 3, 4)

# --- reshape family ---
x.view(2, 12)            # same data, new shape, must be contiguous-compatible
x.reshape(2, 12)         # safe version, copies if needed
x.flatten(1)             # flatten dims 1.. -> (2, 12)
x.flatten(0, 1)          # flatten dims [0,1] -> (6, 4)
x.unflatten(1, (3, 4))   # inverse of flatten — great for splitting heads back out

# --- axis reordering ---
x.transpose(0, 1)        # swap exactly 2 dims -> (3,2,4)
x.permute(2, 0, 1)       # arbitrary reorder -> (4,2,3)
x.movedim(0, -1)         # move one dim to a position, leave others in order

# --- adding/removing size-1 dims ---
x.unsqueeze(0)           # (1,2,3,4) — add batch dim, add head dim, add mask dim...
x.unsqueeze(-1)
x.squeeze(0)             # remove size-1 dim (no-op if size != 1)
x.squeeze()              # remove ALL size-1 dims — dangerous in batch=1 edge cases, avoid in production code

# --- broadcasting without copying memory ---
x.expand(2, 3, 4)        # broadcast size-1 dims to target shape, stride=0 on expanded dims, NO copy
x.expand(-1, -1, -1).clone()  # materialize if you need to write into it
x.repeat(2, 1, 1)         # actually copies data, tiles it -> (4,3,4)
x.repeat_interleave(2, dim=0)  # interleaved tiling, common for expanding KV heads (GQA)
```

**`expand` vs `repeat`**: `expand` is a view (stride-0 trick, free) but you can't write to it safely and it only works when the source dim is size 1. `repeat` actually allocates and copies. For broadcasting in forward passes (e.g. expanding a mask over batch), use `expand`. For GQA-style KV head duplication where you need a real materialized tensor, use `repeat_interleave`.

---

## 2. Broadcasting Rules (memorize these, they govern 80% of shape bugs)

Two shapes are broadcastable if, aligning from the **right**, every dim either matches, or one of them is 1, or one is missing.

```python
a = torch.randn(8, 1, 64)
b = torch.randn(1, 10, 64)
(a + b).shape   # torch.Size([8, 10, 64])  -- outer-product-like broadcast

# Classic attention bias broadcast:
scores = torch.randn(2, 8, 10, 10)        # (batch, heads, seq_q, seq_k)
mask   = torch.randn(1, 1, 10, 10)        # broadcasts over batch and heads
scores + mask                              # fine, (2,8,10,10)

# Common bug: forgetting a dim
bad_mask = torch.randn(10, 10)
scores + bad_mask   # broadcasts from the right: (10,10) aligns with last 2 dims -> actually WORKS
                     # but if seq_q != seq_k this silently breaks differently than you expect — always
                     # check shapes explicitly with asserts, don't rely on broadcast "just working"
```

**Practice habit:** put `assert x.shape == (B, T, D), x.shape` after every nontrivial reshape during development. Strip them out (or wrap in `if DEBUG`) for production speed.

---

## 3. einops — stop fighting permute/view, just read the shape

`einops` makes intent explicit. For transformers it is the single highest-leverage tool to learn.

```python
from einops import rearrange, repeat, reduce

x = torch.randn(2, 10, 512)   # (batch, seq, d_model)

# split into heads — THE single most common transformer op
heads = 8
x = rearrange(x, 'b t (h d) -> b h t d', h=heads)   # (2, 8, 10, 64)

# merge heads back
x = rearrange(x, 'b h t d -> b t (h d)')             # (2, 10, 512)

# patchify an image for a ViT
img = torch.randn(2, 3, 224, 224)
patches = rearrange(img, 'b c (h p1) (w p2) -> b (h w) (p1 p2 c)', p1=16, p2=16)
# (2, 196, 768)

# broadcast/repeat a CLS token across batch
cls = torch.randn(1, 1, 512)
cls = repeat(cls, '1 1 d -> b 1 d', b=2)             # (2, 1, 512)

# mean-pool over sequence
pooled = reduce(x, 'b t d -> b d', 'mean')
```

Compare the head-split line above to the manual version — this is why einops wins:
```python
x.view(B, T, H, D).transpose(1, 2)   # equivalent, but you must mentally verify dim order every time
```

---

## 4. einsum — when you need exact control over contraction

Multi-head attention's QK^T and attn@V are textbook einsum use-cases.

```python
q = torch.randn(2, 8, 10, 64)   # (b, h, t_q, d)
k = torch.randn(2, 8, 10, 64)   # (b, h, t_k, d)
v = torch.randn(2, 8, 10, 64)

scores = torch.einsum('bhqd,bhkd->bhqk', q, k) / (64 ** 0.5)   # (2,8,10,10)
attn   = scores.softmax(dim=-1)
out    = torch.einsum('bhqk,bhkd->bhqd', attn, v)               # (2,8,10,64)

# equivalent matmul form (faster in practice — matmul uses cuBLAS/tensor cores directly)
scores2 = q @ k.transpose(-2, -1) / (64 ** 0.5)
out2    = attn @ v
torch.allclose(scores, scores2, atol=1e-5)  # True
```

**Practical advice:** prefer `@`/`matmul`/`bmm` over einsum in hot paths — they map straight to optimized kernels. Use einsum when the contraction pattern is unusual (e.g. low-rank adapters, mixture-of-experts routing, custom rotary application) and clarity matters more than the last 5% of speed.

---

## 5. The Full Attention Shape Walkthrough (the thing you actually need cold)

```python
import torch.nn.functional as F

B, T, D, H = 2, 16, 512, 8
Dh = D // H

x = torch.randn(B, T, D)

# 1. projections
Wqkv = torch.nn.Linear(D, 3 * D)
qkv = Wqkv(x)                              # (B, T, 3D)
q, k, v = qkv.chunk(3, dim=-1)             # each (B, T, D)

# 2. split heads: (B,T,D) -> (B,H,T,Dh)
q = rearrange(q, 'b t (h d) -> b h t d', h=H)
k = rearrange(k, 'b t (h d) -> b h t d', h=H)
v = rearrange(v, 'b t (h d) -> b h t d', h=H)

# 3. causal mask — boolean, True = keep / float -inf, depends on API
causal_mask = torch.tril(torch.ones(T, T, dtype=torch.bool))   # (T, T)

# 4a. manual scaled-dot-product
scores = q @ k.transpose(-2, -1) / (Dh ** 0.5)        # (B,H,T,T)
scores = scores.masked_fill(~causal_mask, float('-inf'))
attn = scores.softmax(dim=-1)
out = attn @ v                                          # (B,H,T,Dh)

# 4b. or use fused kernel (Flash Attention under the hood) — same shapes in/out
out2 = F.scaled_dot_product_attention(q, k, v, is_causal=True)   # (B,H,T,Dh)

# 5. merge heads back: (B,H,T,Dh) -> (B,T,D)
out = rearrange(out, 'b h t d -> b t (h d)')

# 6. output projection
Wo = torch.nn.Linear(D, D)
out = Wo(out)                                            # (B,T,D) — back to input shape
```

Internalize the shape pipeline: `(B,T,D) → split heads → (B,H,T,Dh) → attention → (B,H,T,Dh) → merge heads → (B,T,D)`. Every transformer variant (GQA, MQA, sliding window, ALiBi) is a tweak on this skeleton.

---

## 6. Grouped/Multi-Query Attention (GQA/MQA) — the shape trick that matters for modern LLMs

K/V have fewer heads than Q; you repeat them to match.

```python
n_q_heads, n_kv_heads, Dh = 32, 8, 128
group = n_q_heads // n_kv_heads   # 4

q = torch.randn(B, n_q_heads, T, Dh)
k = torch.randn(B, n_kv_heads, T, Dh)
v = torch.randn(B, n_kv_heads, T, Dh)

# expand k,v to match q's head count
k = repeat(k, 'b h t d -> b (h g) t d', g=group)   # (B, 32, T, Dh)
v = repeat(v, 'b h t d -> b (h g) t d', g=group)

# now standard SDPA shapes line up
out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
```
`F.scaled_dot_product_attention` and `F.multi_head_attention_forward` in recent PyTorch versions can take mismatched `n_kv_heads` directly via `enable_gqa=True` in newer builds — but understanding the manual repeat is what lets you debug when a library's automatic version misbehaves.

---

## 7. RoPE (Rotary Position Embeddings) — shape-heavy in a sneaky way

```python
def rope_freqs(dim, seq_len, base=10000.0):
    inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))   # (dim/2,)
    t = torch.arange(seq_len).float()                                     # (T,)
    freqs = torch.outer(t, inv_freq)                                      # (T, dim/2)
    return torch.cat([freqs, freqs], dim=-1)                              # (T, dim)

def apply_rope(x, freqs):
    # x: (B, H, T, Dh), freqs: (T, Dh)
    def rotate_half(x):
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat([-x2, x1], dim=-1)
    cos = freqs.cos()[None, None, :, :]   # (1,1,T,Dh) — unsqueeze to broadcast over B,H
    sin = freqs.sin()[None, None, :, :]
    return x * cos + rotate_half(x) * sin

q = torch.randn(B, H, T, Dh)
freqs = rope_freqs(Dh, T)
q_rot = apply_rope(q, freqs)   # same shape (B,H,T,Dh), values rotated
```
The recurring pattern: position-dependent tensors are computed as `(T, ...)` then `unsqueeze`ed twice (`[None, None]`) to broadcast over `(B, H, T, ...)`. This same trick applies to ALiBi slopes, learned positional biases, and KV cache position offsets.

---

## 8. KV Cache (inference) — shapes that grow over time

```python
class KVCache:
    def __init__(self, B, H, max_T, Dh, dtype=torch.float16, device='cuda'):
        self.k = torch.zeros(B, H, max_T, Dh, dtype=dtype, device=device)
        self.v = torch.zeros(B, H, max_T, Dh, dtype=dtype, device=device)
        self.pos = 0

    def update(self, k_new, v_new):
        # k_new, v_new: (B, H, T_new, Dh)
        T_new = k_new.shape[2]
        self.k[:, :, self.pos:self.pos+T_new] = k_new
        self.v[:, :, self.pos:self.pos+T_new] = v_new
        self.pos += T_new
        return self.k[:, :, :self.pos], self.v[:, :, :self.pos]   # growing view, not a copy of full buffer
```
Key insight: pre-allocate the *max* shape once (avoids repeated reallocation/copy each decode step), then slice a growing prefix. This is the single biggest inference-latency shape decision you'll make.

---

## 9. Padding, Attention Masks, and Packing

```python
# --- padding a batch of variable-length sequences ---
from torch.nn.utils.rnn import pad_sequence

seqs = [torch.randint(0, 1000, (n,)) for n in [5, 8, 3]]
batch = pad_sequence(seqs, batch_first=True, padding_value=0)   # (3, 8)
pad_mask = (batch != 0)                                          # (3, 8) bool, True = real token

# combine causal + padding mask for SDPA (additive float mask convention)
T = batch.shape[1]
causal = torch.tril(torch.ones(T, T, dtype=torch.bool))                    # (T,T)
combined = causal[None, None] & pad_mask[:, None, None, :]                 # (B,1,T,T)
attn_bias = torch.zeros_like(combined, dtype=torch.float).masked_fill(~combined, float('-inf'))
out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)

# --- sequence packing (no padding waste, used in efficient pretraining) ---
# concat multiple short sequences into one long one, track boundaries, build a
# block-diagonal attention mask so tokens don't attend across sequence boundaries
doc_ids = torch.tensor([0,0,0,1,1,2,2,2,2])     # which original doc each token belongs to
T = doc_ids.shape[0]
pack_mask = doc_ids[:, None] == doc_ids[None, :]   # (T,T) block-diagonal bool
pack_mask = pack_mask & torch.tril(torch.ones(T, T, dtype=torch.bool))   # add causal
```

---

## 10. Loss Computation Shapes (language modeling)

```python
logits = torch.randn(B, T, vocab_size)   # model output
targets = torch.randint(0, vocab_size, (B, T))

# next-token prediction: shift so position i predicts token i+1
logits_shifted = logits[:, :-1, :]        # (B, T-1, V)
targets_shifted = targets[:, 1:]          # (B, T-1)

# cross_entropy wants (N, C) and (N,) — flatten batch+seq into one dim
loss = F.cross_entropy(
    logits_shifted.reshape(-1, vocab_size),   # (B*(T-1), V)
    targets_shifted.reshape(-1),               # (B*(T-1),)
    ignore_index=-100,                          # use -100 to mask out padding tokens from loss
)
```
This shift-then-flatten pattern is the #1 place beginners get an off-by-one or a silent shape-broadcast bug (e.g. computing loss against the un-shifted targets, which trains the model to predict the current token instead of the next one — it'll "work" but perplexity will be wrong).

---

## 11. Gradient Accumulation & Effective Batch Shape

```python
micro_bsz, accum_steps = 4, 8     # effective batch = 32
opt.zero_grad()
for i, micro_batch in enumerate(loader):       # each micro_batch: (micro_bsz, T)
    logits = model(micro_batch)                # (micro_bsz, T, V)
    loss = compute_loss(logits, micro_batch) / accum_steps   # scale BEFORE backward
    loss.backward()
    if (i + 1) % accum_steps == 0:
        opt.step()
        opt.zero_grad()
```
No new tensor shapes here, but the *semantic* shape (effective batch size) matters for LR scaling — if you double `accum_steps`, you've doubled the effective batch and may need to adjust learning rate (linear/sqrt scaling rules).

---

## 12. Distributed Training: Shapes Across Devices

```python
# DDP: every rank has full model, batch is SPLIT across ranks
# global_batch -> per_rank_batch = global_batch / world_size
# each rank's local tensor shape: (per_rank_batch, T, D) — gradients are all-reduced (averaged), shapes don't change

# Tensor parallelism (e.g. Megatron-style): a single Linear's weight is SPLIT
# column-parallel: weight (D_in, D_out) -> each rank holds (D_in, D_out / world_size)
#   local_out = x @ W_local        # (B,T, D_out/world_size) per rank
#   full_out  = all_gather(local_out, dim=-1)   # (B,T, D_out)

# row-parallel: weight (D_in, D_out) -> each rank holds (D_in/world_size, D_out)
#   needs x already split along D_in; local matmul then all_reduce (sum) instead of gather

# Sequence parallelism: split along T instead of D
#   each rank: (B, T/world_size, D) — used to shard the memory cost of long-context attention/activations
```
The rule that generalizes: figure out *which axis* is being parallelized (batch / hidden / sequence / experts), then track whether the cross-device op needed afterward is `all_reduce` (sum, used when contraction was split — row-parallel) or `all_gather` (concat, used when output was split — column-parallel).

---

## 13. Debugging Toolkit

```python
def shape_check(name, t, expected):
    assert tuple(t.shape) == expected, f"{name}: got {tuple(t.shape)}, expected {expected}"

# print a whole model's intermediate shapes via hooks
def shape_hook(name):
    def hook(module, inp, out):
        o = out[0] if isinstance(out, tuple) else out
        print(f"{name:30s} -> {tuple(o.shape)}")
    return hook

for name, module in model.named_modules():
    module.register_forward_hook(shape_hook(name))

# torchinfo gives a full shape-flow summary in one call
# pip install torchinfo
from torchinfo import summary
summary(model, input_size=(B, T), dtypes=[torch.long])
```
When a shape error appears deep in a stack trace, work backward from the failing op: print `.shape` of every operand right before it, and check it against the formula you expect (`(B,H,T,Dh)` etc.) rather than guessing.

---

## 14. Common Bugs Checklist

- Confusing `view` (needs contiguous) with `reshape` (auto-copies) — `view` failing after `transpose`/`permute` is the #1 beginner error.
- `squeeze()` with no args removing a dim you didn't intend (e.g. batch=1 silently vanishing).
- Broadcasting two tensors that "happen to" align by accident instead of by design — always assert shapes around broadcasts in attention/loss code.
- Forgetting to shift targets for next-token prediction (Section 10).
- `expand`-ing then in-place writing (`expand` shares memory across the broadcast dim — writes corrupt unrelated "rows").
- Mixing up `dim` semantics between `softmax`, `cat`, `cross_entropy` — always re-derive from the docstring, don't assume.
- GQA/MQA: repeating K/V with `repeat` instead of `repeat_interleave` (or vice versa) — gives a *valid* shape but pairs the wrong K/V head with each Q-head group, silently wrong, not crashing.
- Padding token leaking into loss/attention because `ignore_index`/`pad_mask` wasn't threaded through consistently.

---

## 15. Practice Set (do these without looking back at the guide)

1. Implement multi-head self-attention from raw `nn.Linear` + manual reshape (no einops), then again with einops, and diff the two implementations' outputs for numerical equality.
2. Implement GQA from scratch: 16 query heads, 4 KV heads, verify `repeat_interleave` group alignment by checking which Q-heads attend through which KV-head (construct distinguishable KV values per head and trace them through).
3. Implement a KV cache class and benchmark decode-step latency with vs. without cache for a 20-layer toy transformer.
4. Implement sequence packing with a block-diagonal causal mask for 3 documents of different lengths concatenated into one sequence; verify no cross-document attention leakage by checking gradients.
5. Implement RoPE and verify the rotation property: `apply_rope(q, freqs_at_pos_i) · apply_rope(k, freqs_at_pos_j)` should depend only on `(i - j)`, not on `i, j` individually — test this numerically.
6. Take a real `nn.TransformerEncoderLayer`, register forward hooks on every submodule, and produce a full shape trace for a `(B=4, T=128, D=512)` input. Annotate each line with the formula that explains it.

---

### Quick Reference Card

| Op | Shape effect | Copies? |
|---|---|---|
| `view` | reshape, requires contiguous | No |
| `reshape` | reshape, any layout | Maybe |
| `transpose(a,b)` | swap 2 dims | No |
| `permute(*dims)` | reorder all dims | No |
| `unsqueeze(d)` | insert size-1 dim | No |
| `squeeze(d)` | remove size-1 dim | No |
| `expand` | broadcast size-1 dims | No (stride-0) |
| `repeat` | tile dims | Yes |
| `repeat_interleave` | interleaved tile | Yes |
| `flatten(a,b)` | merge dim range | No (if contiguous) |
| `chunk`/`split` | divide along a dim | No (views) |
| `cat`/`stack` | join tensors | Yes |
| `contiguous` | force contiguous memory | Maybe |