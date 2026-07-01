# Training LLMs End-to-End — The Field Guide (Beyond Shapes)

Companion to the shape manipulation guide. This one covers everything else you need to actually train a transformer from scratch and not get burned: autograd internals, numerical stability, memory engineering, data, architecture choices, the training loop, evaluation, and fine-tuning. Code where it clarifies, otherwise the "why," since that's what's missing from most tutorials.

---

## 1. Autograd & Optimization Internals

### How backward() actually works
Every op on a tensor with `requires_grad=True` records itself in a dynamic computation graph (`.grad_fn`). `loss.backward()` walks this graph in reverse topological order, accumulating gradients into `.grad`. The graph is built fresh every forward pass (define-by-run) — this is why control flow (loops, ifs) over tensors works fine in PyTorch.

```python
x = torch.randn(4, 4, requires_grad=True)
y = (x @ x.T).sum()
y.backward()
print(x.grad.shape)   # (4,4) — same shape as x, always

# graph is freed after backward() by default — calling backward() twice fails
y.backward()  # RuntimeError unless retain_graph=True was passed first time

# no_grad: don't build graph at all (saves memory, used for inference)
with torch.no_grad():
    out = model(x)

# inference_mode: stronger than no_grad, also disables version counting — use for pure inference
with torch.inference_mode():
    out = model(x)

# detach: cut a tensor out of the graph (stop gradient flow) without disabling autograd globally
y = x.detach()   # y shares memory with x but has no grad history
```

### Custom autograd.Function
Needed for custom CUDA kernels, non-differentiable ops with a surrogate gradient (e.g. straight-through estimators for quantization), or numerically-stable fused ops.

```python
class StraightThroughRound(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x.round()
    @staticmethod
    def backward(ctx, grad_out):
        return grad_out   # pretend round() had gradient 1 everywhere (STE)

x = torch.randn(4, requires_grad=True)
y = StraightThroughRound.apply(x)
y.sum().backward()   # x.grad is all 1s, even though round() is non-differentiable
```

### Gradient clipping
```python
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)   # rescales ALL grads together by global norm
torch.nn.utils.clip_grad_value_(model.parameters(), clip_value=1.0)  # clips each element independently — rarely used for LLMs
```
Transformers clip by **global norm**, not per-parameter. Without clipping, early training (especially before warmup completes) is prone to loss spikes from a single bad batch producing huge gradients through the softmax/attention pathway.

### Optimizers
- **AdamW** is the default for LLMs: decouples weight decay from the gradient-based update (plain Adam's L2-via-gradient coupling interacts badly with adaptive learning rates). Use `betas=(0.9, 0.95)` and `weight_decay≈0.1` as common LLM defaults (not the PyTorch default `0.999`/`0.01` — `beta2=0.95` is more stable for large-batch LLM training).
- **Lion**: sign-based update, less memory (no second moment), competitive results at scale, more sensitive to LR.
- **Adafactor**: factorized second-moment estimate, much lower memory — used when memory-constrained (e.g. T5-scale training without huge clusters).
- **Sophia**: uses a diagonal Hessian estimate, claims faster convergence; less battle-tested than AdamW.

```python
opt = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.1)

# common practice: no weight decay on biases/LayerNorm params
decay, no_decay = [], []
for n, p in model.named_parameters():
    if p.ndim < 2 or 'norm' in n or 'bias' in n:
        no_decay.append(p)
    else:
        decay.append(p)
opt = torch.optim.AdamW([
    {'params': decay, 'weight_decay': 0.1},
    {'params': no_decay, 'weight_decay': 0.0},
], lr=3e-4, betas=(0.9, 0.95))
```

### LR schedules
Warmup + cosine decay is the de facto standard.
```python
def lr_lambda(step, warmup_steps, total_steps, min_ratio=0.1):
    if step < warmup_steps:
        return step / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    import math
    cosine = 0.5 * (1 + math.cos(math.pi * progress))
    return min_ratio + (1 - min_ratio) * cosine

sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda s: lr_lambda(s, 2000, 100000))
```
**Why warmup matters specifically for transformers**: at initialization, attention logits and Adam's second-moment estimates are noisy; a high LR applied immediately can blow up early gradients through the softmax. Warmup lets the optimizer's running statistics stabilize before applying full LR.

---

## 2. Numerical Stability

### Softmax max-subtraction
```python
def stable_softmax(x, dim=-1):
    x = x - x.max(dim=dim, keepdim=True).values   # subtract max before exp — prevents overflow
    e = x.exp()
    return e / e.sum(dim=dim, keepdim=True)
```
`torch.softmax` already does this internally — but if you ever hand-roll attention or a custom loss, this is mandatory. At scale, unstabilized softmax over large logit ranges (e.g. large vocab, low-precision) silently produces NaNs.

### Normalization choice
- **LayerNorm**: normalizes mean and variance over the feature dim. Original Transformer choice.
- **RMSNorm**: drops the mean-centering, only rescales by root-mean-square. Cheaper, and used by nearly every modern open LLM (LLaMA, Mistral, etc.) — empirically as effective, less compute.
- **Pre-LN vs Post-LN**: Pre-LN (`x + Sublayer(Norm(x))`) keeps a clean residual stream and stabilizes gradients through depth — virtually all current LLMs use Pre-LN. Post-LN (original Transformer) needs careful warmup/init to avoid divergence in deep stacks.

```python
class RMSNorm(torch.nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(dim))
        self.eps = eps
    def forward(self, x):
        norm = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return norm * self.weight
```

### Mixed precision
- **fp16**: 10-bit mantissa, 5-bit exponent — narrow dynamic range, prone to overflow on large activations/gradients, requires **loss scaling** (multiply loss before backward, divide grads after, to keep small gradients from underflowing to zero).
- **bf16**: 8-bit mantissa, 8-bit exponent — same dynamic range as fp32, just less precision. No loss scaling needed. This is why bf16 became the default for LLM training on hardware that supports it (A100+/TPU) — fp16's range is the actual problem, not its precision.

```python
# bf16 autocast (preferred, no scaler needed)
with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
    loss = model(x).loss
loss.backward()
opt.step()

# fp16 autocast (needs GradScaler)
scaler = torch.cuda.amp.GradScaler()
with torch.autocast(device_type='cuda', dtype=torch.float16):
    loss = model(x).loss
scaler.scale(loss).backward()
scaler.step(opt)
scaler.update()
```

### Initialization
Deep transformers need scaled init or residual variance compounds across layers. Common pattern: scale output projection of each block by `1/sqrt(2 * num_layers)` (GPT-2 style) so residual stream variance doesn't blow up with depth.

```python
def init_weights(module, num_layers):
    if isinstance(module, torch.nn.Linear):
        torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if module.bias is not None:
            torch.nn.init.zeros_(module.bias)

for name, p in model.named_parameters():
    if name.endswith('out_proj.weight'):   # residual-stream-writing projections
        torch.nn.init.normal_(p, mean=0.0, std=0.02 / (2 * num_layers) ** 0.5)
```

---

## 3. Memory & Efficiency Engineering

### Activation checkpointing
Trades compute for memory: don't store intermediate activations during forward, recompute them during backward.
```python
from torch.utils.checkpoint import checkpoint

class Block(torch.nn.Module):
    def forward(self, x):
        return checkpoint(self._forward, x, use_reentrant=False)
    def _forward(self, x):
        return x + self.mlp(self.norm(x))
```
Typically cuts activation memory by ~70-80% at the cost of ~30% more compute (one extra forward pass per checkpointed block). Essential once you can't fit the batch/sequence length you want.

### Profiling memory
```python
print(torch.cuda.memory_summary())
torch.cuda.reset_peak_memory_stats()
# ... run a step ...
print(torch.cuda.max_memory_allocated() / 1e9, "GB peak")

with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA], profile_memory=True) as prof:
    loss = model(x).loss
    loss.backward()
print(prof.key_averages().table(sort_by="self_cuda_memory_usage", row_limit=10))
```
Memory budget for training roughly: `weights + gradients + optimizer states + activations`. AdamW optimizer states alone are 2x parameter count (fp32 first/second moment) — this is why optimizer choice (Adafactor, 8-bit Adam) matters as much as model size when memory-constrained.

### The O(T²) cost of attention
Standard attention materializes a `(T, T)` score matrix per head — memory and compute both scale quadratically with sequence length. This is the direct motivation behind Flash Attention (avoids materializing the full matrix via tiling), sliding-window attention, and state-space models (linear-time alternatives). At 4K context this is a non-issue; at 128K+ it dominates everything else in your memory budget.

---

## 4. Tokenization & Data Pipeline

### BPE/SentencePiece mechanics
Byte-Pair Encoding starts from individual bytes/characters and iteratively merges the most frequent adjacent pair into a new token, building a vocabulary bottom-up. Vocab size is a direct architectural choice: larger vocab → bigger embedding/output matrices (often the largest single parameter block in smaller LLMs) but shorter sequences for the same text (fewer tokens per word).

```python
import tiktoken
enc = tiktoken.get_encoding("cl100k_base")
ids = enc.encode("Process over outcome.")
print(ids, enc.decode(ids))
```
Things worth actually understanding rather than treating as a black box: how merge rules are learned (frequency-based, deterministic given training corpus), why tokenizer choice affects non-English languages disproportionately (Bengali text often token-inflates relative to English under English-centric tokenizers — directly relevant if you're ever training/fine-tuning on Bengali data), and why vocab size is a tradeoff against embedding table memory.

### Data loading at scale
```python
class StreamingTextDataset(torch.utils.data.IterableDataset):
    def __init__(self, file_paths, tokenizer, seq_len):
        self.file_paths, self.tokenizer, self.seq_len = file_paths, tokenizer, seq_len
    def __iter__(self):
        buffer = []
        for path in self.file_paths:
            with open(path) as f:
                for line in f:
                    buffer.extend(self.tokenizer.encode(line))
                    while len(buffer) >= self.seq_len + 1:
                        chunk = buffer[:self.seq_len + 1]
                        buffer = buffer[self.seq_len:]
                        yield torch.tensor(chunk[:-1]), torch.tensor(chunk[1:])
```
At real scale you don't load everything into memory — `IterableDataset` + sharding across workers/ranks + streaming from disk/object storage is the norm. Each rank should see a disjoint shard (handled via `worker_init_fn` + `torch.utils.data.get_worker_info()`, or a library like WebDataset).

### Data quality over architecture
Empirically, for a fixed compute budget, data deduplication and quality filtering tend to move benchmark numbers more than most architecture tweaks. Curriculum/mixing strategy (what fraction of code/math/web-text/multilingual data, and in what order) is one of the highest-leverage decisions in practice, even though it gets far less attention in papers than architecture.

---

## 5. Architecture Components Beyond Attention

### FFN/MLP block
```python
class SwiGLU(torch.nn.Module):
    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.w1 = torch.nn.Linear(dim, hidden_dim, bias=False)
        self.w2 = torch.nn.Linear(hidden_dim, dim, bias=False)
        self.w3 = torch.nn.Linear(dim, hidden_dim, bias=False)
    def forward(self, x):
        return self.w2(torch.nn.functional.silu(self.w1(x)) * self.w3(x))
```
GeLU was the original Transformer/BERT choice. SwiGLU (gated, with an extra projection `w3`) is what most current open LLMs use — empirically better quality per-parameter, at the cost of needing 3 weight matrices instead of 2 (commonly compensated by scaling `hidden_dim` down to ~2/3 of the naive 4x to keep parameter count comparable).

### Embedding tying
```python
model.lm_head.weight = model.embed_tokens.weight   # share the same matrix for input embedding and output projection
```
Saves `vocab_size * d_model` parameters — substantial for smaller models where the embedding table is a large fraction of total params. Theoretical justification: input embedding and output projection are both "vocab ↔ hidden" mappings, sharing them is a reasonable inductive bias, though large models sometimes untie them for slightly better quality.

---

## 6. Training Loop Engineering

### Checkpointing correctly
```python
def save_checkpoint(path, model, opt, sched, step):
    torch.save({
        'model': model.state_dict(),
        'optimizer': opt.state_dict(),
        'scheduler': sched.state_dict(),
        'step': step,
        'rng_state': torch.get_rng_state(),
        'cuda_rng_state': torch.cuda.get_rng_state_all(),
    }, path)

def load_checkpoint(path, model, opt, sched):
    ckpt = torch.load(path, map_location='cpu')
    model.load_state_dict(ckpt['model'])
    opt.load_state_dict(ckpt['optimizer'])
    sched.load_state_dict(ckpt['scheduler'])
    torch.set_rng_state(ckpt['rng_state'])
    torch.cuda.set_rng_state_all(ckpt['cuda_rng_state'])
    return ckpt['step']
```
Saving only model weights is the most common mistake — resuming without optimizer state (especially Adam's moment estimates) causes a visible loss spike at resume, since the optimizer effectively restarts cold.

### Launching distributed jobs
```bash
torchrun --nproc_per_node=8 --nnodes=1 train.py
```
```python
import torch.distributed as dist
dist.init_process_group(backend='nccl')
local_rank = int(os.environ['LOCAL_RANK'])
torch.cuda.set_device(local_rank)
model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local_rank])
```
Things worth practicing hands-on rather than just reading about: getting a multi-GPU job to actually launch without NCCL hanging (usually a networking/firewall or mismatched `MASTER_ADDR`/`MASTER_PORT` issue), and reading NCCL debug logs (`NCCL_DEBUG=INFO`) when a job hangs at a collective op instead of erroring cleanly.

### Debugging silent training failures
- **Loss spikes**: usually a bad batch + insufficient gradient clipping, or LR too high relative to current warmup state.
- **NaN propagation**: add hooks that check `torch.isnan(x).any()` on activations during a debug run, binary-search which layer first produces NaN rather than only seeing it at the loss.
- **Dead neurons** (post-ReLU especially): track fraction of zero activations per layer over training; persistent high fraction indicates dead units that never recover.

```python
def nan_check_hook(name):
    def hook(module, inp, out):
        o = out[0] if isinstance(out, tuple) else out
        if torch.isnan(o).any():
            print(f"NaN detected at {name}")
    return hook
```

---

## 7. Evaluation & Inference

### Perplexity, computed correctly
```python
total_loss, total_tokens = 0.0, 0
for batch in eval_loader:
    logits = model(batch.input_ids).logits[:, :-1]
    targets = batch.input_ids[:, 1:]
    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1),
                            reduction='sum', ignore_index=-100)
    n_real_tokens = (targets != -100).sum().item()
    total_loss += loss.item()
    total_tokens += n_real_tokens
perplexity = math.exp(total_loss / total_tokens)
```
Common bug: averaging per-batch perplexities (`exp(mean(losses))` per batch, then averaging those) instead of accumulating total loss and total token count and exponentiating once at the end — these give different (wrong, in the first case) numbers, especially with variable-length batches.

### Sampling strategies
```python
def sample(logits, temperature=1.0, top_k=None, top_p=None):
    logits = logits / temperature
    if top_k is not None:
        v, _ = torch.topk(logits, top_k)
        logits[logits < v[..., [-1]]] = float('-inf')
    if top_p is not None:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True)
        cum_probs = sorted_logits.softmax(-1).cumsum(-1)
        mask = cum_probs > top_p
        mask[..., 1:] = mask[..., :-1].clone()
        mask[..., 0] = False
        sorted_logits[mask] = float('-inf')
        logits = torch.zeros_like(logits).scatter(-1, sorted_idx, sorted_logits)
    probs = logits.softmax(-1)
    return torch.multinomial(probs, 1)
```
- **Temperature**: scales logits before softmax — lower = more deterministic/peaked, higher = more random.
- **Top-k**: only sample from the k highest-probability tokens.
- **Top-p (nucleus)**: sample from the smallest set of tokens whose cumulative probability exceeds p — adapts the candidate pool size to the model's confidence, generally preferred over fixed top-k.
- **Beam search**: keeps multiple candidate sequences, generally used for tasks with a "correct" target (translation) rather than open-ended generation, where it tends to produce bland/repetitive text.

### Speculative decoding
Use a small/fast "draft" model to propose several tokens, then verify them all in one forward pass of the large model (accepting the matching prefix, rejecting the rest). Throughput gain comes from the large model doing one parallel verification pass instead of N sequential decode steps — directly relevant to anything you build on top of your KV-cache work.

---

## 8. Fine-Tuning / Adaptation

### LoRA mechanics
Instead of updating the full weight matrix `W (d_in x d_out)`, freeze `W` and learn a low-rank update `ΔW = B @ A` where `A (r x d_in)`, `B (d_out x r)`, `r << d_in, d_out`.

```python
class LoRALinear(torch.nn.Module):
    def __init__(self, base_linear, r=8, alpha=16):
        super().__init__()
        self.base = base_linear
        for p in self.base.parameters():
            p.requires_grad = False
        d_in, d_out = base_linear.in_features, base_linear.out_features
        self.A = torch.nn.Parameter(torch.randn(r, d_in) * 0.01)
        self.B = torch.nn.Parameter(torch.zeros(d_out, r))   # zero init -> LoRA starts as a no-op
        self.scale = alpha / r
    def forward(self, x):
        return self.base(x) + (x @ self.A.T @ self.B.T) * self.scale
```
`B` zero-initialized so the adapter contributes nothing at step 0 (training starts exactly at the base model's behavior, then diverges). Parameter count for the adapter is `r * (d_in + d_out)` instead of `d_in * d_out` — at `r=8` on a 4096-dim model this is roughly a 250x reduction per adapted matrix.

**QLoRA** adds: base model weights quantized to 4-bit (NF4), LoRA adapters kept in bf16/fp32, gradients only flow through the adapters — this is what lets you fine-tune a 70B model on a single high-memory GPU.

### Full fine-tune vs PEFT tradeoffs
Full fine-tuning updates all parameters — best quality ceiling, highest memory/compute cost, highest risk of **catastrophic forgetting** (losing general capability while overfitting to the fine-tune distribution). PEFT methods (LoRA, prefix-tuning, adapters) update a small fraction of parameters — much cheaper, naturally regularizing against forgetting since the base weights are frozen, but with a lower quality ceiling on tasks that need substantial new capability rather than style/behavior adaptation.

---

## Practice Set

1. Implement AdamW from scratch (the actual update rule, not `torch.optim.AdamW`) and verify it matches PyTorch's optimizer step-for-step on a toy problem.
2. Train a tiny transformer (2-4 layers) on a small text corpus with and without gradient clipping; deliberately use a too-high LR and observe the loss-spike difference.
3. Implement Pre-LN vs Post-LN versions of the same small transformer and compare training stability at depth (e.g. 24 layers) without warmup.
4. Implement activation checkpointing manually on one block, measure peak memory before/after with `torch.cuda.max_memory_allocated()`.
5. Implement LoRA from scratch on a single `nn.Linear` inside a pretrained small model, fine-tune on a narrow task, and compare parameter count and final loss against full fine-tuning.
6. Compute perplexity correctly (token-weighted) and incorrectly (batch-averaged) on the same variable-length eval set, and show numerically how much they diverge.
7. Get an actual 2-GPU `torchrun` job running end to end (even just data-parallel toy training) and read NCCL debug output once on purpose to know what it looks like before you need it.

---

### Quick Reference: What Breaks Training, Ranked by How Often It Actually Happens

| Issue | Usual cause |
|---|---|
| Loss = NaN early | LR too high before warmup completes, or fp16 overflow (switch to bf16) |
| Loss = NaN later, randomly | Bad batch (corrupt/outlier data) + insufficient grad clipping |
| Loss plateaus immediately | LR too low, or optimizer state not resumed correctly after restart |
| Loss looks fine but eval is bad | Train/eval data leakage, or loss computed on wrong shift (Section 10 of shape guide) |
| OOM partway through training | Sequence length spike in a batch (no length-based bucketing), or memory fragmentation |
| Multi-GPU job hangs, no error | NCCL collective op mismatch — one rank skipped a step others didn't (e.g. uneven batch counts) |
| Slow training, GPU util low | Data loading bottleneck, not compute — profile the dataloader, not just the model |