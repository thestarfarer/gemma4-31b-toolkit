# gemma4-31b-toolkit

Multi-GPU LoRA trainers for [google/gemma-4-31B](https://huggingface.co/google/gemma-4-31B) (text only), and a global-attention kernel for its 512-wide heads. The runs they were used for are logged in the [Gemma-4-31B-an-okay-roleplayer](https://huggingface.co/thestarfarer/Gemma-4-31B-an-okay-roleplayer) model card.

All three trainers share one design, ported from [ripple-65b-toolkit](https://github.com/thestarfarer/ripple-65b-toolkit): FSDP2 with one shard group per decoder layer, rsLoRA on the attention and MLP projections of the 60 text layers, FP32 adapter weights and AdamW state over a BF16 base, activation checkpointing, resumable distributed checkpoints, launch with `torchrun`. They differ in the arithmetic of the forward pass.

| Folder | Forward arithmetic | Measured speed | Used for |
|---|---|---|---|
| `bf16/` | BF16 throughout | 2,638 loss tokens/s on 4x A100-40, context 2,176, batch 16 | the four full runs of Dec 14-15 |
| `three_term/` | FP32 activations in the first 40 layers; each frozen projection there computed as three BF16 products summed in FP32 | 490-679 loss tokens/s on 2x RTX PRO 6000 Blackwell, by tuning stage | a repeat of the cosine run, stopped at step 147 |
| `fp32_forward/` | FP32 forward in all 60 layers; frozen-projection backward on BF16 operands with FP32 output | 1,100 loss tokens/s on 4x H100 | a 5e-6 run, stopped at step 69 |
| `attention_d512/` | global attention kernel for 512-wide heads | 33 ms forward + backward at length 6,144 on one H100, against 183 ms for PyTorch SDPA (5.5x) and 96 ms for Unsloth's large-head kernel (2.9x) | the 6,144-context run |

## Why three

On this model, BF16 training gradients do not point where FP32 gradients point. On two batches at initialization the cosine similarity between them was 0.13 and 0.02. Rounding the inputs to the frozen projections of the first 40 layers on the forward pass was enough, alone, to reverse the direction on a test batch.

Difference of a single AdamW update from full FP32, on six hard batches replayed from one checkpoint:

| Forward computation | Median | Worst |
|---|---:|---:|
| `three_term/` | 3.8% | 46% |
| FP32 in the first 40 layers, math attention | 1.3% | 3.2% |
| `fp32_forward/` | 0.2% | 0.3% |

Plain BF16 was 73% off on the one update where it was measured. Over 50 updates at batch 32, `bf16/` still made 93% of the loss improvement `fp32_forward/` made, at seven times the speed. No full run was done with either of the other two, so what the rounding costs over a whole epoch is unknown.

## Setup

Python 3.12 (the pinned NumPy needs it). Install torch first, then the rest; FlashAttention has to be built against the installed torch.

```
pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
```

Base revision `5bbc2fb1c1b2c611d06e3d9f23c170ba21659d89` is pinned in each trainer. The trainers need BF16-capable GPUs. `fp32_forward/native.py` calls private PyTorch attention operators and is tied to torch 2.13.0.

No training data or evaluation sets are included. Training data is a JSONL file with one `{"text": ...}` row per line. Rows are trained in file order. Evaluation sets are given as `--eval name=file.jsonl`, any number of them, in the same format. Always pass `--train-file` and `--eval`: the built-in default file names are leftovers from earlier work.

## Running

`bf16/`, as the published adapter was trained (4 GPUs, one epoch of 33,779 rows = 2,112 updates):

```
torchrun --standalone --nproc_per_node=4 train.py --model /path/to/gemma-4-31B \
  --train-file ordered.jsonl --data-format text --max-length 2176 --overflow truncate --no-append-eos \
  --eval rp=eval_rp.jsonl --eval-steps 200 --eval-batch 8 \
  --rank 256 --lr 7.5e-7 --warmup 100 --global-batch 16 --micro-batch 2 --fresh-adapter \
  --tail-start 100 --tail-end 2112 --tail-floor 2e-7 --tail-shape cosine \
  --attn fa2_hybrid --save-steps 250 --keep-checkpoints 1 --output-dir out
```

`--tail-start/--tail-end/--tail-floor/--tail-shape` set the decay: from update `tail-start` the LR follows a half cosine (or `geometric`) to `tail-floor` at update `tail-end`, which must equal the run's total number of updates. Alpha defaults to sqrt(512 x rank), 362 at rank 256.

`three_term/` takes the same arguments plus:

```
HI=40 LO=0 METHOD=split CUT=0 torchrun ... train.py ... --fp32 --placement shard \
  --compile --ac-layers 60 --head-loss first-order
```

`fp32_forward/`, as run (micro-batch 1):

```
HI=60 LO=0 G4_DETERMINISTIC=1 torchrun ... train.py ... --fp32 --placement shard --micro-batch 1 \
  --attn sdpa --no-compile --ac-layers 60 --head-loss checkpoint
```

`HI` and `LO` bound the layers whose forward runs in FP32. Each of these two trainers asserts the value it was written for.

Checkpoints hold the adapter, AdamW state, the row cursor and per-rank RNG state. `--resume auto` continues from the newest complete one and refuses a changed training file, topology or schedule. `rotate.py` (in `three_term/` and `fp32_forward/`) lets a new checkpoint be written on a disk too small for two: it holds the previous shards in sealed RAM files until the new one is complete. It runs only when the disk is short. If a worker or the host dies while those RAM copies are live, the last good checkpoint is lost with them, so give the checkpoint directory room for two if a lost run matters.

## `attention_d512/`

Gemma 4 31B has ten global-attention layers with 32 query heads, 4 key/value heads and 512 channels per head. On the H100 stack used here, FlashAttention 2 and 3 and cuDNN had no kernel for that width, so PyTorch SDPA fell back to its memory-efficient path. `tiled.py` is a replacement for dense causal attention at that shape: FP32 scores in tiles of 512 queries, a Triton softmax whose probabilities are split into two BF16 terms on the forward pass, and a backward pass centered in FP32.

Measured on one H100 at batch 2, forward plus backward at sequence length 6,144:

| Kernel | Time | Error vs FP32: output | dQ | dK | dV |
|---|---:|---:|---:|---:|---:|
| PyTorch SDPA (memory-efficient path) | 183 ms | | | | |
| Unsloth large-head attention | 96 ms | 0.12% | 0.62% | 0.62% | 0.19% |
| `tiled.py` | 33 ms | 0.12% | 0.24% | 0.24% | 0.19% |

`attention.py` is the entry point and checks the shapes it was tested on: batch 1 or 2 (only batch 2 was benchmarked), lengths divisible by 128 from 128 to 6,144. It takes no attention mask. Right-padded rows are fine, because under causal attention a real token never sees a pad; packed documents are not supported. `benchmark.py` compares it with PyTorch and an independent grouped FP32 reference and runs a causality test.

Limits:

- Memory grows with length, because each tile of 512 queries keeps its scores in FP32. At 6,144 and batch 2 that is about 0.8 GB per tile on the forward pass and about 2.4 GB on the backward. This is not a long-context kernel, which is why lengths stop at 6,144.
- Tested on H100 only. It is Triton and cuBLAS, so other recent GPUs should work, but none has been tried.
- Training only: no decoding path, no KV cache.
- The scores go through GPU memory rather than staying on chip, so the kernel uses about a quarter of the H100's BF16 peak at 6,144 (estimated from the arithmetic, not profiled). A fused kernel could be faster.

## Not yet here

The 6,144-context trainer with loss masking.
