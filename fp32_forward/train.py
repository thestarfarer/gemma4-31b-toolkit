#!/usr/bin/env python3
"""Gemma 4 (31B base, text only) BF16/rsLoRA training with FSDP2 (fully_shard), launched with torchrun.

A port of the Ripple toolkit's ripple_fsdp.py (toolkit master 5104215): same FSDP2 layout (one fully_shard group per
decoder layer with its LoRA inside, then the root), fp32 rsLoRA + AdamW, per-layer torch.compile, cuDNN-first SDPA,
activation checkpointing, dcp checkpoints. Gemma-specific: model type gemma4 (no remote code, no mask patch: Gemma
builds its own causal + sliding-window masks from a 2D padding mask), LoRA targets limited to the language model
(the vision tower has q_proj etc. too), BOS prepended to every text row (Gemma expects it; --no-bos to turn off).
Packed (4D-mask) rows are not supported in this port yet: text rows only.
"""
from __future__ import annotations

import argparse
import contextlib
import functools
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import signal
import time
from datetime import timedelta

# Plain torch kernels only (compile fuses them): no kernels downloaded from the Hub at run time (transformers' default
# fetches e.g. kernels-community/activation for GELU).
os.environ.setdefault("USE_HUB_KERNELS", "NO")
import torch
import torch.utils.checkpoint
import torch.distributed as dist
import torch.nn.functional as F
from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict, StateDictOptions
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    CheckpointImpl, apply_activation_checkpointing, checkpoint_wrapper,
)
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, TaskType, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
from safetensors.torch import load_file, save_file
from packed_data import PackedCollator, encode_packed_file, detect_format

BASE_MODEL = "google/gemma-4-31B"
BASE_REVISION = "5bbc2fb1c1b2c611d06e3d9f23c170ba21659d89"
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
# only the language model's projections (the vision tower has q_proj/k_proj/... too); global layers have no v_proj
TARGET_REGEX = r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
FORMAT_VERSION = 3  # FSDP2 + torch.distributed.checkpoint
STOP_REQUESTED = False


def env_int(name, default):
    return int(os.environ.get(name, default))


def arguments(argv=None, stage="probe"):
    defaults = {"probe": (512, 100, 50, "probe", "text", "mix_ctx512_ordered.jsonl"),
                "512": (512, 100, 50, "mixv2", "text", "mix_ctx512_ordered.jsonl"),
                "2048": (2048, 50, 100, "length", "auto", "finale_packed_2048_v3.jsonl")}
    length, warmup, eval_steps, kind, data_format, train_file = defaults[stage]
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=os.environ.get("GEMMA_MODEL", BASE_MODEL))
    p.add_argument("--revision", default=os.environ.get("GEMMA_REVISION", BASE_REVISION))
    p.add_argument("--bos", action=argparse.BooleanOptionalAction, default=True, help="prepend BOS to every text row (Gemma expects it)")
    p.add_argument("--train-file", default=os.environ.get("MIX_DATA", train_file))
    p.add_argument("--eval", action="append", default=None, metavar="NAME=PATH")
    p.add_argument("--no-eval", action="store_true")
    p.add_argument("--output-dir", default=os.environ.get("LIL_OUTPUT"))
    p.add_argument("--rank", type=int, choices=[32, 64, 128, 256, 512], default=env_int("LIL_RANK", 128))
    p.add_argument("--alpha", type=int, default=int(os.environ["LIL_ALPHA"]) if "LIL_ALPHA" in os.environ else None)
    p.add_argument("--max-length", type=int, default=env_int("LIL_MAX_LEN", length))
    p.add_argument("--data-format", choices=["auto", "text", "packed"],
                   default="packed" if os.environ.get("LIL_PACKED") == "1" else data_format,
                   help="auto: any packed key selects isolated packed processing for train and eval")
    p.add_argument("--micro-batch", type=int, default=env_int("LIL_MICRO_BATCH", 1))
    p.add_argument("--global-batch", type=int, default=env_int("LIL_GLOBAL_BATCH", 16))
    p.add_argument("--lr", type=float, default=float(os.environ.get("LIL_LR", "5e-7")))
    p.add_argument("--warmup", type=int, default=env_int("LIL_WARMUP", warmup))
    p.add_argument("--max-steps", type=int, default=env_int("LIL_MAX_STEPS", 0), help="0: one pass over the file")
    p.add_argument("--save-steps", type=int, default=env_int("LIL_SAVE_STEPS", 200))
    p.add_argument("--eval-steps", type=int, default=env_int("LIL_EVAL_STEPS", eval_steps))
    p.add_argument("--eval-batch", type=int, default=env_int("LIL_EVAL_BS", 1))
    p.add_argument("--eval-token-budget", type=int, default=env_int("LIL_EVAL_TOK_BUDGET", 15872))
    p.add_argument("--keep-checkpoints", type=int, default=2)
    p.add_argument("--no-final-save", action="store_true", help="benchmarks: skip the checkpoint + adapter export at the end")
    p.add_argument("--final-adapter-only", action="store_true",
                   help="at the end write only the PEFT adapter to <output>/final: no resumable checkpoint, no optimizer state")
    p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=os.environ.get("LIL_COMPILE", "1") == "1",
                   help="torch.compile each decoder layer (eager-matching bf16 rounding). ~+17-30%% tok/s on 4x H100")
    p.add_argument("--compile-cache", default=os.environ.get("TORCHINDUCTOR_CACHE_DIR", str(Path.home() / ".cache" / "ripple_inductor")),
                   help="Inductor/Triton cache; must be on a filesystem that allows executables (not a noexec /dev/shm)")
    p.add_argument("--attn", choices=["sdpa", "flex_attention", "eager", "fa2_hybrid", "fa3_hybrid"], default="sdpa",
                   help="transformers attention implementation (flex_attention skips blocks the sliding window masks out)")
    p.add_argument("--sdpa", choices=["cudnn", "auto"], default=os.environ.get("LIL_SDPA", "cudnn"),
                   help="Attention kernel order. cudnn: try cuDNN attention first (works with the packed 4D mask; "
                        "~2x faster attention, ~+11%% step on 4x H100). auto: PyTorch's default choice")
    p.add_argument("--forward-prefetch", action=argparse.BooleanOptionalAction,
                   default=os.environ.get("LIL_FORWARD_PREFETCH", "1") == "1",
                   help="FSDP forward prefetch: overlap the next unit's all-gather with compute. Same maths; "
                        "costs memory. Measured on 4x H100-80 NVLink, r128, 2048 packed, micro 4: peak 52.9 GiB")
    p.add_argument("--overflow", choices=["error", "truncate"], default="error")
    p.add_argument("--pad-to-max", action=argparse.BooleanOptionalAction, default=True,
                   help="pad every micro-batch to --max-length: fixed shapes for torch.compile (pads are masked and carry no loss)")
    p.add_argument("--activation-checkpointing", action=argparse.BooleanOptionalAction, default=True,
                   help="recompute each decoder layer in backward (off only for short-sequence gradient checks)")
    p.add_argument("--chunked-loss", type=int, default=256,
                   help="positions per chunk for lm_head + softcap + fp32 CE (recomputed in backward); the full 262k-vocab logits "
                        "are never held. 0: the model's own full logits (old path)")
    p.add_argument("--keep-vision", action="store_true", help="keep the unused vision tower + projector (dropped by default before sharding)")
    p.add_argument("--ac-layers", type=int, default=None,
                   help="checkpoint this many of the decoder layers (default all); the others, spread evenly, keep their activations "
                        "and skip the backward recompute")
    p.add_argument("--grad-report", type=int, default=0, help="log the K largest per-parameter gradient norms and the norm of the rest, every step")
    p.add_argument("--recompile-limit", type=int, default=128,
                   help="Dynamo recompiles per code object; Gemma 4's 60 layers share one forward with ~10+ variants (sliding/global, "
                        "KV sharing, grad mode); at the default 8 compile gives up and runs eager")
    p.add_argument("--append-eos", action=argparse.BooleanOptionalAction, default=None,
                   help="Text default: append EOS if space remains. Packed: no added special tokens")
    p.add_argument("--include-attention-gate", action="store_true", help="Also adapt g_proj; off for the seven-target comparison")
    p.add_argument("--reshard-after-forward", action=argparse.BooleanOptionalAction, default=True,
                   help="FSDP2: free the gathered parameters after the forward and gather them again in the backward (the original "
                        "behaviour). Off: keep them until the backward is done (no second gather; costs their memory)")
    p.add_argument("--token-grad-dir", default=None,
                   help="diagnostics: every rank writes DIR/rank<r>.jsonl with, for every pass of every update and every decoder layer, "
                        "the gradient reaching the layer's output hidden states (this rank's rows, before any reduction): its norm, the "
                        "per-token norm at the first positions and at the largest positions, and the hidden states' per-token RMS there")
    p.add_argument("--token-grad-sub", action="store_true",
                   help="diagnostics, with --token-grad-dir and --no-compile: also record inside every layer the per-token RMS of the RAW "
                        "attention and MLP outputs (before their post-norms), the gradient on both sides of each post-norm, and the "
                        "gradient at the residual stream between the two sublayers")
    p.add_argument("--canonical-a-init", type=int, default=0, metavar="SEED",
                   help="diagnostics: after the adapter is built, set every lora_A from a CPU generator with this seed (PEFT's own "
                        "kaiming_uniform, a=sqrt(5)), rounded to bf16 and kept as fp32, in sorted name order; logs a sha256 of them. "
                        "Gives the same A in bf16 and fp32 runs")
    p.add_argument("--fp32", action="store_true",
                   help="diagnostics: the whole model in float32 (base weights, FSDP compute and reduce dtype); use with --attn sdpa, "
                        "G4_DETERMINISTIC=1 (exact attention kernel) and --no-compile")
    p.add_argument("--grads-only", default=None, metavar="DIR",
                   help="diagnostics: after the backward of the FIRST update, every rank saves its local shard of every LoRA gradient "
                        "(float32, before clipping) to DIR/rank<r>.pt, logs the pre-clip norm, and the run ends (no optimizer step)")
    p.add_argument("--phase-timing", action="store_true",
                   help="profiling: rank 0 times the phases of every update with CUDA synchronisation (collate, forward call, backbone, "
                        "head, every decoder layer call by kind, backward call, clipping, optimizer) and logs a 'phase' event")
    p.add_argument("--profile-step", type=int, default=0,
                   help="profiling: run this update (1-based) under torch.profiler on rank 0 and log the kernels by device time")
    p.add_argument("--head-loss", choices=["checkpoint", "first-order"], default="checkpoint",
                   help="chunked head loss. checkpoint: each chunk's lm_head + softcap + fp32 CE is recomputed in the backward (the "
                        "original path). first-order: computed once, the gradient wrt the hidden states written by hand in the forward")
    p.add_argument("--placement", choices=["shard", "base-local", "replicate"], default="shard",
                   help="where the tensors live (cards that each hold the whole model, e.g. 2x 96 GB without NVLink). shard: FSDP2 "
                        "shards everything (the original behaviour). base-local: the frozen bf16 base stays whole on every card "
                        "(ignored_params), FSDP2 shards only the fp32 LoRA masters, their gradients and Adam state. replicate: no "
                        "FSDP at all; every card holds everything, bf16 autocast for the forward, the LoRA gradients are "
                        "all-reduced once per update after accumulation. base-local / replicate: benchmarks only (no checkpoints).")
    p.add_argument("--resume", default="auto" if os.environ.get("LIL_RESUME", "1") != "0" else "none",
                   help="auto, none, or a complete checkpoint directory; same topology required")
    p.add_argument("--init-adapter", default=os.environ.get("LIL_INIT_ADAPTER"), help="Ripple weights-only warm start")
    p.add_argument("--fresh-adapter", action="store_true", help="Explicitly start the 2048 stage without a 512 adapter")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--report-to", choices=["none", "wandb"], default="none")
    p.add_argument("--run-kind", default=os.environ.get("LIL_RUN_KIND", os.environ.get("RUN_KIND", kind)))
    p.add_argument("--dry-run", action="store_true", help="CPU tokenizer/data checks only; does not load the model weights")
    p.add_argument("--cpu-test", action="store_true", help=argparse.SUPPRESS)
    # Decay tail (first used to decay a constant-LR run from a late checkpoint, geometric to a floor). NOT in contract(), so a
    # checkpoint written by the constant-rate trainer resumes here. Update index u = number of completed updates before this one.
    p.add_argument("--tail-start", type=int, default=0, help="first update index of the decay tail (0: no tail)")
    p.add_argument("--tail-end", type=int, default=0, help="total number of updates of the run; the last update has index tail-end - 1")
    p.add_argument("--tail-floor", type=float, default=0.0, help="learning rate of the last update")
    p.add_argument("--tail-shape", choices=("geometric", "linear", "cosine"), default="geometric")
    # 2026-12-15, the cosine run: resumable checkpoints may live outside the output folder (RAM), without the adapter export
    p.add_argument("--checkpoint-dir", default=None, help="where resumable checkpoints are written and looked up (default: the output folder)")
    p.add_argument("--checkpoint-skip-adapter", action="store_true", help="no PEFT adapter export inside resumable checkpoints (the DCP state already holds the weights)")
    a = p.parse_args(argv)
    if a.tail_start or a.tail_end or a.tail_floor:
        if not (a.warmup <= a.tail_start < a.tail_end - 1 and 0 < a.tail_floor < a.lr):
            p.error("the tail needs warmup <= --tail-start < --tail-end - 1 and 0 < --tail-floor < --lr")
    a.stage = stage
    a.alpha = round(math.sqrt(512 * a.rank)) if a.alpha is None else a.alpha
    if a.output_dir is None:
        a.output_dir = f"gemma4-{a.run_kind}-ctx{a.max_length}-r{a.rank}-a{a.alpha}-lr{a.lr:g}-w{a.warmup}"
    a.output_dir = str(Path(a.output_dir).resolve())
    if min(a.max_length - 1, a.micro_batch, a.global_batch, a.eval_batch, a.eval_token_budget, a.keep_checkpoints, a.alpha) <= 0:
        p.error("length must be >=2 and batch sizes, budgets, checkpoint retention, and alpha must be positive")
    if min(a.warmup, a.max_steps, a.save_steps, a.eval_steps) < 0 or not math.isfinite(a.lr) or a.lr <= 0:
        p.error("LR must be positive; step settings cannot be negative")
    if os.environ.get("LIL_SCHED", "constant") != "constant":
        p.error("This recipe uses constant-with-warmup; unset the previous LIL_SCHED override")
    if a.fresh_adapter and a.init_adapter:
        p.error("--fresh-adapter cannot be combined with --init-adapter")
    if a.model != BASE_MODEL and not Path(a.model).is_dir() and a.revision == BASE_REVISION:
        p.error("A different remote model needs an explicit --revision")
    if a.cpu_test and not Path(a.model).is_dir():
        p.error("--cpu-test requires a local tiny Gemma fixture")
    return a


def revision_kwargs(a):
    return {} if Path(a.model).is_dir() else {"revision": a.revision}


def log(message):
    if not dist.is_initialized() or dist.get_rank() == 0:
        print(message, flush=True)


def canonical(name):
    name = name.replace("_fsdp_wrapped_module.", "").replace("_checkpoint_wrapped_module.", "")
    return name[len("peft."):] if name.startswith("peft.") else name


def eval_paths(a):
    if a.no_eval:
        return {}
    entries = a.eval
    if entries is None and os.environ.get("EVAL_SETS"):
        entries = os.environ["EVAL_SETS"].split(",")
    if entries is None:
        entries = [f"lil={os.environ.get('EVAL_LIL', 'eval_lil_256.jsonl')}",
                   f"v3={os.environ.get('EVAL_V3', 'prose_eval_512.jsonl')}",
                   f"book={os.environ.get('EVAL_BOOK', 'eval_bookprose_256.jsonl')}"]
    result = {}
    for entry in entries:
        name, sep, path = entry.partition("=")
        if not sep or not name or not path or name in result:
            raise ValueError(f"Invalid or duplicate --eval NAME=PATH: {entry!r}")
        result[name] = path
    return result


def encode_file(path, tokenizer, cap, append_eos=True, overflow="error", bos=True):
    """Plain-text rows only. Preserve file order and retain a fingerprint per row."""
    rows, hashes = [], []
    overflow_count = 0
    longest = 0
    with open(path, encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                raise ValueError(f"{path}:{line_no}: blank row; ordered data must be explicit")
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_no}: expected a JSON object")
            if "packed" in row:
                raise ValueError(f"{path}:{line_no}: packed rows require --data-format packed or auto")
            text = row.get("text")
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"{path}:{line_no}: expected a nonempty 'text' string")
            ids = tokenizer(text, add_special_tokens=False)["input_ids"]
            if bos:
                ids = [tokenizer.bos_token_id] + ids
            longest = max(longest, len(ids))
            if len(ids) > cap:
                overflow_count += 1
                if overflow == "truncate":
                    ids = ids[:cap]
                else:
                    # Finish counting before failing, without saving an oversized tensor.
                    ids = ids[:cap]
            eos = tokenizer.eos_token_id
            if append_eos and eos is not None and len(ids) < cap and (not ids or ids[-1] != eos):
                ids = ids + [eos]
            if len(ids) < 2:
                raise ValueError(f"{path}:{line_no}: fewer than two tokens; no next-token training target")
            rows.append(ids)
            hashes.append(hashlib.sha256(text.encode("utf-8")).hexdigest())
    if not rows:
        raise ValueError(f"{path}: empty dataset")
    if overflow_count and overflow == "error":
        raise ValueError(f"{path}: {overflow_count}/{len(rows)} rows exceed {cap} Gemma tokens "
                         f"(longest {longest}). Rebuild windows, or explicitly opt into --overflow truncate.")
    report = {"rows": len(rows), "tokens": sum(map(len, rows)), "loss_tokens": sum(len(x)-1 for x in rows),
              "overlength_rows": overflow_count, "longest_before_eos": longest}
    return rows, hashes, report


def prefix_hash(hashes, count):
    return hashlib.sha256("".join(hashes[:count]).encode("ascii")).hexdigest()


def row_length(row):
    return len(row["input_ids"]) if isinstance(row, dict) else len(row)


def target_count(row):
    return sum(x != -100 for x in row["labels"][1:]) if isinstance(row, dict) else len(row) - 1


def collate(rows, indices, pad, device, mask_dtype=torch.float32, pad_to=None):
    if isinstance(rows[0], dict):
        dummy = {"input_ids": [pad, pad], "labels": [-100, -100], "seg_lens": [2]}
        batch = PackedCollator(pad, mask_dtype)([rows[i] if i is not None else dummy for i in indices])
        return {key: value.to(device) for key, value in batch.items()}
    selected = [rows[i] if i is not None else [pad, pad] for i in indices]
    length = max(map(len, selected)) if pad_to is None else max(pad_to, max(map(len, selected)))
    ids = torch.full((len(selected), length), pad, dtype=torch.long)
    labels = torch.full_like(ids, -100)
    mask = torch.zeros_like(ids)
    for b, (index, seq) in enumerate(zip(indices, selected)):
        ids[b, :len(seq)] = torch.tensor(seq)
        mask[b, :len(seq)] = 1
        if index is not None:
            labels[b, :len(seq)] = torch.tensor(seq)
    return {"input_ids": ids.to(device), "attention_mask": mask.to(device), "labels": labels.to(device)}


def micro_indices(start, stop, world, rank, micro, accumulation):
    """All ranks collectively visit each global-batch row once, including the tail."""
    for k in range(accumulation):
        first = start + k * world * micro + rank * micro
        yield [i if i < stop else None for i in range(first, first + micro)]


def install_sdpa_priority(mode):
    """Make every F.scaled_dot_product_attention call try cuDNN first."""
    if mode != "cudnn":
        return
    from torch.nn.attention import sdpa_kernel, SDPBackend
    original = F.scaled_dot_product_attention
    order = [SDPBackend.CUDNN_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.FLASH_ATTENTION, SDPBackend.MATH]
    if os.environ.get("G4_DETERMINISTIC") == "1" or os.environ.get("G4_GLOBAL_MATH") == "1":
        order = [SDPBackend.MATH]                       # diagnostics: the exact kernel only (this wrapper is the innermost context, so it decides)
    def sdpa(*args, **kwargs):
        with sdpa_kernel(order, set_priority=True):
            return original(*args, **kwargs)
    F.scaled_dot_product_attention = sdpa
    torch.nn.functional.scaled_dot_product_attention = sdpa


def load_fa3():
    """The FA3 provider used for training (and by fa3_check.py): the source build if installed, else the Hub kernel."""
    try:
        from flash_attn_interface import flash_attn_func as fa3
        return fa3, "flash_attn_interface (FA3 source build)"
    except ImportError:
        from kernels import get_kernel
        return get_kernel("kernels-community/flash-attn3", version=1).flash_attn_func, "hub kernels-community/flash-attn3"


def install_fa3_hybrid():
    """H100: sliding-window layers (head_dim <= 256) -> FlashAttention-3 (Hopper) with its native causal window and softcap;
    global layers (head_dim 512) -> transformers' SDPA path, causal, no mask. No mask tensors (right padding, causal)."""
    fa3, source = load_fa3()
    from transformers import AttentionInterface
    from transformers.masking_utils import AttentionMaskInterface
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    def fa3_hybrid(module, query, key, value, attention_mask, dropout=0.0, scaling=None, sliding_window=None, softcap=None, **kwargs):
        if sliding_window is not None and query.shape[-1] <= 256:
            out = fa3(query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2), softmax_scale=scaling, causal=True,
                      window_size=(sliding_window - 1, 0), softcap=0.0 if softcap is None else softcap)
            if isinstance(out, tuple):
                out = out[0]
            return out, None
        return sdpa_attention_forward(module, query, key, value, None, dropout=dropout, scaling=scaling, is_causal=True, **kwargs)

    AttentionInterface.register("fa3_hybrid", fa3_hybrid)
    AttentionMaskInterface.register("fa3_hybrid", lambda *args, **kwargs: None)
    return source


def install_fa2_hybrid():
    """Sliding-window layers (head_dim <= 256) -> FlashAttention-2 with its native causal window; the global layers
    (head_dim 512, beyond FA2) -> transformers' SDPA path, causal, no mask. No mask tensors at all: rows are right-padded,
    so under causal attention a real token never sees a pad, and pad positions carry no loss."""
    try:
        from flash_attn import flash_attn_func
        source = "flash_attn package"
    except ImportError:
        from kernels import get_kernel
        flash_attn_func = get_kernel("kernels-community/flash-attn2", version=2).flash_attn_func   # tested on torch 2.12 / cu130
        source = "hub kernels-community/flash-attn2, version 2"
    from transformers import AttentionInterface
    from transformers.masking_utils import AttentionMaskInterface
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    det = os.environ.get("G4_DETERMINISTIC") == "1"     # diagnostics: FA2's backward without atomics, the global layers on SDPA's math kernel
    fa2_det = det or os.environ.get("G4_FA2_DET") == "1"            # diagnostics, one switch at a time
    global_math = det or os.environ.get("G4_GLOBAL_MATH") == "1"
    from torch.nn.attention import sdpa_kernel, SDPBackend

    def fa2_hybrid(module, query, key, value, attention_mask, dropout=0.0, scaling=None, sliding_window=None, softcap=None, **kwargs):
        if query.dtype==torch.float32 and sliding_window is not None and module.training:
            from native import window as native_window
            assert not dropout and softcap is None and query.shape[2]==key.shape[2]
            return native_window(query,key,value,sliding_window,scaling), None
        if query.dtype==torch.float32 and sliding_window is not None:
            # Training with right padding only. Causal attention cannot see padded keys at real positions.
            assert not dropout and softcap is None and query.shape[2]==key.shape[2]
            length=query.shape[2]
            positions=torch.arange(length,device=query.device)
            delta=positions[:,None]-positions[None,:]
            window=(delta>=0)&(delta<sliding_window)
            return sdpa_attention_forward(module,query,key,value,window[None,None],dropout=0.,scaling=scaling,is_causal=False)
        if sliding_window is not None and query.shape[-1] <= 256:
            out = flash_attn_func(query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2), dropout_p=dropout,
                                  softmax_scale=scaling, causal=True, window_size=(sliding_window - 1, 0),
                                  softcap=0.0 if softcap is None else softcap, deterministic=fa2_det)
            return out, None
        if global_math:
            with sdpa_kernel([SDPBackend.MATH]):
                return sdpa_attention_forward(module, query, key, value, None, dropout=dropout, scaling=scaling, is_causal=True, **kwargs)
        return sdpa_attention_forward(module, query, key, value, None, dropout=dropout, scaling=scaling, is_causal=True, **kwargs)

    AttentionInterface.register("fa2_hybrid", fa2_hybrid)
    AttentionMaskInterface.register("fa2_hybrid", lambda *args, **kwargs: None)
    return source


def _now(device):
    """wall clock after everything queued on the device has finished"""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


class TextLoss(torch.nn.Module):
    """FSDP root for text training: the text model to its final hidden states, then the summed next-token loss in chunks of
    positions. Per chunk: lm_head (bf16) -> Gemma's final-logit softcap (bf16, same ops as Gemma4ForConditionalGeneration)
    -> fp32 cross-entropy; each chunk is recomputed in backward, so no [B, L, 262144] logits tensor is ever kept."""
    def __init__(self, peft_model, chunk):
        super().__init__()
        self.peft = peft_model
        self.chunk = chunk
        self.cap = peft_model.base_model.model.config.get_text_config().final_logit_softcapping
        self.timing = None                                   # profiling: a dict that collects seconds, or None

    def forward(self, input_ids, attention_mask, labels, scale=None):
        # scale given: the first-order head (see first_order). It is reached through forward so that FSDP's root hooks run
        # (the root's embeddings and head are gathered there in the shard layout); never call first_order directly.
        if scale is not None:
            return self.first_order(input_ids, attention_mask, labels, scale)
        top = self.peft.base_model.model
        t0 = _now(input_ids.device) if self.timing is not None else 0.0
        hidden = top.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False, return_dict=True).last_hidden_state
        t1 = _now(input_ids.device) if self.timing is not None else 0.0
        weight = top.lm_head.weight
        h = hidden[:, :-1].reshape(-1, hidden.shape[-1]); y = labels[:, 1:].reshape(-1)
        total = hidden.new_zeros((), dtype=torch.float32)
        for start in range(0, h.shape[0], self.chunk):
            total = total + torch.utils.checkpoint.checkpoint(self._chunk_loss, h[start:start + self.chunk], y[start:start + self.chunk], weight, use_reentrant=False)
        if self.timing is not None:
            t2 = _now(input_ids.device); self.timing["backbone forward (embeddings, 60 layers with their gathers, final norm)"] += t1 - t0
            self.timing["head forward (lm_head, softcap, fp32 CE, in chunks)"] += t2 - t1
        return total

    def _chunk_loss(self, h, y, weight):
        logits = F.linear(h, weight)
        if self.cap is not None:                       # the same three ops as Gemma4ForConditionalGeneration.forward
            logits = logits / self.cap
            logits = torch.tanh(logits)
            logits = logits * self.cap
        return F.cross_entropy(logits.float(), y, ignore_index=-100, reduction="sum")

    def first_order(self, input_ids, attention_mask, labels, scale):
        """The same loss with the head done ONCE: per chunk the forward ops above run without a graph, and the gradient of
        (scale x summed loss) with respect to the chunk's hidden states is written down by hand, op for op as autograd would
        compute it for the checkpointed path (fp32 log-softmax backward with the scale already in, cast to bf16, softcap
        backward in bf16, grad @ weight in bf16). The head is frozen, so nothing else needs a gradient. Returns
        (scaled loss carrying that gradient, unscaled detached loss for reporting). Call .backward() on the first."""
        top = self.peft.base_model.model
        hidden = top.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False, return_dict=True).last_hidden_state
        weight = top.lm_head.weight
        h = hidden[:, :-1].reshape(-1, hidden.shape[-1]); y = labels[:, 1:].reshape(-1)
        with torch.no_grad():
            hd = h.detach(); dh = torch.empty_like(hd); total = hd.new_zeros((), dtype=torch.float32)
            neg = -torch.as_tensor(scale, dtype=torch.float32, device=hd.device)          # d(scaled loss)/d(log p of the target) for a valid row
            for start in range(0, hd.shape[0], self.chunk):
                hc = hd[start:start + self.chunk]; yc = y[start:start + self.chunk]
                logits = F.linear(hc, weight)
                if self.cap is not None:
                    a_ = logits / self.cap; z = torch.tanh(a_); logits = z * self.cap
                logp = F.log_softmax(logits.float(), dim=-1); valid = yc != -100; idx = yc.clamp_min(0).unsqueeze(1)
                total = total + F.nll_loss(logp, yc, ignore_index=-100, reduction="sum")        # the second half of F.cross_entropy, same kernel
                gt = torch.where(valid, neg, torch.zeros_like(neg))                      # nll backward: -scale at the target, 0 for ignored rows
                g = -(torch.exp(logp) * gt.unsqueeze(1))                                  # log_softmax backward: grad - exp(logp) * sum(grad)
                g.scatter_add_(1, idx, gt.unsqueeze(1))
                g = g.to(logits.dtype)                                                    # backward of .float()
                if self.cap is not None:
                    g = g * self.cap; g = torch.ops.aten.tanh_backward(g, z); g = g / self.cap               # backward of *cap, tanh, /cap, in that order
                dh[start:start + self.chunk] = g @ weight                                 # backward of F.linear wrt its input
                del logits, logp, g
        return _InjectGradient.apply(h, dh, total * scale), total


class _InjectGradient(torch.autograd.Function):
    """value with a hand-written gradient: backward hands `dh` (times the incoming gradient, 1 for a direct .backward()) to h."""
    @staticmethod
    def forward(ctx, h, dh, value):
        ctx.save_for_backward(dh)
        return value.clone()

    @staticmethod
    def backward(ctx, grad_output):
        (dh,) = ctx.saved_tensors
        return dh * grad_output.to(dh.dtype), None, None


def set_config_everywhere(module, key, value):
    """torch 2.13 config overrides are per thread (ContextVar): the autograd backward thread, where activation checkpointing
    re-runs (and compiles) the layers, would still see the module default. Set the default itself as well."""
    module._config[key].default = value
    setattr(module, key, value)


def loss_sum(logits, labels):
    # Explicit FP32 CE; sum is zero (not NaN) for an all-dummy microbatch.
    return F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.shape[-1]),
                           labels[:, 1:].reshape(-1), ignore_index=-100, reduction="sum")


def validate_adapter(path, a):
    config = json.loads((Path(path) / "adapter_config.json").read_text())
    if config.get("r") != a.rank or config.get("target_modules") != TARGET_REGEX:
        raise ValueError("Warm-start adapter rank/targets differ from this run")
    if config.get("lora_alpha") != a.alpha or config.get("use_rslora") is not True:
        raise ValueError("Warm-start adapter must have matching alpha and rsLoRA scaling")
    if config.get("base_model_name_or_path") != a.model:
        raise ValueError("Warm start must use an adapter for this exact Gemma 4 base")
    if not Path(a.model).is_dir() and config.get("revision") != a.revision:
        raise ValueError("Warm-start adapter base revision differs from this pinned Gemma revision")
    return load_file(str(Path(path) / "adapter_model.safetensors"), device="cpu")


def build_model(a, device):
    rank, world = dist.get_rank(), dist.get_world_size()
    config = AutoConfig.from_pretrained(a.model, **revision_kwargs(a))
    if config.model_type != "gemma4":
        raise ValueError("This implementation is for Gemma 4 (model_type gemma4), got %s" % config.model_type)
    dtype = torch.float32 if a.cpu_test else torch.bfloat16      # --fp32 loads bf16 too (two fp32 copies do not fit the host); cast on the card per layer
    config.use_cache = False
    # FSDP2: every rank loads the base (safetensors are memory-mapped from the page cache) and
    # shards it; no rank-0 broadcast.
    if a.attn == "fa2_hybrid":
        log(f"attention: FlashAttention-2 on sliding layers, SDPA (causal, no mask) on global layers; FA2 from {install_fa2_hybrid()}")
    if a.attn == "fa3_hybrid":
        log(f"attention: FlashAttention-3 on sliding layers, SDPA (causal, no mask) on global layers; FA3 from {install_fa3_hybrid()}")
    log("Loading frozen base on CPU on every rank (memory-mapped).")
    base = AutoModelForCausalLM.from_pretrained(a.model, config=config, dtype=dtype,
                                               low_cpu_mem_usage=True, attn_implementation=a.attn, **revision_kwargs(a))
    base.config.use_cache = False
    if not a.keep_vision:
        dropped = 0
        for name in ("vision_tower", "embed_vision", "audio_tower", "embed_audio"):
            sub = getattr(base.model, name, None)
            if sub is not None:
                dropped += sum(p.numel() for p in sub.parameters()); setattr(base.model, name, None)
        log(f"dropped the unused vision/audio parts before sharding: {dropped:,} params")
    decoder_classes = {type(m) for n, m in base.named_modules() if type(m).__name__.endswith("DecoderLayer") and "language_model" in n}
    if len(decoder_classes) != 1:
        raise RuntimeError("expected one language-model decoder layer class, found %s" % decoder_classes)
    decoder_class = decoder_classes.pop()
    log(f"model class {type(base).__name__}, decoder layer class {decoder_class.__name__}, "
        f"{sum(1 for m in base.modules() if isinstance(m, decoder_class))} layers, params {sum(p.numel() for p in base.parameters()):,}")
    lora = LoraConfig(r=a.rank, lora_alpha=a.alpha, lora_dropout=0.0, use_rslora=True,
                      target_modules=TARGET_REGEX,
                      bias="none", task_type=TaskType.CAUSAL_LM,
                      base_model_name_or_path=a.model, revision=None if Path(a.model).is_dir() else a.revision)
    peft_model = get_peft_model(base, lora)
    for param in peft_model.parameters():
        if param.requires_grad:
            param.data = param.data.float()  # FP32 persistent adapter weights/gradients/Adam moments
    if a.canonical_a_init:
        gen = torch.Generator().manual_seed(a.canonical_a_init); h_ = hashlib.sha256(); n_a = 0
        for n_, p_ in sorted(peft_model.named_parameters(), key=lambda x: x[0]):
            if ".lora_A." in n_:
                t_ = torch.empty(p_.shape, dtype=torch.float32)
                bound = 1.0 / math.sqrt(t_.shape[1])          # kaiming_uniform_(a=sqrt(5)) on a [rank, fan_in] weight: bound = sqrt(6 / ((1 + 5) * fan_in))
                t_.uniform_(-bound, bound, generator=gen); t_ = t_.to(torch.bfloat16).float()
                p_.data = t_.to(p_.device); h_.update(t_.numpy().tobytes()); n_a += 1
        log("canonical lora_A init: seed %d, %d tensors, sha256 %s" % (a.canonical_a_init, n_a, h_.hexdigest()))
    if a.fp32:
        layer_ids = {id(p_) for m in peft_model.modules() if type(m).__name__.endswith("DecoderLayer") for p_ in m.parameters()}
        n_c = 0
        for p_ in peft_model.parameters():
            if id(p_) not in layer_ids and p_.dtype != torch.float32: p_.data = p_.data.float(); n_c += 1
        for m in peft_model.modules():
            if not type(m).__name__.endswith("DecoderLayer"):
                for k_, b_ in list(m._buffers.items()):
                    if b_ is not None and b_.is_floating_point(): m._buffers[k_] = b_.float()
        log("fp32: %d parameters outside the decoder layers cast to float32 on the CPU; the layers are cast on the card one by one" % n_c)
    cut=int(os.environ.get("CUT","0"))
    if cut:
        # Keep identical initial A in retained layers; remove zero-output adapters in the prefix.
        for layer in list(peft_model.modules()):
            if isinstance(layer,decoder_class) and layer.self_attn.layer_idx < cut:
                for parent in list(layer.modules()):
                    for name, child in list(parent.named_children()):
                        if hasattr(child,"lora_A"):
                            setattr(parent,name,child.get_base_layer())
    adapter_names = sorted(n for n, p in peft_model.named_parameters() if p.requires_grad)
    assert all(int(n.split(".layers.")[1].split(".")[0])>=cut for n in adapter_names)
    if not adapter_names or any("lora_" not in n for n in adapter_names):
        raise RuntimeError("Unexpected trainable base parameters")
    if any("vision" in n for n in adapter_names):
        raise RuntimeError("LoRA reached the vision tower")
    adapted = sorted({n.split(".lora_")[0].rsplit(".", 1)[-1] for n in adapter_names}); log(f"adapted projections: {adapted}")
    count = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
    log(f"rsLoRA r={a.rank}, alpha={a.alpha}, scale={a.alpha/math.sqrt(a.rank):.8f}; trainable={count:,}")
    if a.init_adapter:
        state = validate_adapter(a.init_adapter, a)
        expected = get_peft_model_state_dict(peft_model, save_embedding_layers=False)
        if state.keys() != expected.keys() or any(state[k].shape != expected[k].shape for k in state):
            raise ValueError("Warm-start adapter tensor names or shapes do not exactly match")
        set_peft_model_state_dict(peft_model, state)
    # FSDP2: one fully_shard group per decoder layer with its LoRA tensors inside (one all-gather per
    # layer instead of one per LoRA leaf), then the root (embeddings, final norm, lm_head). Per-parameter
    # sharding keeps every parameter's storage aligned. Activation checkpointing wraps layers first.
    if a.compile and not a.cpu_test:
        # Compile the layer maths only (before checkpoint wrapping and fully_shard, so FSDP's
        # gathering stays outside the compiled region). emulate_precision_casts keeps eager's
        # bf16 rounding of intermediates; without it losses and grad norms drift from eager.
        os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", a.compile_cache)
        os.environ.setdefault("TRITON_CACHE_DIR", str(Path(a.compile_cache) / "triton"))
        import torch._inductor.config as inductor_config
        import torch._dynamo.config as dynamo_config
        set_config_everywhere(inductor_config, "emulate_precision_casts", True)
        set_config_everywhere(dynamo_config, "recompile_limit", a.recompile_limit)
        set_config_everywhere(dynamo_config, "accumulated_recompile_limit", max(dynamo_config.accumulated_recompile_limit, 8 * a.recompile_limit))
        import threading
        seen = {}
        t = threading.Thread(target=lambda: seen.update(limit=dynamo_config.recompile_limit, casts=inductor_config.emulate_precision_casts)); t.start(); t.join()
        if seen != {"limit": a.recompile_limit, "casts": True}:
            raise RuntimeError("compile settings not visible from another thread: %s" % seen)
        layers = [m for m in peft_model.modules() if isinstance(m, decoder_class)]
        # Only compile upper BF16 layers. Lower layers have explicit recomputation contexts.
        layers=[layer for layer in layers if layer.self_attn.layer_idx>=40]
        for layer in layers:
            dyn = False if a.pad_to_max else None             # fixed 2048 shapes: no symbolic sizes (flex attention's mask lowering fails on them)
            try:
                layer.compile(recompile_limit=a.recompile_limit, dynamic=dyn)   # torch >= 2.13: per-call limit; the global alone was not honoured
            except TypeError:
                layer.compile(dynamic=dyn)
        log(f"torch.compile on {len(layers)} decoder layers (cache {os.environ['TORCHINDUCTOR_CACHE_DIR']})")
    if a.activation_checkpointing:
        n_layers = sum(1 for m in peft_model.modules() if isinstance(m, decoder_class))
        keep = n_layers if a.ac_layers is None else max(0, min(n_layers, a.ac_layers))
        skip = n_layers - keep
        no_ckpt = {int((j + 0.5) * n_layers / skip) for j in range(skip)} if skip else set()
        log(f"activation checkpointing on {n_layers - len(no_ckpt)} of {n_layers} layers" + (f"; not on {sorted(no_ckpt)}" if no_ckpt else ""))
        apply_activation_checkpointing(peft_model,
            checkpoint_wrapper_fn=lambda mod: checkpoint_wrapper(mod, checkpoint_impl=CheckpointImpl.NO_REENTRANT,
                **({"context_fn":__import__("extra").contexts} if mod.self_attn.layer_idx<60 else {})),
            check_fn=lambda module: isinstance(module, decoder_class) and module.self_attn.layer_idx not in no_ckpt)
    else:
        log("activation checkpointing OFF")
    if a.placement == "replicate":
        # every card holds the whole model; nothing is sharded. The forward runs under bf16 autocast (see main), so the fp32 LoRA
        # masters compute in bf16 as they do under FSDP's mp_policy; gradients are exchanged once per update in main.
        model = TextLoss(peft_model, a.chunked_loss) if a.chunked_loss else peft_model
        model.to(device)
        log("placement replicate: whole model on every card, no FSDP; allocated %.2f GiB" % (torch.cuda.memory_allocated(device) / 2**30 if device.type == "cuda" else 0.0))
        return model, peft_model, adapter_names
    mesh = init_device_mesh(device.type, (dist.get_world_size(),))
    mp = None if a.cpu_test else MixedPrecisionPolicy(param_dtype=torch.float32 if a.fp32 else torch.bfloat16, reduce_dtype=torch.float32)
    kw = {"mesh": mesh, "reshard_after_forward": a.reshard_after_forward}
    if mp is not None:
        kw["mp_policy"] = mp
    local = a.placement == "base-local"
    frozen = lambda m: {p_ for p_ in m.parameters() if not p_.requires_grad}       # the bf16 base: stays whole on every card
    for module in peft_model.modules():
        if isinstance(module, decoder_class):
            idx=module.self_attn.layer_idx
            wide=a.fp32 and int(os.environ.get("LO","0"))<=idx<int(os.environ.get("HI","60"))
            if wide:
                from extra import install
                count=install(module)
                if idx in (0,59):log(f"FP32 forward layer {idx} projections {count}")
            module.to(device)
            policy=MixedPrecisionPolicy(param_dtype=None if wide else torch.bfloat16,reduce_dtype=torch.float32,output_dtype=torch.float32 if idx==59 else None)
            fully_shard(module, **dict(kw,mp_policy=policy))
    if a.chunked_loss:
        model = TextLoss(peft_model, a.chunked_loss)
        model.to(device)
    else:
        peft_model.to(device)
        model = peft_model
    if local:
        layer_params = {id(p_) for m in peft_model.modules() if isinstance(m, decoder_class) for p_ in m.parameters()}
        root_trainable = [n_ for n_, p_ in model.named_parameters() if p_.requires_grad and id(p_) not in layer_params]
        # the root is given to FSDP even when it owns no trainable tensor, so the layer groups share one FSDP root (streams, prefetch)
        fully_shard(model, **dict(kw, ignored_params=frozen(model)))
        log("placement base-local: frozen base whole on every card (ignored_params), LoRA sharded, reshard_after_forward %s; root owns %d trainable tensors; allocated %.2f GiB"
            % (kw["reshard_after_forward"], len(root_trainable), torch.cuda.memory_allocated(device) / 2**30 if device.type == "cuda" else 0.0))
    else:
        fully_shard(model, **kw)
    return model, peft_model, adapter_names


def contract(a, world):
    return {"format_version": FORMAT_VERSION, "model": a.model,
            "revision": None if Path(a.model).is_dir() else a.revision,
            "rank": a.rank, "alpha": a.alpha, "targets": TARGET_REGEX, "bos": a.bos, "chunked_loss": bool(a.chunked_loss),
            "world_size": world, "micro_batch": a.micro_batch, "global_batch": a.global_batch,
            "max_length": a.max_length, "data_format": a.data_format,
            "append_eos": a.append_eos, "overflow": a.overflow,
            "lr": a.lr, "warmup": a.warmup, "seed": a.seed, "cpu_test": a.cpu_test}


def complete_checkpoints(output):
    result = []
    for path in Path(output).glob("checkpoint-*"):
        if path.is_dir() and path.name.removeprefix("checkpoint-").isdigit() and (path / "complete.json").is_file():
            result.append(path)
    return sorted(result, key=lambda x: int(x.name.split("-")[-1]))


def choose_resume(a):
    checkpoints = complete_checkpoints(a.checkpoint_dir or a.output_dir)
    if a.resume == "auto":
        selected = checkpoints[-1] if checkpoints else None
    elif a.resume == "none":
        selected = None
        if checkpoints or (Path(a.output_dir) / "final").exists():
            raise ValueError("--resume none needs a fresh output directory")
    else:
        selected = Path(a.resume).resolve()
        if not (selected / "complete.json").is_file():
            raise ValueError(f"Not a complete checkpoint: {selected}")
    if selected is None and a.stage == "2048" and not a.init_adapter and not a.fresh_adapter:
        raise ValueError("Start 2048 with --init-adapter <512-output>/final and a new output directory. "
                         "Use --fresh-adapter only for an intentional fresh experiment.")
    return selected


def validate_resume(path, a, world, hashes, token_hashes):
    state = json.loads((path / "complete.json").read_text())
    expected = contract(a, world)
    saved_contract = dict(state["contract"])
    # The previous standalone plain-text rank probe used identical parameter names
    # and token fingerprints. Its v1 state can resume here without losing Adam state.
    if saved_contract.get("format_version") == 1 and "data_format" not in saved_contract:
        saved_contract.update(format_version=FORMAT_VERSION, data_format="text")
    if saved_contract != expected:
        differences = {k: (saved_contract.get(k), v) for k, v in expected.items()
                       if saved_contract.get(k) != v}
        raise ValueError(f"Resume configuration differs: {differences}. For a new topology, warm-start from checkpoint/adapter.")
    previous_rows = state["dataset_rows"]
    if len(hashes) < previous_rows or prefix_hash(hashes, previous_rows) != state["dataset_prefix_hash"]:
        raise ValueError("Training file was shortened, reordered, or changed; only append-only growth is resumable")
    if prefix_hash(token_hashes, previous_rows) != state["token_prefix_hash"]:
        raise ValueError("Tokenized training prefix changed; tokenizer/model/preprocessing must match")
    return state


def rng_state(device):
    result = {"python": random.getstate(), "torch": torch.get_rng_state()}
    if device.type == "cuda":
        result["cuda"] = torch.cuda.get_rng_state(device)
    return result


def restore_rng(state, device):
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)


def lr_for_update(step, peak, warmup, tail=None):
    # As in LambdaLR + HF constant_with_warmup: update zero uses LR zero.
    # tail = (start, end, floor, shape): update index start still runs at the peak, update index end - 1 (the last) at the floor;
    # geometric = a straight line in log rate between the two, linear = a straight line in the rate, cosine = half a cosine wave.
    if tail and step >= tail[0]:
        start, end, floor, shape = tail
        t = min(1.0, (step - start) / (end - 1 - start))
        if shape == "cosine":   # half cosine: the peak at t = 0, the floor at t = 1
            return floor + (peak - floor) * (1.0 + math.cos(math.pi * t)) / 2.0
        return peak * (floor / peak) ** t if shape == "geometric" else peak + (floor - peak) * t
    return peak * min(1.0, step / max(1, warmup)) if warmup else peak


def export_adapter(model, peft_model, adapter_names, tokenizer, output, a):
    """Gather only the LoRA parameters (DTensor.full_tensor on every rank). Never the frozen model."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    raw = {}
    rank = dist.get_rank()
    for name, param in peft_model.named_parameters():
        if not param.requires_grad:
            continue
        full = param.full_tensor() if isinstance(param, DTensor) else param
        if rank == 0:
            raw[canonical(name)] = full.detach().cpu().contiguous().clone()
        del full
    if rank == 0:
        if sorted(raw) != adapter_names:
            raise RuntimeError("Adapter export missed or renamed tensors: "
                               f"missing={set(adapter_names)-raw.keys()}, extra={raw.keys()-set(adapter_names)}")
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        state = get_peft_model_state_dict(peft_model, state_dict=raw, save_embedding_layers=False)
        save_file(state, str(output / "adapter_model.safetensors"), metadata={"format": "pt"})
        peft_model.peft_config["default"].save_pretrained(output)
        tokenizer.save_pretrained(output)
        (output / "training_config.json").write_text(json.dumps(contract(a, dist.get_world_size()), indent=2))
    dist.barrier()


def save_checkpoint(model, peft_model, adapter_names, tokenizer, optimizer, a, device,
                    step, cursor, hashes, token_hashes, seen_tokens):
    rank, world = dist.get_rank(), dist.get_world_size()
    output = Path(a.checkpoint_dir or a.output_dir)
    final = output / f"checkpoint-{step}"
    if (final / "complete.json").exists():
        return final
    temporary = output / f"checkpoint-{step}.incomplete"
    if device.type == "cuda":
        torch.cuda.empty_cache()   # near-full cards (micro 6 at 35.9 GiB) stalled the collective save on a fragmented cache
    if rank == 0:
        if temporary.exists():
            shutil.rmtree(temporary)
        from rotate import reserve
        reserve(output,25_000_000_000)
        temporary.mkdir(parents=True)
    dist.barrier()
    # Save RNG before export; restore it after resume so checkpoint work is transparent.
    model_sd, optim_sd = get_state_dict(model, optimizer, options=StateDictOptions(ignore_frozen_params=True))
    # Omit the frozen tied output head from both sides of DCP. The base supplies it.
    model_sd = {k:v for k,v in model_sd.items() if not k.endswith("lm_head.weight")}
    assert sum(".lora_" in k for k in model_sd)==820
    dcp.save({"model": model_sd, "optim": optim_sd}, checkpoint_id=str(temporary / "dcp"))
    del model_sd, optim_sd
    torch.save({"rng": rng_state(device)}, temporary / f"rank-{rank:05d}.pt")
    # Every rank's RNG file must be in the folder before rank 0 renames it. The adapter export below used to be that meeting point;
    # with it skipped, rank 0 renamed the folder first and the other ranks hung (cosine run, first start, step 250, 2026-12-15).
    dist.barrier()
    if not a.checkpoint_skip_adapter:
        export_adapter(model, peft_model, adapter_names, tokenizer, temporary / "adapter", a)
    if rank == 0:
        lacking = [f"rank-{r:05d}.pt" for r in range(world) if not (temporary / f"rank-{r:05d}.pt").is_file()]
        shards = [x for x in (temporary / "dcp").glob("*.distcp") if x.stat().st_size > 0]
        if lacking or len(shards) != world or not (temporary / "dcp" / ".metadata").is_file():
            raise RuntimeError(f"Checkpoint {temporary} is incomplete: missing {lacking}, {len(shards)} of {world} DCP shards, "
                               f"metadata {(temporary / 'dcp' / '.metadata').is_file()}")
        state = {"contract": contract(a, world), "step": step, "cursor": cursor,
                 "seen_loss_tokens": seen_tokens, "dataset_rows": len(hashes),
                 "dataset_prefix_hash": prefix_hash(hashes, len(hashes)),
                 "token_prefix_hash": prefix_hash(token_hashes, len(token_hashes)),
                 "schedule": [a.tail_start, a.tail_end, a.tail_floor, a.tail_shape] if a.tail_start else None}
        (temporary / "complete.json").write_text(json.dumps(state, indent=2))
        os.replace(temporary, final)
        for old in complete_checkpoints(output)[:-a.keep_checkpoints]:
            shutil.rmtree(old)
        log(f"Saved resumable checkpoint: {final}")
    dist.barrier()
    return final


def load_checkpoint(path, model, optimizer, device):
    # Only load checkpoints made by this script and trusted by the user.
    # strict=False: the checkpoint holds only trainable (LoRA) tensors, never the frozen base.
    # dcp.load itself fails if any requested trainable tensor is missing from the checkpoint.
    options = StateDictOptions(ignore_frozen_params=True, strict=False)
    model_sd, optim_sd = get_state_dict(model, optimizer, options=options)
    # Omit the frozen tied output head from both sides of DCP. The base supplies it.
    model_sd = {k:v for k,v in model_sd.items() if not k.endswith("lm_head.weight")}
    assert sum(".lora_" in k for k in model_sd)==820
    state = {"model": model_sd, "optim": optim_sd}
    dcp.load(state, checkpoint_id=str(path / "dcp"))
    set_state_dict(model, optimizer, model_state_dict=state["model"], optim_state_dict=state["optim"], options=options)
    rng = torch.load(path / f"rank-{dist.get_rank():05d}.pt", map_location="cpu", weights_only=False)
    restore_rng(rng["rng"], device)
    dist.barrier()


def record(a, event):
    if dist.get_rank() == 0:
        with open(Path(a.output_dir) / "metrics.jsonl", "a", encoding="utf-8") as stream:
            stream.write(json.dumps(event, allow_nan=False) + "\n")
        log(json.dumps(event, allow_nan=False))


@torch.no_grad()
def evaluate(model, eval_sets, tokenizer, a, device, step):
    rank, world = dist.get_rank(), dist.get_world_size()
    was_training = model.training
    model.eval()
    event = {"event": "eval", "step": step}
    for name, rows in eval_sets.items():
        longest = max(map(row_length, rows))
        batch_size = max(1, min(a.eval_batch, a.eval_token_budget // longest))
        totals = torch.zeros(2, dtype=torch.float64, device=device)
        # Identical forward-call count on every rank, even for a small or uneven eval set.
        for start in range(0, len(rows), batch_size * world):
            first = start + rank * batch_size
            indices = [i if i < len(rows) else None for i in range(first, first + batch_size)]
            batch = collate(rows, indices, tokenizer.pad_token_id, device,
                            torch.float32 if a.cpu_test else torch.bfloat16, longest if a.pad_to_max else None)
            labels = batch.pop("labels")
            if a.chunked_loss:
                totals[0] += model(batch["input_ids"], batch["attention_mask"], labels).double()
            else:
                logits = model(**batch, use_cache=False).logits
                totals[0] += loss_sum(logits, labels).double()
            totals[1] += (labels[:, 1:] != -100).sum()
        dist.all_reduce(totals)
        value = (totals[0] / totals[1]).item()
        if not math.isfinite(value):
            raise FloatingPointError(f"Non-finite eval loss in {name}")
        event[f"eval/{name}/loss"] = value
        event[f"eval/{name}/tokens"] = int(totals[1].item())
    model.train(was_training)
    return event


def request_stop(signum, frame):
    global STOP_REQUESTED
    STOP_REQUESTED = True


def main(argv=None, stage="probe"):
    global STOP_REQUESTED
    STOP_REQUESTED = False
    a = arguments(argv, stage)
    paths = eval_paths(a)
    for path in [a.train_file, *paths.values()]:
        if not Path(path).is_file():
            raise FileNotFoundError(f"Data file does not exist: {path}")
    tokenizer = AutoTokenizer.from_pretrained(a.model, **revision_kwargs(a))
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError("Tokenizer has neither pad nor EOS token")
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    if a.data_format == "auto":
        a.data_format = detect_format(a.train_file)
    if a.append_eos is None:
        a.append_eos = a.data_format == "text"
    if a.data_format == "packed":
        raise ValueError("Packed rows need Gemma's sliding-window masks combined with segment isolation: not ported yet. Use text rows.")
    if a.data_format == "packed" and (a.append_eos or a.overflow != "error"):
        raise ValueError("Packed mode preserves all segments with no added special tokens; "
                         "use --no-append-eos and --overflow error (the defaults). Repack overlength rows.")
    def encode(path):
        if a.data_format == "packed":
            return encode_packed_file(path, tokenizer, a.max_length)
        return encode_file(path, tokenizer, a.max_length, a.append_eos, a.overflow, a.bos)
    rows, hashes, report = encode(a.train_file)
    token_hashes = [hashlib.sha256(json.dumps(x, separators=(",", ":")).encode()).hexdigest() for x in rows]
    eval_sets, eval_reports = {}, {}
    for name, path in paths.items():
        eval_sets[name], _, eval_reports[name] = encode(path)
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if a.global_batch % (world * a.micro_batch):
        raise ValueError(f"global-batch {a.global_batch} must be divisible by world_size {world} * micro-batch {a.micro_batch}")
    accumulation = a.global_batch // (world * a.micro_batch)
    if int(os.environ.get("RANK", "0")) == 0:
        log(json.dumps({"stage": a.stage, "data_format": a.data_format, "max_length": a.max_length,
                        "append_eos": a.append_eos, "train": report, "eval": eval_reports, "rank": a.rank, "alpha": a.alpha,
                        "global_batch": a.global_batch, "world_size": world, "accumulation": accumulation}, indent=2))
    if a.dry_run:
        path=choose_resume(a)
        if path is None:
            log("Fresh start verified at step 0")
            return
        state=validate_resume(path,a,world,hashes,token_hashes)
        tail = (a.tail_start, a.tail_end, a.tail_floor, a.tail_shape) if a.tail_start else None
        saved = state.get("schedule", "absent")
        wanted = list(tail) if tail else None
        if (saved == "absent" and tail and state["step"] > a.tail_start) or (saved != "absent" and saved != wanted):
            raise ValueError(f"Resume schedule differs: the checkpoint has {saved}, this launch has {wanted} (resume step {state['step']})")
        log(f'Checked resume at {state["step"]}, next row {state["cursor"]}')
        return
    if "RANK" not in os.environ:
        raise RuntimeError("Launch training with torchrun --standalone --nproc_per_node=N train.py ...")
    if a.cpu_test:
        device = torch.device("cpu")
        torch.set_num_threads(1)
    else:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for real Gemma training")
        device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        torch.cuda.set_device(device)
        if torch.cuda.get_device_capability(device)[0] < 8 or not torch.cuda.is_bf16_supported():
            raise RuntimeError("This training recipe requires native BF16-capable GPUs")
    dist.init_process_group("gloo" if a.cpu_test else "nccl", timeout=timedelta(minutes=60))
    try:
        run(a, device, tokenizer, rows, hashes, token_hashes, report, eval_sets, accumulation)
    finally:
        dist.destroy_process_group()


def run(a, device, tokenizer, rows, hashes, token_hashes, report, eval_sets, accumulation):
    rank, world = dist.get_rank(), dist.get_world_size()
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(a.seed)
    resume_path = choose_resume(a)
    resume_state = validate_resume(resume_path, a, world, hashes, token_hashes) if resume_path else None
    if resume_path and a.init_adapter:
        log("Complete checkpoint takes precedence over --init-adapter; restoring optimizer and cursor.")
        a.init_adapter = None
    cursor = resume_state["cursor"] if resume_state else 0
    step = resume_state["step"] if resume_state else 0
    seen_tokens = resume_state["seen_loss_tokens"] if resume_state else 0
    if rank == 0:
        Path(a.output_dir).mkdir(parents=True, exist_ok=True)
        (Path(a.output_dir) / "run_config.json").write_text(json.dumps({**contract(a, world), "train_report": report}, indent=2))
    dist.barrier()
    if a.attn in ("sdpa", "fa2_hybrid", "fa3_hybrid"):
        install_sdpa_priority(a.sdpa)
    if os.environ.get("G4_DETERMINISTIC") == "1":
        torch.use_deterministic_algorithms(True, warn_only=True)
        log("G4_DETERMINISTIC: FA2 deterministic backward, global layers on SDPA math, torch.use_deterministic_algorithms(warn_only), CUBLAS_WORKSPACE_CONFIG=%s" % os.environ.get("CUBLAS_WORKSPACE_CONFIG"))
    if a.fp32:
        torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False; torch.set_float32_matmul_precision("highest")
        log("fp32: TF32 off (matmul %s, cudnn %s), float32 matmul precision %s" % (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32, torch.get_float32_matmul_precision()))
    assert a.fp32 and a.placement=="shard" and int(os.environ.get("HI",60))==60 and int(os.environ.get("LO",0))==0
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=True
    model, peft_model, adapter_names = build_model(a, device)
    PH = None; prof = None
    TG = None
    if a.token_grad_dir:
        Path(a.token_grad_dir).mkdir(parents=True, exist_ok=True)
        TG = {"file": open(Path(a.token_grad_dir) / ("rank%d.jsonl" % rank), "a", encoding="utf-8"), "layers": {}, "on": False}
        def _tg_fwd(idx):
            def hook(m, args, out):
                h = out[0] if isinstance(out, (tuple, list)) else out
                if not TG["on"] or not torch.is_tensor(h) or not h.requires_grad: return
                rms = h.detach().float().pow(2).mean(-1).sqrt()                            # [rows, positions]
                rec = TG["layers"].setdefault(idx, {}); rec["h_rms_median"] = rms.median().item(); mx = rms.max(); pos = (rms == mx).nonzero()[0].tolist()
                rec["h_rms_max"] = [pos[0], pos[1], mx.item()]; rec["h_rms_first4"] = rms[:, :4].tolist(); rec["_rms"] = rms
                def ghook(g):
                    n = g.detach().float().norm(dim=-1); r = TG["layers"][idx]                # per-token gradient norm, [rows, positions]
                    r["g_total"] = n.pow(2).sum().sqrt().item(); r["g_first4"] = n[:, :4].tolist(); r["g_median"] = n.median().item()
                    k = min(6, n.numel()); v, i = n.flatten().topk(k); r["g_top"] = [[int(j) // n.shape[1], int(j) % n.shape[1], x.item(), r["_rms"].flatten()[int(j)].item()] for x, j in zip(v, i)]
                    r["g_nonfinite"] = int((~torch.isfinite(g)).sum().item())
                h.register_hook(ghook)
            return hook
        wrapped = set(); n_tg = 0
        for nme, m in peft_model.named_modules():
            inner = getattr(m, "_checkpoint_wrapped_module", None)
            if inner is not None and type(inner).__name__.endswith("DecoderLayer"):
                m.register_forward_hook(_tg_fwd(inner.self_attn.layer_idx)); wrapped.add(id(inner)); n_tg += 1
        for nme, m in peft_model.named_modules():
            if type(m).__name__.endswith("DecoderLayer") and id(m) not in wrapped and hasattr(m, "self_attn"):
                m.register_forward_hook(_tg_fwd(m.self_attn.layer_idx)); n_tg += 1
        log("token-gradient record: hooks on %d decoder layers (%d through their checkpoint wrapper), file %s" % (n_tg, len(wrapped), TG["file"].name))
        if a.token_grad_sub:
            def _pt(t): return t.detach().float().norm(dim=-1)                                   # per-token norm, [rows, positions]
            def _sub(idx, which):
                def hook(m, args, out):                                                          # m = a post-norm; args[0] = the RAW sublayer output
                    raw = args[0]
                    if not TG["on"] or not torch.is_tensor(raw) or not raw.requires_grad: return
                    rec = TG["layers"].setdefault(idx, {}).setdefault(which, {})
                    rms = raw.detach().float().pow(2).mean(-1).sqrt(); rec["_rms"] = rms; rec["raw_rms_median"] = rms.median().item()
                    mn = rms.min(); pos = (rms == mn).nonzero()[0].tolist(); rec["raw_rms_min"] = [pos[0], pos[1], mn.item()]
                    orms = out.detach().float().pow(2).mean(-1).sqrt(); rec["out_rms_median"] = orms.median().item()
                    def g_out(g): rec["_gout"] = _pt(g); rec["g_normed_total"] = rec["_gout"].pow(2).sum().sqrt().item()
                    def g_raw(g):
                        n = _pt(g); rec["g_raw_total"] = n.pow(2).sum().sqrt().item(); k = min(6, n.numel()); v, i = n.flatten().topk(k); go = rec.get("_gout")
                        rec["top"] = [[int(j) // n.shape[1], int(j) % n.shape[1], x.item(), (go.flatten()[int(j)].item() if go is not None else None), rec["_rms"].flatten()[int(j)].item()] for x, j in zip(v, i)]
                        rec["gain_median"] = (n / go.clamp_min(1e-30)).median().item() if go is not None else None
                    out.register_hook(g_out); raw.register_hook(g_raw)
                return hook
            def _mid(idx):
                def pre(m, args):                                                                # m = pre_feedforward_layernorm; args[0] = the residual stream between the sublayers
                    x = args[0]
                    if not TG["on"] or not torch.is_tensor(x) or not x.requires_grad: return
                    rec = TG["layers"].setdefault(idx, {}).setdefault("mid", {})
                    def g(gr):
                        n = _pt(gr); rec["g_total"] = n.pow(2).sum().sqrt().item(); v, i = n.flatten().topk(min(4, n.numel())); rec["top"] = [[int(j) // n.shape[1], int(j) % n.shape[1], x_.item()] for x_, j in zip(v, i)]
                    x.register_hook(g)
                return pre
            n_sub = 0
            for nme, m in peft_model.named_modules():
                if type(m).__name__.endswith("DecoderLayer") and hasattr(m, "post_attention_layernorm"):
                    i_ = m.self_attn.layer_idx
                    m.post_attention_layernorm.register_forward_hook(_sub(i_, "attn")); m.post_feedforward_layernorm.register_forward_hook(_sub(i_, "mlp"))
                    m.pre_feedforward_layernorm.register_forward_pre_hook(_mid(i_)); n_sub += 1
            log("token-gradient record: sub-block hooks inside %d layers" % n_sub)
    if (a.phase_timing or a.profile_step) and rank == 0:
        import collections as _c
        PH = _c.defaultdict(float); PN = _c.Counter()
        if isinstance(model, TextLoss): model.timing = PH
        def _pre(m, args): m._t0 = _now(device)
        def _post(m, args, out):
            k = "layer calls, %s, %s" % ("global" if m.self_attn.layer_idx % 6 == 5 else "sliding", "with graph (backward recompute, or a layer that is not checkpointed)" if torch.is_grad_enabled() else "no graph (first forward of a checkpointed layer)")
            PH[k] += _now(device) - m._t0; PN[k] += 1
        n_h = 0
        for m in peft_model.modules():
            if type(m).__name__.endswith("DecoderLayer") and hasattr(m, "self_attn") and hasattr(m.self_attn, "layer_idx"):
                m.register_forward_pre_hook(_pre); m.register_forward_hook(_post); n_h += 1
        log("phase timing on rank 0: hooks on %d decoder layers" % n_h)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=a.lr, weight_decay=0.0, betas=(0.9, 0.999), eps=1e-8, foreach=False)
    if resume_path:
        load_checkpoint(resume_path, model, optimizer, device)
        log(f"Resuming step {step}, next ordered row {cursor}, from {resume_path}")
    tracker = None
    if rank == 0 and a.report_to == "wandb":
        import wandb
        tracker = wandb.init(project=os.environ.get("WANDB_PROJECT", "gemma4-fsdp"),
                             name=Path(a.output_dir).name, group=a.run_kind, config=contract(a, world))
    def emit(event):
        record(a, event)
        if tracker:
            tracker.log({k: v for k, v in event.items() if k not in {"event", "step"}}, step=event["step"])
    previous_eval=False
    metrics=Path(a.output_dir)/"metrics.jsonl"
    if resume_state and a.eval_steps and metrics.is_file():
        last=json.loads(metrics.read_text().splitlines()[-1])
        previous_eval=last.get("event")=="eval" and last["step"]==step and all(f"eval/{name}/loss" in last for name in eval_sets)
    if eval_sets and not previous_eval:
        emit(evaluate(model, eval_sets, tokenizer, a, device, step))
    elif previous_eval:
        log(f"Reusing the completed step {step} eval. Next eval at step {(step//a.eval_steps+1)*a.eval_steps}.")
    tail = (a.tail_start, a.tail_end, a.tail_floor, a.tail_shape) if a.tail_start else None
    if resume_path:
        # A resume must continue the schedule the checkpoint was written under . A checkpoint of the constant-rate trainer
        # has no "schedule" entry: it may enter a tail only at or before the tail's first update.
        saved = json.loads((Path(resume_path) / "complete.json").read_text()).get("schedule", "absent")
        wanted = list(tail) if tail else None
        if (saved == "absent" and tail and step > a.tail_start) or (saved != "absent" and saved != wanted):
            raise ValueError(f"Resume schedule differs: the checkpoint has {saved}, this launch has {wanted} (resume step {step})")
    if tail:
        total = -(-len(rows) // a.global_batch) if not a.max_steps else a.max_steps
        if total != a.tail_end:
            raise ValueError(f"--tail-end {a.tail_end} is not the run's {total} updates")
        if rank == 0:
            (Path(a.output_dir) / "schedule.json").write_text(json.dumps({"schedule": "warmup, constant, decay tail", "peak_lr": a.lr, "warmup_updates": a.warmup,
                "tail_shape": a.tail_shape, "tail_first_update_index": a.tail_start, "tail_last_update_index": a.tail_end - 1, "tail_updates": a.tail_end - a.tail_start,
                "lr_at_tail_first_update": lr_for_update(a.tail_start, a.lr, a.warmup, tail), "lr_at_last_update": lr_for_update(a.tail_end - 1, a.lr, a.warmup, tail),
                "formula": {"geometric": "lr(u) = peak * (floor/peak) ** ((u - start) / (end - 1 - start))", "linear": "lr(u) = peak + (floor - peak) * (u - start) / (end - 1 - start)",
                            "cosine": "lr(u) = floor + (peak - floor) * (1 + cos(pi * (u - start) / (end - 1 - start))) / 2"}[a.tail_shape], "floor_lr": a.tail_floor, "hold_updates_at_peak": a.tail_start - a.warmup,
                "resumed_from_update": step, "note": "updates before the tail ran at the constant peak rate"}, indent=2))
        log(f"Decay tail: {a.tail_shape} from {a.lr:g} at update index {a.tail_start} to {a.tail_floor:g} at update index {a.tail_end - 1} ({a.tail_end - a.tail_start} updates)")
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    model.train()
    while cursor < len(rows) and (not a.max_steps or step < a.max_steps):
        start_time = time.perf_counter()
        stop = min(cursor + a.global_batch, len(rows))
        global_tokens = sum(map(target_count, rows[cursor:stop]))
        if global_tokens <= 0:
            raise ValueError("Global batch has no next-token targets")
        update_lr = lr_for_update(step, a.lr, a.warmup, tail)
        for group in optimizer.param_groups:
            group["lr"] = update_lr
        optimizer.zero_grad(set_to_none=True)
        running_loss = torch.zeros((), dtype=torch.float64, device=device)
        if PH is not None:
            PH.clear(); PN.clear()
            if a.profile_step and step + 1 == a.profile_step:
                from torch.profiler import profile as _profile, ProfilerActivity as _PA
                prof = _profile(activities=[_PA.CPU, _PA.CUDA]); prof.__enter__()
        for indices in micro_indices(cursor, stop, world, rank, a.micro_batch, accumulation):
            if TG is not None: TG["layers"] = {}; TG["on"] = True
            tp = _now(device) if PH is not None else 0.0
            batch = collate(rows, indices, tokenizer.pad_token_id, device,
                            torch.float32 if (a.cpu_test or a.fp32) else torch.bfloat16, a.max_length if a.pad_to_max else None)
            labels = batch.pop("labels")
            if PH is not None: tq = _now(device); PH["collate"] += tq - tp; tp = tq
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=a.placement == "replicate" and device.type == "cuda"):
                scaled = None
                if a.chunked_loss and a.head_loss == "first-order":
                    scaled, summed = model(batch["input_ids"], batch["attention_mask"], labels, scale=world / global_tokens)
                    logits = None
                elif a.chunked_loss:
                    summed = model(batch["input_ids"], batch["attention_mask"], labels)
                    logits = None
                else:
                    logits = model(**batch, use_cache=False).logits
                    summed = loss_sum(logits, labels)
            if PH is not None: tq = _now(device); PH["forward call (all of it)"] += tq - tp; tp = tq
            # FSDP averages across ranks; compensate and normalize across ALL valid tokens
            # in the optimizer update, including uneven lengths and partial final batches.
            (scaled if scaled is not None else summed * (world / global_tokens)).backward()
            if PH is not None: tq = _now(device); PH["backward call (all of it)"] += tq - tp; tp = tq
            if TG is not None:
                TG["on"] = False
                for r_ in TG["layers"].values():
                    r_.pop("_rms", None)
                    for w_ in ("attn", "mlp"):
                        if w_ in r_: r_[w_].pop("_rms", None); r_[w_].pop("_gout", None)
                TG["file"].write(json.dumps({"update": step + 1, "rank": rank, "rows": [i for i in indices if i is not None], "loss_sum": summed.detach().item(),
                                             "targets": int((labels[:, 1:] != -100).sum().item()), "scale": world / global_tokens,
                                             "input_ids": batch["input_ids"].tolist(), "layers": {str(k): v for k, v in sorted(TG["layers"].items())}}) + "\n"); TG["file"].flush()
            running_loss += summed.detach().double()
            del logits, summed, scaled, labels, batch
            # Deliberately no no_sync(): retain sharded gradients during accumulation.
        grad_top = None
        if a.grad_report:
            names, sq = [], []
            for n_, p_ in model.named_parameters():
                if p_.requires_grad and p_.grad is not None:
                    g_ = p_.grad.to_local() if isinstance(p_.grad, DTensor) else p_.grad
                    names.append(canonical(n_).replace("base_model.model.model.language_model.layers.", "L").replace(".base_layer", "")); sq.append(g_.float().pow(2).sum())
            sq = torch.stack(sq); dist.all_reduce(sq)
            order = torch.argsort(sq, descending=True).tolist(); k_ = a.grad_report
            grad_top = {"top": [[names[i], round(sq[i].sqrt().item(), 3)] for i in order[:k_]], "rest": round(sq[order[k_:]].sum().sqrt().item(), 3),
                        "all": round(sq.sum().sqrt().item(), 3)}
        if a.placement == "replicate":
            # one exchange per update, after accumulation and before clipping: the mean over ranks, which with the (world / tokens)
            # factor above is the gradient of the summed loss over ALL rows of the global batch divided by its tokens
            if device.type == "cuda": torch.cuda.synchronize(device)      # the backward's queued kernels are not counted as exchange time
            sync_start = time.perf_counter()
            for p_ in model.parameters():
                if p_.requires_grad:
                    if p_.grad is None: p_.grad = torch.zeros_like(p_)
                    dist.all_reduce(p_.grad); p_.grad.div_(world)
            if device.type == "cuda": torch.cuda.synchronize(device)
            sync_seconds = time.perf_counter() - sync_start
        if step==0 and (a.grads_only or os.getenv("CHECKREF")):
            import re
            ref=torch.load(Path(a.grads_only or os.environ["CHECKREF"])/("rank%d.pt"%rank),weights_only=True,mmap=True,map_location="cpu")
            stats=torch.zeros((60,5),dtype=torch.float64)
            for name,p in model.named_parameters():
                if not p.requires_grad:
                    assert p.grad is None
                    continue
                key=canonical(name)
                i=int(re.search(r"layers\.(\d+)",key)[1])
                g=p.grad.to_local().detach().float().cpu()
                r=ref[key]
                assert g.shape==r.shape
                if ".lora_A." in key:
                    assert not g.count_nonzero().item()
                x=g.flatten().double(); y=r.flatten().double()
                stats[i]+=torch.tensor([x@x,y@y,x@y,x.numel(),1],dtype=torch.float64)
            stats=stats.to(device);dist.all_reduce(stats);checkloss=running_loss.clone();dist.all_reduce(checkloss)
            assert torch.isfinite(stats).all()
            log(json.dumps(dict(event="verified",stats=stats.cpu().tolist(),loss=checkloss.item()/global_tokens,tokens=global_tokens,peak=torch.cuda.max_memory_allocated()/2**30)))
            dist.barrier()
            del ref, x, y, g, r
            if a.grads_only: return
        tp = _now(device) if PH is not None else 0.0
        norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        if isinstance(norm, DTensor):
            norm = norm.full_tensor()
        if PH is not None: tq = _now(device); PH["gradient norm + clipping"] += tq - tp; tp = tq
        if not torch.isfinite(norm).item():
            raise FloatingPointError("Non-finite gradient norm; checkpoint from the previous completed update remains usable")
        optimizer.step()
        if step==1 and os.getenv("CUT","0")!="0":
            changed=[p.grad is not None and bool(p.to_local().detach().count_nonzero().item()) for k,p in model.named_parameters() if ".lora_B." in k]
            log(f"LoRA B shards nonzero after first positive LR update {sum(changed)}/{len(changed)} on rank {rank}")
            assert changed and all(changed)
        optimizer.zero_grad(set_to_none=True)
        if PH is not None:
            tq = _now(device); PH["optimizer step"] += tq - tp
            if prof is not None:
                prof.__exit__(None, None, None)
                dev_t = lambda e: getattr(e, "self_device_time_total", getattr(e, "self_cuda_time_total", 0))
                ev = prof.key_averages(); tot = sum(dev_t(e) for e in ev) or 1
                top = sorted(ev, key=dev_t, reverse=True)[:70]
                log(json.dumps({"event": "profile", "step": step + 1, "device_seconds_all_kernels": tot / 1e6,
                                "kernels": [[e.key[:110], int(e.count), round(dev_t(e) / 1e6, 4), round(e.self_cpu_time_total / 1e6, 4)] for e in top if dev_t(e) > 0],
                                "fsdp_and_comm_cpu_seconds": [[e.key[:80], int(e.count), round(e.cpu_time_total / 1e6, 4)] for e in ev if e.key.startswith("FSDP") or "all_gather" in e.key.lower() or "reduce_scatter" in e.key.lower() or "nccl" in e.key.lower()]}))
                prof = None
            log(json.dumps({"event": "phase", "step": step + 1, "profiled_with_torch_profiler": bool(a.profile_step and step + 1 == a.profile_step),
                            "seconds": {k: round(v, 4) for k, v in sorted(PH.items())}, "calls": dict(PN)}))
        step += 1
        first_row = cursor
        cursor = stop
        seen_tokens += global_tokens
        dist.all_reduce(running_loss)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = torch.tensor(time.perf_counter() - start_time, dtype=torch.float64, device=device)
        dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
        event = {"event": "train", "step": step, "row_start": first_row, "row_stop": cursor,
                 "train/loss": running_loss.item() / global_tokens, "train/lr": update_lr,
                 "train/grad_norm": norm.item(), "train/loss_tokens": global_tokens,
                 "train/seen_loss_tokens": seen_tokens, "train/tokens_per_second": global_tokens / elapsed.item(), "train/step_seconds": elapsed.item()}
        if a.placement == "replicate": event["train/grad_sync_seconds"] = sync_seconds
        if grad_top is not None:
            event["grad_top"] = grad_top
        if device.type == "cuda":
            peak = torch.tensor(torch.cuda.max_memory_allocated(device), dtype=torch.int64, device=device)
            dist.all_reduce(peak, op=dist.ReduceOp.MAX)
            event["train/peak_allocated_GiB"] = peak.item() / 2**30
        if a.compile and step <= 3:
            from torch._dynamo.utils import counters
            event["compile/unique_graphs"] = int(counters["stats"].get("unique_graphs", 0))
            event["compile/recompile_limit_hits"] = sum(v for k, v in counters.get("recompile_limit", {}).items()) if "recompile_limit" in counters else 0
        emit(event)
        if eval_sets and a.eval_steps and step % a.eval_steps == 0:
            emit(evaluate(model, eval_sets, tokenizer, a, device, step))
        stopping = torch.tensor(int(STOP_REQUESTED), device=device)
        dist.all_reduce(stopping, op=dist.ReduceOp.MAX)
        extra=step in [int(v) for v in os.environ.get("EXTRA_SAVES","").split(",") if v]
        if (a.save_steps and step % a.save_steps == 0) or stopping.item() or extra:
            save_checkpoint(model, peft_model, adapter_names, tokenizer, optimizer, a, device,
                            step, cursor, hashes, token_hashes, seen_tokens)
        if stopping.item():
            log("Stop requested: saved at the completed optimizer-update boundary.")
            break
    if eval_sets and (not a.eval_steps or step % a.eval_steps != 0):
        emit(evaluate(model, eval_sets, tokenizer, a, device, step))
    if os.getenv("SAVE_FOR_EVAL"):
        assert step==3 and cursor==48
        torch.save({canonical(k):p.detach().to_local().cpu() for k,p in model.named_parameters() if p.requires_grad},f"probe.{rank}.pt")
        dist.barrier()
    if a.no_final_save:
        log("no final save (--no-final-save)")
        return
    if not a.final_adapter_only:
        save_checkpoint(model, peft_model, adapter_names, tokenizer, optimizer, a, device,
                        step, cursor, hashes, token_hashes, seen_tokens)
    if rank==0:
        from rotate import reserve
        reserve(a.checkpoint_dir,9_000_000_000)
    dist.barrier()
    export_adapter(model, peft_model, adapter_names, tokenizer, Path(a.output_dir) / "final", a)
    if rank == 0:
        (Path(a.output_dir) / "sweep_result.json").write_text(json.dumps({"rank": a.rank, "alpha": a.alpha,
            "lr": a.lr, "warmup": a.warmup, "steps": step, "rows_consumed": cursor,
            "loss_tokens_seen": seen_tokens, "complete_pass": cursor == len(rows)}, indent=2))
    if tracker:
        tracker.finish()
    log(f"Saved PEFT adapter: {a.output_dir}/final")


if __name__ == "__main__":
    main(stage="2048")
