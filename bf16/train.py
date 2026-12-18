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

    def fa2_hybrid(module, query, key, value, attention_mask, dropout=0.0, scaling=None, sliding_window=None, softcap=None, **kwargs):
        if sliding_window is not None and query.shape[-1] <= 256:
            out = flash_attn_func(query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2), dropout_p=dropout,
                                  softmax_scale=scaling, causal=True, window_size=(sliding_window - 1, 0),
                                  softcap=0.0 if softcap is None else softcap)
            return out, None
        return sdpa_attention_forward(module, query, key, value, None, dropout=dropout, scaling=scaling, is_causal=True, **kwargs)

    AttentionInterface.register("fa2_hybrid", fa2_hybrid)
    AttentionMaskInterface.register("fa2_hybrid", lambda *args, **kwargs: None)
    return source


class TextLoss(torch.nn.Module):
    """FSDP root for text training: the text model to its final hidden states, then the summed next-token loss in chunks of
    positions. Per chunk: lm_head (bf16) -> Gemma's final-logit softcap (bf16, same ops as Gemma4ForConditionalGeneration)
    -> fp32 cross-entropy; each chunk is recomputed in backward, so no [B, L, 262144] logits tensor is ever kept."""
    def __init__(self, peft_model, chunk):
        super().__init__()
        self.peft = peft_model
        self.chunk = chunk
        self.cap = peft_model.base_model.model.config.get_text_config().final_logit_softcapping

    def forward(self, input_ids, attention_mask, labels):
        top = self.peft.base_model.model
        hidden = top.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False, return_dict=True).last_hidden_state
        weight = top.lm_head.weight
        h = hidden[:, :-1].reshape(-1, hidden.shape[-1]); y = labels[:, 1:].reshape(-1)
        total = hidden.new_zeros((), dtype=torch.float32)
        for start in range(0, h.shape[0], self.chunk):
            total = total + torch.utils.checkpoint.checkpoint(self._chunk_loss, h[start:start + self.chunk], y[start:start + self.chunk], weight, use_reentrant=False)
        return total

    def _chunk_loss(self, h, y, weight):
        logits = F.linear(h, weight)
        if self.cap is not None:                       # the same three ops as Gemma4ForConditionalGeneration.forward
            logits = logits / self.cap
            logits = torch.tanh(logits)
            logits = logits * self.cap
        return F.cross_entropy(logits.float(), y, ignore_index=-100, reduction="sum")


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
    dtype = torch.float32 if a.cpu_test else torch.bfloat16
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
    adapter_names = sorted(n for n, p in peft_model.named_parameters() if p.requires_grad)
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
            checkpoint_wrapper_fn=functools.partial(checkpoint_wrapper, checkpoint_impl=CheckpointImpl.NO_REENTRANT),
            check_fn=lambda module: isinstance(module, decoder_class) and module.self_attn.layer_idx not in no_ckpt)
    else:
        log("activation checkpointing OFF")
    mesh = init_device_mesh(device.type, (dist.get_world_size(),))
    mp = None if a.cpu_test else MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    kw = {"mesh": mesh, "reshard_after_forward": True}
    if mp is not None:
        kw["mp_policy"] = mp
    for module in peft_model.modules():
        if isinstance(module, decoder_class):
            module.to(device)
            fully_shard(module, **kw)
    if a.chunked_loss:
        model = TextLoss(peft_model, a.chunked_loss)
        model.to(device)
        fully_shard(model, **kw)
    else:
        peft_model.to(device)
        fully_shard(peft_model, **kw)
        model = peft_model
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
        temporary.mkdir(parents=True)
    dist.barrier()
    # Save RNG before export; restore it after resume so checkpoint work is transparent.
    model_sd, optim_sd = get_state_dict(model, optimizer, options=StateDictOptions(ignore_frozen_params=True))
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
    model, peft_model, adapter_names = build_model(a, device)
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
    if eval_sets:
        emit(evaluate(model, eval_sets, tokenizer, a, device, step))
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
        for indices in micro_indices(cursor, stop, world, rank, a.micro_batch, accumulation):
            batch = collate(rows, indices, tokenizer.pad_token_id, device,
                            torch.float32 if a.cpu_test else torch.bfloat16, a.max_length if a.pad_to_max else None)
            labels = batch.pop("labels")
            if a.chunked_loss:
                summed = model(batch["input_ids"], batch["attention_mask"], labels)
                logits = None
            else:
                logits = model(**batch, use_cache=False).logits
                summed = loss_sum(logits, labels)
            # FSDP averages across ranks; compensate and normalize across ALL valid tokens
            # in the optimizer update, including uneven lengths and partial final batches.
            (summed * (world / global_tokens)).backward()
            running_loss += summed.detach().double()
            del logits, summed, labels, batch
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
        norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        if isinstance(norm, DTensor):
            norm = norm.full_tensor()
        if not torch.isfinite(norm).item():
            raise FloatingPointError("Non-finite gradient norm; checkpoint from the previous completed update remains usable")
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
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
                 "train/seen_loss_tokens": seen_tokens, "train/tokens_per_second": global_tokens / elapsed.item()}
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
        if (a.save_steps and step % a.save_steps == 0) or stopping.item():
            save_checkpoint(model, peft_model, adapter_names, tokenizer, optimizer, a, device,
                            step, cursor, hashes, token_hashes, seen_tokens)
        if stopping.item():
            log("Stop requested: saved at the completed optimizer-update boundary.")
            break
    if eval_sets and (not a.eval_steps or step % a.eval_steps != 0):
        emit(evaluate(model, eval_sets, tokenizer, a, device, step))
    if a.no_final_save:
        log("no final save (--no-final-save)")
        return
    if not a.final_adapter_only:
        save_checkpoint(model, peft_model, adapter_names, tokenizer, optimizer, a, device,
                        step, cursor, hashes, token_hashes, seen_tokens)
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
