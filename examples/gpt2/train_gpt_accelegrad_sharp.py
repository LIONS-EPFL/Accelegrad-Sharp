"""AcceleGrad# training on GPT-2-tokenized FineWeb.
Model and data loading adapted from KellerJordan/modded-nanogpt.
"""

import argparse
from contextlib import nullcontext
from dataclasses import asdict, dataclass, fields
import glob
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import uuid

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from accelegrad_sharp import AcceleGradSharp


class Rotary(torch.nn.Module):

    def __init__(self, dim, base=10000):
        super().__init__()
        self.inv_freq = 1.0 / base ** (torch.arange(0, dim, 2).float() / dim)
        self.seq_len_cached = None
        self.cos_cached = None
        self.sin_cached = None

    def forward(self, x):
        seq_len = x.shape[1]
        if self.inv_freq.device != x.device:
            self.inv_freq = self.inv_freq.to(x.device)
        if seq_len != self.seq_len_cached:
            self.seq_len_cached = seq_len
            t = torch.arange(seq_len, device=x.device).type_as(self.inv_freq)
            freqs = torch.outer(t, self.inv_freq).to(x.device)
            self.cos_cached = freqs.cos().bfloat16()
            self.sin_cached = freqs.sin().bfloat16()
        return (self.cos_cached[None, :, None, :], self.sin_cached[None, :, None, :])


def apply_rotary_emb(x, cos, sin):
    assert x.ndim == 4
    d = x.shape[3] // 2
    x1 = x[..., :d]
    x2 = x[..., d:]
    y1 = x1 * cos + x2 * sin
    y2 = x1 * -sin + x2 * cos
    return torch.cat([y1, y2], 3).type_as(x)


class CausalSelfAttention(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = self.n_embd // self.n_head
        assert self.n_embd % self.n_head == 0
        self.c_q = nn.Linear(self.n_embd, self.n_embd, bias=False)
        self.c_k = nn.Linear(self.n_embd, self.n_embd, bias=False)
        self.c_v = nn.Linear(self.n_embd, self.n_embd, bias=False)
        self.c_proj = nn.Linear(self.n_embd, self.n_embd, bias=False)
        self.c_proj.weight.data.zero_()
        self.rotary = Rotary(self.head_dim)

    def forward(self, x):
        B, T, C = x.size()
        q = self.c_q(x).view(B, T, self.n_head, self.head_dim)
        k = self.c_k(x).view(B, T, self.n_head, self.head_dim)
        v = self.c_v(x).view(B, T, self.n_head, self.head_dim)
        cos, sin = self.rotary(q)
        q, k = (F.rms_norm(q, (q.size(-1),)), F.rms_norm(k, (k.size(-1),)))
        q, k = (apply_rotary_emb(q, cos, sin), apply_rotary_emb(k, cos, sin))
        y = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True
        )
        y = y.transpose(1, 2).contiguous().view_as(x)
        y = self.c_proj(y)
        return y


class MLP(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=False)
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=False)
        self.c_proj.weight.data.zero_()

    def forward(self, x):
        x = self.c_fc(x)
        x = (math.sqrt(2) * F.relu(x)).square()
        x = self.c_proj(x)
        return x


class Block(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.attn = CausalSelfAttention(config)
        self.mlp = MLP(config)

    def forward(self, x):
        x = x + self.attn(F.rms_norm(x, (x.size(-1),)))
        x = x + self.mlp(F.rms_norm(x, (x.size(-1),)))
        return x


@dataclass
class GPTConfig:
    vocab_size: int = 50304
    n_layer: int = 12
    n_head: int = 6
    n_embd: int = 768


class GPT(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.transformer = nn.ModuleDict(
            dict(
                wte=nn.Embedding(config.vocab_size, config.n_embd),
                h=nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            )
        )
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.transformer.wte.weight = self.lm_head.weight

    def forward(self, idx, targets=None, return_logits=True):
        x = self.transformer.wte(idx)
        for block in self.transformer.h:
            x = block(x)
        x = F.rms_norm(x, (x.size(-1),))
        if targets is not None:
            logits = self.lm_head(x)
            logits = logits.float()
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1
            )
        else:
            logits = self.lm_head(x[:, [-1], :])
            logits = logits.float()
            loss = None
        if not return_logits:
            logits = None
        return (logits, loss)


def _peek_data_shard(filename):
    with open(filename, "rb") as f:
        header = np.frombuffer(f.read(256 * 4), dtype=np.int32)
    if header[0] != 20240520:
        print("ERROR: magic number mismatch in the data .bin file!")
        print("---> HINT: Are you passing in a correct file with --input_bin?")
        print(
            "---> HINT: Dataset encoding changed recently, re-run data prepro or refer again to README"
        )
        print(
            "---> HINT: For example re-run: `python dev/data/tinyshakespeare.py`, then re-try"
        )
        exit(1)
    assert header[1] == 1, "unsupported version"
    ntok = header[2]
    return ntok


def _load_data_shard(filename):
    with open(filename, "rb") as f:
        header = np.frombuffer(f.read(256 * 4), dtype=np.int32)
        assert header[0] == 20240520, "magic number mismatch in the data .bin file"
        assert header[1] == 1, "unsupported version"
        ntok = header[2]
        tokens = np.frombuffer(f.read(), dtype=np.uint16)
    assert len(tokens) == ntok, "number of tokens read does not match header?"
    return tokens


class DistributedDataLoader:

    def __init__(self, filename_pattern, B, T, process_rank, num_processes):
        self.process_rank = process_rank
        self.num_processes = num_processes
        self.B = B
        self.T = T
        self.files = sorted(glob.glob(filename_pattern))
        assert (
            len(self.files) > 0
        ), f"did not find any files that match the pattern {filename_pattern}"
        ntok_total = 0
        for fname in self.files:
            shard_ntok = _peek_data_shard(fname)
            assert shard_ntok >= num_processes * B * T + 1
            ntok_total += int(shard_ntok)
        self.ntok_total = ntok_total
        self.reset()

    def reset(self):
        self.current_shard = 0
        self.current_position = self.process_rank * self.B * self.T
        self.tokens = _load_data_shard(self.files[self.current_shard])

    def advance(self):
        self.current_shard = (self.current_shard + 1) % len(self.files)
        self.current_position = self.process_rank * self.B * self.T
        self.tokens = _load_data_shard(self.files[self.current_shard])

    def next_batch(self):
        B = self.B
        T = self.T
        buf = self.tokens[self.current_position : self.current_position + B * T + 1]
        buf = torch.tensor(buf.astype(np.int32), dtype=torch.long)
        x = buf[:-1].view(B, T)
        y = buf[1:].view(B, T)
        self.current_position += B * T * self.num_processes
        if self.current_position + (B * T * self.num_processes + 1) > len(self.tokens):
            self.advance()
        return (x.cuda(), y.cuda())


@dataclass
class Hyperparameters:
    input_bin: str = str(
        Path(__file__).resolve().parent / "data/fineweb10B/fineweb_train_*.bin"
    )
    input_val_bin: str = str(
        Path(__file__).resolve().parent / "data/fineweb10B/fineweb_val_*.bin"
    )
    seed: int = 42
    n_layer: int = 3
    n_head: int = 10
    n_embd: int = 1280
    batch_size: int = 512
    device_batch_size: int = 64
    sequence_length: int = 1024
    num_iterations: int = 10100
    learning_rate: float = 0.00036
    warmup_iters: int = 0
    warmdown_iters: int = 1
    scale: float = 50.0
    last_scale: float = 3000.0
    val_loss_every: int = 125
    val_tokens: int = 10485760
    save_every: int = 0
    compile: bool = True
    log_root: str = str(Path(__file__).resolve().parent / "logs")


def coupling_alpha(t):
    return 1.0 if t <= 1 else (t + 4) / 7.0


def build_optimizer(model, args):
    groups = [
        dict(
            params=model.transformer.h.parameters(),
            norm="Spectral",
            scale=args.scale,
            norm_kwargs={},
        ),
        dict(
            params=model.lm_head.parameters(),
            norm="Sign",
            scale=args.last_scale,
            norm_kwargs={},
        ),
    ]
    return AcceleGradSharp(
        groups, lr=args.learning_rate, alpha_schedule=coupling_alpha,
        geometry_mode="clipped", geometry_clip=1.0,
        accumulator_init=0.0, accumulation_power=0.0,
        anchor_eps=1e-8, ns_steps=1,
    )


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in fields(Hyperparameters):
        names = list(
            dict.fromkeys(["--" + field.name.replace("_", "-"), "--" + field.name])
        )
        if field.type is bool:
            parser.add_argument(
                *names, default=field.default, action=argparse.BooleanOptionalAction
            )
        else:
            parser.add_argument(*names, type=field.type, default=field.default)
    args = parser.parse_args()
    if args.num_iterations < 1 or args.batch_size < 1 or args.device_batch_size < 1:
        parser.error("iterations and batch sizes must be positive")
    if (
        not 0 <= args.warmdown_iters <= args.num_iterations
        or not 0 <= args.warmup_iters <= args.num_iterations
    ):
        parser.error("warmup/warmdown must be between zero and num_iterations")
    if args.n_embd % args.n_head or (args.n_embd // args.n_head) % 2:
        parser.error("head dimension must be an even integer")
    return args


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Training requires CUDA; launch with torchrun")
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    B, T = args.device_batch_size, args.sequence_length
    assert args.batch_size % (B * world_size) == 0
    assert args.val_tokens > 0 and args.val_tokens % (B * T * world_size) == 0
    accumulation_steps = args.batch_size // (B * world_size)
    val_steps = args.val_tokens // (B * T * world_size)
    train_loader = DistributedDataLoader(args.input_bin, B, T, rank, world_size)
    val_loader = DistributedDataLoader(args.input_val_bin, B, T, rank, world_size)
    raw_model = GPT(
        GPTConfig(n_layer=args.n_layer, n_head=args.n_head, n_embd=args.n_embd)
    ).cuda()
    optimizer = build_optimizer(raw_model, args)
    optimizer.init_states()
    model = torch.compile(raw_model) if args.compile else raw_model
    model = DDP(model, device_ids=[local_rank])

    def multiplier(it):
        if it < args.warmup_iters:
            return (it + 1) / args.warmup_iters
        if args.warmdown_iters and it >= args.num_iterations - args.warmdown_iters:
            return (args.num_iterations - it) / args.warmdown_iters
        return 1.0

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)
    run_dir = None
    if rank == 0:
        run_dir = Path(args.log_root) / f"seed{args.seed}_{uuid.uuid4().hex[:12]}"
        run_dir.mkdir(parents=True)
        metadata = vars(args) | {
            "world_size": world_size,
            "accumulation_steps": accumulation_steps,
            "parameter_count": sum(p.numel() for p in raw_model.parameters()),
            "torch_version": str(torch.__version__),
            "cuda_version": torch.version.cuda,
            "device": torch.cuda.get_device_name(),
            "readout": "query_x",
        }
        (run_dir / "config.json").write_text(json.dumps(metadata, indent=2) + "\n")
        print(json.dumps(metadata, indent=2), flush=True)

    def log(record):
        if rank == 0:
            print(json.dumps(record), flush=True)
            with (run_dir / "metrics.jsonl").open("a") as f:
                f.write(json.dumps(record) + "\n")

    # Prefetch the first batch, then reset the loader for the training loop.
    x, y = train_loader.next_batch()
    train_loader.reset()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for step in range(args.num_iterations + 1):
        last = step == args.num_iterations
        if last or (args.val_loss_every > 0 and step % args.val_loss_every == 0):
            model.eval()
            val_loader.reset()
            val_loss = torch.zeros((), device="cuda")
            # Validation tracks gradients through the compiled forward; losses are detached below.
            for _ in range(val_steps):
                xv, yv = val_loader.next_batch()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    _, loss = model(xv, yv, return_logits=False)
                val_loss += loss.detach()
                del loss
            dist.all_reduce(val_loss, op=dist.ReduceOp.SUM)
            val_loss /= val_steps * world_size
            log({"step": step, "val_loss": val_loss.item(), "readout": "query_x"})
        if rank == 0 and (
            last or (args.save_every > 0 and step % args.save_every == 0)
        ):
            torch.save(
                {
                    "step": step,
                    "model": raw_model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "args": vars(args),
                },
                run_dir / f"step{step:06d}.pt",
            )
        if last:
            if rank == 0:
                (run_dir / "result.json").write_text(
                    json.dumps(
                        {
                            "seed": args.seed,
                            "step": step,
                            "val_loss": val_loss.item(),
                            "readout": "query_x",
                        },
                        indent=2,
                    )
                    + "\n"
                )
            break
        model.train()
        train_loss = torch.zeros((), device="cuda")
        for microstep in range(accumulation_steps):
            sync = (
                model.no_sync() if microstep < accumulation_steps - 1 else nullcontext()
            )
            # no_sync must cover both the forward and backward passes.
            with sync:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    _, loss = model(x, y, return_logits=False)
                train_loss += loss.detach() / accumulation_steps
                x, y = train_loader.next_batch()
                loss.backward()
        for p in raw_model.parameters():
            if p.grad is not None:
                p.grad.div_(accumulation_steps)
        optimizer.step()
        scheduler.step()
        model.zero_grad(set_to_none=True)
        dist.all_reduce(train_loss, op=dist.ReduceOp.SUM)
        torch.cuda.synchronize()
        log(
            {
                "step": step + 1,
                "train_loss": (train_loss / world_size).item(),
                "elapsed_seconds": time.perf_counter() - start,
            }
        )
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
