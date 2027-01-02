import argparse
import os
import time
import torch
import torch.distributed as dist
from checkpoints import (
    STAGES,
    restore_from_drive,
    set_drive_dir,
    stage_complete,
    stage_handoff_path,
    stage_paths,
)
from config import Config
from device_utils import amp_dtype, select_device
from export import export_latest_completed_stage
from grpo import train_grpo
from grpo_r2 import train_grpo_r2
from model import Model
from polish import train_polish
from sft import train_sft
from tokenizer import load_tokenizer
from train import _dist_info, train


def _param_count(cfg: Config) -> int:
    with torch.device("meta"):
        return sum(p.numel() for p in Model(cfg).parameters())


def _parse_stages(spec: str) -> list[str]:
    raw = spec.strip().lower()
    if raw in ("all", ""):
        return list(STAGES)
    if raw == "posttrain":
        return ["sft", "grpo", "polish", "grpo_r2"]
    chosen = [s.strip() for s in raw.split(",") if s.strip()]
    invalid = [s for s in chosen if s not in STAGES]
    if invalid:
        raise ValueError(f"Unknown stage(s): {invalid}. Valid: {list(STAGES)}, 'all', 'posttrain'.")
    return [s for s in STAGES if s in chosen]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Superintelligence 1 training & looping experiment runner")
    p.add_argument("--run-dir", type=str, default=None, help="Isolate checkpoints and exports under this directory")
    p.add_argument("--data-dir", type=str, default=None, help="Shared dataset/tokenizer cache directory")
    p.add_argument("--drive-dir", type=str, default=None, help="Optional Google Drive mirror directory for checkpoint sync/restore")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--total-tokens", type=int, default=None)
    p.add_argument("--micro-batch-size", type=int, default=None)
    p.add_argument("--grad-accum-steps", type=int, default=None)
    p.add_argument("--eval-interval", type=int, default=None)
    p.add_argument("--save-interval", type=int, default=None)
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--grad-checkpoint", action="store_true")

    # Looping architecture flags
    p.add_argument("--self-loop-max", type=int, default=None, help="Max self-iterations per layer (1=baseline)")
    p.add_argument("--self-loop-gate-init", type=float, default=None, help="Initial gate bias for self-loop refinement passes (0.0=identity for tanh, 0.5 for sigmoid)")
    p.add_argument("--self-loop-gate", type=str, choices=("tanh", "sigmoid"), default=None, help="Gate nonlinearity for per-layer self-looping")
    p.add_argument("--self-loop-start", type=int, default=None, help="Inclusive start layer for per-layer self-looping")
    p.add_argument("--self-loop-end", type=int, default=None, help="Exclusive end layer for per-layer self-looping (-1=n_layers)")
    p.add_argument("--macro-loops", type=int, default=None, help="Number of core macro loop passes (0=baseline)")
    p.add_argument("--macro-loop-mode", type=str, choices=("fixed", "routed", "recurrent", "recurrent_routed"), default=None, help="Macro loop mode: fixed-core, sequence-consistent routed, prelude-injected recurrent, or prelude-injected recurrent_routed")
    p.add_argument("--macro-loop-start", type=int, default=None, help="Inclusive start layer of recurrent core")
    p.add_argument("--macro-loop-end", type=int, default=None, help="Exclusive end layer of recurrent core (-1=n_layers)")
    p.add_argument("--loop-route-temp", type=float, default=None, help="Initial softmax routing temperature (routed mode)")
    p.add_argument("--loop-route-temp-min", type=float, default=None, help="Final annealed routing temperature (routed mode)")
    p.add_argument("--loop-ponder-coef", type=float, default=None, help="Auxiliary FLOP/depth ponder penalty weight (0.0=disabled)")

    # Post-training step overrides
    p.add_argument("--sft-steps", type=int, default=None)
    p.add_argument("--grpo-steps", type=int, default=None)
    p.add_argument("--polish-steps", type=int, default=None)
    p.add_argument("--grpo-r2-steps", type=int, default=None)

    # Stage control
    p.add_argument("--stages", type=str, default="all", help="Comma-separated stages, 'all', or 'posttrain'")
    p.add_argument("--init-from", type=str, default=None, help="Explicit checkpoint path to seed the first requested stage")
    p.add_argument("--export", action="store_true", help="Export latest completed stage to HF format when done")
    return p


def _apply_args(cfg: Config, args: argparse.Namespace) -> Config:
    if args.run_dir:
        run_root = args.run_dir
        cfg.ckpt_dir = os.path.join(run_root, "checkpoints")
        cfg.export_dir = os.path.join(run_root, "exports")
        cfg.pretrain_output = os.path.join(cfg.ckpt_dir, "pretrain", "latest.pt")
        cfg.sft_output = os.path.join(cfg.ckpt_dir, "sft", "latest.pt")
        cfg.grpo_output = os.path.join(cfg.ckpt_dir, "grpo", "latest.pt")
        cfg.polish_output = os.path.join(cfg.ckpt_dir, "polish", "latest.pt")
        cfg.grpo_r2_output = os.path.join(cfg.ckpt_dir, "grpo_r2", "latest.pt")
    if args.data_dir is not None:
        cfg.data_dir = args.data_dir
    if args.drive_dir is not None:
        cfg.drive_dir = args.drive_dir
    for attr in (
        "seed",
        "total_tokens",
        "micro_batch_size",
        "grad_accum_steps",
        "eval_interval",
        "save_interval",
        "self_loop_max",
        "self_loop_gate_init",
        "self_loop_gate",
        "self_loop_start",
        "self_loop_end",
        "macro_loops",
        "macro_loop_mode",
        "macro_loop_start",
        "macro_loop_end",
        "loop_route_temp",
        "loop_route_temp_min",
        "loop_ponder_coef",
        "sft_steps",
        "grpo_steps",
        "polish_steps",
        "grpo_r2_steps",
    ):
        val = getattr(args, attr, None)
        if val is not None:
            setattr(cfg, attr, val)
    if args.no_compile:
        cfg.compile_model = False
    if args.grad_checkpoint:
        cfg.grad_checkpoint = True
    return cfg


def main(argv: list[str] | None = None):
    args = build_parser().parse_args(argv)
    stages = _parse_stages(args.stages)
    start = time.time()
    rank, world, local_rank, is_ddp = _dist_info()
    is_main = rank == 0
    if torch.cuda.is_available() and is_ddp:
        torch.cuda.set_device(local_rank)
    device = select_device(local_rank, is_ddp)
    precision_dt, precision_on = amp_dtype(device)
    precision_label = str(precision_dt).removeprefix("torch.") if precision_on else "float32"

    cfg = _apply_args(Config(), args)
    if cfg.drive_dir:
        set_drive_dir(cfg.drive_dir)
        if is_main:
            restored = restore_from_drive(cfg, cfg.drive_dir)
            if restored:
                print(f"[drive] restored {len(restored)} file(s) from {cfg.drive_dir}", flush=True)
    if is_ddp:
        dist.barrier()

    tokenizer = load_tokenizer(max_vocab=cfg.vocab_size, data_dir=cfg.data_dir)
    n_params = _param_count(cfg)

    if is_main:
        if cfg.self_loop_max > 1 or cfg.macro_loops > 0:
            loop_parts = []
            if cfg.self_loop_max > 1:
                loop_parts.append(
                    f"self={cfg.self_loop_max}({cfg.self_loop_gate},{cfg.self_loop_start}:{cfg.self_loop_end})"
                )
            if cfg.macro_loops > 0:
                loop_parts.append(f"macro={cfg.macro_loops}({cfg.macro_loop_mode},{cfg.macro_loop_start}:{cfg.macro_loop_end})")
            loop_tag = ",".join(loop_parts)
        else:
            loop_tag = "baseline"
        print(
            f"Initialized: {(time.time() - start) * 1000:.2f} ms | device: {device} ({precision_label}) | world: {world} | "
            f"params: {n_params / 1e6:.2f}M | seed: {cfg.seed} | arch: {loop_tag} | stages: {','.join(stages)}"
        )
        print("―" * 22)

    init_consumed = False

    def _pick_init(stage: str, prev_stage: str | None) -> str | None:
        nonlocal init_consumed
        latest_s, _, _ = stage_paths(cfg, stage)
        if os.path.exists(latest_s):
            return latest_s
        if args.init_from and not init_consumed:
            init_consumed = True
            return args.init_from
        if prev_stage is not None:
            return stage_handoff_path(cfg, prev_stage)
        return cfg.resume_path

    if "pretrain" in stages and not stage_complete(cfg, "pretrain"):
        if is_main:
            print("Stage: pretrain")
        resume = _pick_init("pretrain", None)
        train(cfg, tok=tokenizer, device=device, resume_path=resume)
    elif "pretrain" in stages and args.init_from and not init_consumed:
        init_consumed = True

    if is_ddp:
        dist.barrier()

    post_stages = [
        ("sft", "pretrain", train_sft, True),
        ("grpo", "sft", train_grpo, True),
        ("polish", "grpo", train_polish, False),
        ("grpo_r2", "polish", train_grpo_r2, False),
    ]
    for stage_name, prev_name, runner, supports_ddp in post_stages:
        if stage_name not in stages:
            continue
        if stage_complete(cfg, stage_name):
            if args.init_from and not init_consumed:
                init_consumed = True
            continue
        # Require previous stage to be complete unless explicit --init-from was supplied for this stage
        latest_s, _, _ = stage_paths(cfg, stage_name)
        can_start = (
            os.path.exists(latest_s)
            or (args.init_from is not None and not init_consumed)
            or stage_complete(cfg, prev_name)
            or os.path.exists(stage_handoff_path(cfg, prev_name))
        )
        if not can_start:
            if is_main:
                print(f"[main] stopping before {stage_name}: missing handoff from {prev_name}")
            break
        checkpoint = _pick_init(stage_name, prev_name)
        if supports_ddp:
            if is_main:
                print(f"Stage: {stage_name}")
            runner(cfg, tokenizer, device, checkpoint=checkpoint)
        elif is_main:
            print(f"Stage: {stage_name}")
            runner(cfg, tokenizer, device, checkpoint=checkpoint)
        if is_ddp:
            dist.barrier()

    if is_main:
        if all(stage_complete(cfg, s) for s in stages):
            print(f"Stage: done ({','.join(stages)})")

        if args.export:
            export_latest_completed_stage(cfg)

    if is_ddp and dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
