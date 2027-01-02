"""Modal training & evaluation runner for Superintelligence-1.

Supports:
  - smoke:     Quick 1x H100 sanity check (CUDA, bf16, FlexAttention, compiled parity)
  - pretrain:  1x H100 or 4x H100 DDP pretraining
  - posttrain: 1x H100 post-training (sft,grpo[,polish,grpo_r2]) + HF export
  - eval:      1x H100 auto-export + lm_eval & reasoning benchmark eval
  - full:      Cheap CPU orchestrator running pretrain (1x or 4x H100) ->
               posttrain (1x H100) -> eval (1x H100), releasing 4x H100 immediately
               after pretraining completes.

Examples:
  .venv/bin/modal run modal_run.py --mode smoke
  .venv/bin/modal run --detach modal_run.py --mode full --run-name 1b_recurrent_s1337 \
      --pretrain-gpus 4 --total-tokens 1000000000 \
      --extra-args "--macro-loops 1 --macro-loop-mode recurrent --macro-loop-start 4 --macro-loop-end 16"
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import modal

APP_DIR = "/app"
RUNS_MOUNT = "/vol/runs"
CACHE_MOUNT = "/vol/cache"
DATA_DIR = f"{CACHE_MOUNT}/data"
EVALS_DIR = f"{RUNS_MOUNT}/evals"

app = modal.App("superintelligence-1")

runs_vol = modal.Volume.from_name("si1-runs", create_if_missing=True, version=2)
cache_vol = modal.Volume.from_name("si1-cache", create_if_missing=True, version=2)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("build-essential", "git")
    .uv_pip_install(
        "torch",
        "transformers",
        "datasets",
        "tokenizers",
        "accelerate",
        "safetensors",
        "huggingface-hub",
        "hf-transfer",
        "tqdm",
        "numpy",
        "pyarrow",
        "lm-eval",
    )
    .env(
        {
            "HF_HOME": f"{CACHE_MOUNT}/hf",
            "HF_DATASETS_CACHE": f"{CACHE_MOUNT}/hf/datasets",
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "TORCHINDUCTOR_CACHE_DIR": f"{CACHE_MOUNT}/inductor",
            "TRITON_CACHE_DIR": f"{CACHE_MOUNT}/triton",
            "PYTHONUNBUFFERED": "1",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    .add_local_dir(
        ".",
        remote_path=APP_DIR,
        ignore=[
            ".git",
            ".venv",
            "__pycache__",
            "runs",
            "data",
            "evals",
            "*.pt",
            "*.safetensors",
            "*.bin",
            "*.pyc",
        ],
    )
)

VOLUMES = {
    RUNS_MOUNT: runs_vol,
    CACHE_MOUNT: cache_vol,
}


def _ensure_dirs() -> None:
    for path in (
        RUNS_MOUNT,
        EVALS_DIR,
        DATA_DIR,
        f"{CACHE_MOUNT}/hf",
        f"{CACHE_MOUNT}/hf/datasets",
        f"{CACHE_MOUNT}/inductor",
        f"{CACHE_MOUNT}/triton",
    ):
        os.makedirs(path, exist_ok=True)


def _run_cmd(cmd: list[str], cwd: str = APP_DIR) -> None:
    print(">>>", " ".join(shlex.quote(c) for c in cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def _ensure_app_path() -> None:
    if APP_DIR not in sys.path:
        sys.path.insert(0, APP_DIR)


def _commit_volumes() -> None:
    try:
        runs_vol.commit()
    finally:
        cache_vol.commit()


def _export_if_needed(run_name: str, stage: str, kind: str = "best") -> str | None:
    _ensure_app_path()
    from export import export_checkpoint

    ckpt_path = f"{RUNS_MOUNT}/{run_name}/checkpoints/{stage}/{kind}.pt"
    out_dir = f"{RUNS_MOUNT}/{run_name}/exports/{stage}/{kind}"
    if not os.path.exists(ckpt_path):
        print(f"[export] checkpoint not found, skipping: {ckpt_path}", flush=True)
        return None
    if os.path.exists(os.path.join(out_dir, "config.json")):
        print(f"[export] already exported: {out_dir}", flush=True)
        return out_dir
    print(f"[export] exporting {ckpt_path} -> {out_dir}", flush=True)
    export_checkpoint(ckpt_path, out_dir)
    return out_dir


def _build_pretrain_cmd(
    *,
    launcher: list[str],
    run_name: str,
    seed: int,
    total_tokens: int,
    micro_batch_size: int,
    grad_accum_steps: int,
    extra_args: str,
    eval_interval: int,
    save_interval: int,
) -> list[str]:
    cmd = [
        *launcher,
        "main.py",
        "--run-dir",
        f"{RUNS_MOUNT}/{run_name}",
        "--data-dir",
        DATA_DIR,
        "--seed",
        str(seed),
        "--total-tokens",
        str(total_tokens),
        "--micro-batch-size",
        str(micro_batch_size),
        "--grad-accum-steps",
        str(grad_accum_steps),
        "--stages",
        "pretrain",
        "--eval-interval",
        str(eval_interval),
        "--save-interval",
        str(save_interval),
    ]
    if extra_args.strip():
        cmd.extend(shlex.split(extra_args))
    return cmd


@app.function(
    image=image,
    gpu="H100",
    cpu=4.0,
    memory=16384,
    timeout=1200,
    volumes=VOLUMES,
)
def smoke_test() -> dict:
    runs_vol.reload()
    cache_vol.reload()
    _ensure_dirs()
    try:
        _run_cmd(["nvidia-smi"])
        _ensure_app_path()
        import torch
        import torch.nn.functional as F
        from config import Config
        from model import Model, _HAS_FLEX_ATTENTION

        device = torch.device("cuda")
        torch.set_float32_matmul_precision("high")
        cfg = Config(
            macro_loops=1,
            macro_loop_mode="recurrent",
            macro_loop_start=4,
            macro_loop_end=16,
            grad_checkpoint=False,
        )
        print(
            f"[smoke] torch={torch.__version__} | cuda={torch.version.cuda} | "
            f"gpu={torch.cuda.get_device_name(0)} | bf16={torch.cuda.is_bf16_supported()} | "
            f"flex_attention={_HAS_FLEX_ATTENTION}",
            flush=True,
        )
        torch.manual_seed(0)
        model = Model(cfg).to(device)
        n_params = sum(p.numel() for p in model.parameters())
        x = torch.randint(0, cfg.vocab_size, (2, 256), device=device)
        y = torch.randint(0, cfg.vocab_size, (2, 256), device=device)

        model.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            eager_logits = model(x)
            eager_loss = float(F.cross_entropy(eager_logits.view(-1, eager_logits.size(-1)), y.view(-1)).item())

        model.train()
        compiled = torch.compile(model)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            comp_logits = compiled(x)
            comp_loss_t = F.cross_entropy(comp_logits.view(-1, comp_logits.size(-1)), y.view(-1))
            comp_loss = float(comp_loss_t.item())
        comp_loss_t.backward()

        max_diff = float((comp_logits.detach().float() - eager_logits.detach().float()).abs().max().item())
        loss_diff = abs(comp_loss - eager_loss)
        status = {
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0),
            "bf16": bool(torch.cuda.is_bf16_supported()),
            "flex_attention": bool(_HAS_FLEX_ATTENTION),
            "params": int(n_params),
            "eager_loss": eager_loss,
            "comp_loss": comp_loss,
            "loss_diff": loss_diff,
            "max_diff": max_diff,
            "parity_ok": loss_diff < 0.1,
        }
        print(f"[smoke] {json.dumps(status, indent=2)}", flush=True)
        if not status["parity_ok"]:
            raise RuntimeError(f"Smoke parity check failed: loss_diff={loss_diff:.4f}, max_diff={max_diff:.4f}")

        marker = Path(RUNS_MOUNT) / "_smoke_ok.txt"
        marker.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        return status
    finally:
        _commit_volumes()


@app.function(
    image=image,
    gpu="H100",
    cpu=8.0,
    memory=32768,
    timeout=86400,
    volumes=VOLUMES,
)
def pretrain_1gpu(
    run_name: str,
    seed: int = 1337,
    total_tokens: int = 1_000_000_000,
    micro_batch_size: int = 16,
    grad_accum_steps: int = 4,
    extra_args: str = "",
    eval_interval: int = 500,
    save_interval: int = 500,
) -> str:
    runs_vol.reload()
    cache_vol.reload()
    _ensure_dirs()
    try:
        cmd = _build_pretrain_cmd(
            launcher=["python"],
            run_name=run_name,
            seed=seed,
            total_tokens=total_tokens,
            micro_batch_size=micro_batch_size,
            grad_accum_steps=grad_accum_steps,
            extra_args=extra_args,
            eval_interval=eval_interval,
            save_interval=save_interval,
        )
        _run_cmd(cmd)
        return f"{RUNS_MOUNT}/{run_name}"
    finally:
        _commit_volumes()


@app.function(
    image=image,
    gpu="H100:4",
    cpu=16.0,
    memory=131072,
    timeout=86400,
    volumes=VOLUMES,
)
def pretrain_4gpu(
    run_name: str,
    seed: int = 1337,
    total_tokens: int = 1_000_000_000,
    micro_batch_size: int = 16,
    grad_accum_steps: int = 4,
    extra_args: str = "",
    eval_interval: int = 500,
    save_interval: int = 500,
) -> str:
    runs_vol.reload()
    cache_vol.reload()
    _ensure_dirs()
    try:
        cmd = _build_pretrain_cmd(
            launcher=["torchrun", "--standalone", "--nproc_per_node=4"],
            run_name=run_name,
            seed=seed,
            total_tokens=total_tokens,
            micro_batch_size=micro_batch_size,
            grad_accum_steps=grad_accum_steps,
            extra_args=extra_args,
            eval_interval=eval_interval,
            save_interval=save_interval,
        )
        _run_cmd(cmd)
        return f"{RUNS_MOUNT}/{run_name}"
    finally:
        _commit_volumes()


@app.function(
    image=image,
    gpu="H100",
    cpu=8.0,
    memory=32768,
    timeout=86400,
    volumes=VOLUMES,
)
def posttrain_1gpu(
    run_name: str,
    seed: int = 1337,
    posttrain_stages: str = "sft,grpo",
    extra_args: str = "",
    export_stages: str = "pretrain,sft",
    micro_batch_size: int = 16,
    grad_accum_steps: int = 4,
) -> str:
    runs_vol.reload()
    cache_vol.reload()
    _ensure_dirs()
    try:
        cmd = [
            "python",
            "main.py",
            "--run-dir",
            f"{RUNS_MOUNT}/{run_name}",
            "--data-dir",
            DATA_DIR,
            "--seed",
            str(seed),
            "--micro-batch-size",
            str(micro_batch_size),
            "--grad-accum-steps",
            str(grad_accum_steps),
            "--stages",
            posttrain_stages,
            "--export",
        ]
        if extra_args.strip():
            cmd.extend(shlex.split(extra_args))
        _run_cmd(cmd)
        for stage in [s.strip() for s in export_stages.split(",") if s.strip()]:
            _export_if_needed(run_name, stage, kind="best")
        return f"{RUNS_MOUNT}/{run_name}"
    finally:
        _commit_volumes()


@app.function(
    image=image,
    gpu="H100",
    cpu=8.0,
    memory=32768,
    timeout=7200,
    volumes=VOLUMES,
)
def eval_1gpu(
    run_name: str,
    stage: str = "grpo",
    kind: str = "best",
    output_name: str = "",
    batch_size: int = 64,
    skip_reasoning: bool = False,
    skip_lm_eval: bool = False,
    maj_k: int = 1,
) -> dict:
    runs_vol.reload()
    cache_vol.reload()
    _ensure_dirs()
    try:
        export_dir = _export_if_needed(run_name, stage, kind=kind)
        if export_dir is None:
            raise FileNotFoundError(
                f"Cannot evaluate {run_name}/{stage}/{kind}: checkpoint not found under {RUNS_MOUNT}"
            )
        out_name = output_name.strip() or f"{run_name}_{stage}_{kind}"
        out_json = f"{EVALS_DIR}/{out_name}.json"
        cmd = [
            "python",
            "eval_benchmarks.py",
            "--model",
            export_dir,
            "--output",
            out_json,
            "--batch-size",
            str(batch_size),
        ]
        if skip_reasoning:
            cmd.append("--skip-reasoning")
        if skip_lm_eval:
            cmd.append("--skip-lm-eval")
        if maj_k > 1:
            cmd.extend(["--maj-k", str(maj_k)])
        _run_cmd(cmd)
        with open(out_json, encoding="utf-8") as f:
            result = json.load(f)
        print(f"[eval] saved {out_json}:\n{json.dumps(result, indent=2)}", flush=True)
        return result
    finally:
        _commit_volumes()


@app.function(
    image=image,
    cpu=0.5,
    memory=512,
    timeout=86400,
)
def run_pipeline(
    run_name: str,
    pretrain_gpus: int = 4,
    seed: int = 1337,
    total_tokens: int = 1_000_000_000,
    micro_batch_size: int = 16,
    grad_accum_steps: int = 4,
    eval_interval: int = 500,
    save_interval: int = 500,
    posttrain_stages: str = "sft,grpo",
    extra_args: str = "",
    eval_stage: str = "grpo",
    eval_kind: str = "best",
    eval_name: str = "",
    eval_batch_size: int = 64,
    skip_reasoning: bool = False,
    skip_lm_eval: bool = False,
    maj_k: int = 1,
    run_eval: bool = True,
    export_stages: str = "pretrain,sft",
    skip_pretrain: bool = False,
) -> dict:
    if skip_pretrain:
        run_dir = f"{RUNS_MOUNT}/{run_name}"
        print(f"[pipeline] skipping pretrain for {run_name}", flush=True)
    else:
        pretrain_fn = pretrain_4gpu if pretrain_gpus == 4 else pretrain_1gpu
        print(f"[pipeline] starting pretrain on {pretrain_gpus}x H100 for {run_name}", flush=True)
        run_dir = pretrain_fn.remote(
            run_name=run_name,
            seed=seed,
            total_tokens=total_tokens,
            micro_batch_size=micro_batch_size,
            grad_accum_steps=grad_accum_steps,
            extra_args=extra_args,
            eval_interval=eval_interval,
            save_interval=save_interval,
        )
    summary: dict = {"run_dir": run_dir}

    if posttrain_stages.strip():
        print(f"[pipeline] starting posttrain ({posttrain_stages}) on 1x H100 for {run_name}", flush=True)
        posttrain_1gpu.remote(
            run_name=run_name,
            seed=seed,
            posttrain_stages=posttrain_stages,
            extra_args=extra_args,
            export_stages=export_stages,
            micro_batch_size=micro_batch_size,
            grad_accum_steps=grad_accum_steps,
        )

    if run_eval:
        print(f"[pipeline] starting eval ({eval_stage}/{eval_kind}) on 1x H100 for {run_name}", flush=True)
        summary["eval"] = eval_1gpu.remote(
            run_name=run_name,
            stage=eval_stage,
            kind=eval_kind,
            output_name=eval_name,
            batch_size=eval_batch_size,
            skip_reasoning=skip_reasoning,
            skip_lm_eval=skip_lm_eval,
            maj_k=maj_k,
        )

    print(f"[pipeline] complete for {run_name}", flush=True)
    return summary


@app.local_entrypoint()
def main(
    mode: str = "smoke",
    run_name: str = "1b_test_s1337",
    pretrain_gpus: int = 4,
    seed: int = 1337,
    total_tokens: int = 1_000_000_000,
    micro_batch_size: int = 16,
    grad_accum_steps: int = 4,
    eval_interval: int = 500,
    save_interval: int = 500,
    posttrain_stages: str = "sft,grpo",
    extra_args: str = "",
    eval_stage: str = "grpo",
    eval_kind: str = "best",
    eval_name: str = "",
    eval_batch_size: int = 64,
    skip_reasoning: bool = False,
    skip_lm_eval: bool = False,
    maj_k: int = 1,
    run_eval: bool = True,
    export_stages: str = "pretrain,sft",
    skip_pretrain: bool = False,
    spawn: bool = False,
) -> None:
    valid_modes = ("smoke", "pretrain", "posttrain", "eval", "full")
    if mode not in valid_modes:
        raise ValueError(f"Invalid mode={mode!r}. Expected one of {valid_modes}.")
    if pretrain_gpus not in (1, 4):
        raise ValueError(f"Invalid pretrain_gpus={pretrain_gpus!r}. Expected 1 or 4.")

    def _dispatch(fn, **kwargs):
        if spawn:
            call = fn.spawn(**kwargs)
            print(f"Spawned FunctionCall: {call.object_id}")
            return None
        return fn.remote(**kwargs)

    if mode == "smoke":
        res = _dispatch(smoke_test)
        if res is not None:
            print(json.dumps(res, indent=2))
        return

    if mode == "pretrain":
        fn = pretrain_4gpu if pretrain_gpus == 4 else pretrain_1gpu
        res = _dispatch(
            fn,
            run_name=run_name,
            seed=seed,
            total_tokens=total_tokens,
            micro_batch_size=micro_batch_size,
            grad_accum_steps=grad_accum_steps,
            extra_args=extra_args,
            eval_interval=eval_interval,
            save_interval=save_interval,
        )
        if res is not None:
            print(f"Pretrain finished: {res}")
        return

    if mode == "posttrain":
        res = _dispatch(
            posttrain_1gpu,
            run_name=run_name,
            seed=seed,
            posttrain_stages=posttrain_stages,
            extra_args=extra_args,
            export_stages=export_stages,
            micro_batch_size=micro_batch_size,
            grad_accum_steps=grad_accum_steps,
        )
        if res is not None:
            print(f"Posttrain finished: {res}")
        return

    if mode == "eval":
        res = _dispatch(
            eval_1gpu,
            run_name=run_name,
            stage=eval_stage,
            kind=eval_kind,
            output_name=eval_name,
            batch_size=eval_batch_size,
            skip_reasoning=skip_reasoning,
            skip_lm_eval=skip_lm_eval,
            maj_k=maj_k,
        )
        if res is not None:
            print(json.dumps(res, indent=2))
        return

    res = _dispatch(
        run_pipeline,
        run_name=run_name,
        pretrain_gpus=pretrain_gpus,
        seed=seed,
        total_tokens=total_tokens,
        micro_batch_size=micro_batch_size,
        grad_accum_steps=grad_accum_steps,
        eval_interval=eval_interval,
        save_interval=save_interval,
        posttrain_stages=posttrain_stages,
        extra_args=extra_args,
        eval_stage=eval_stage,
        eval_kind=eval_kind,
        eval_name=eval_name,
        eval_batch_size=eval_batch_size,
        skip_reasoning=skip_reasoning,
        skip_lm_eval=skip_lm_eval,
        maj_k=maj_k,
        run_eval=run_eval,
        export_stages=export_stages,
        skip_pretrain=skip_pretrain,
    )
    if res is not None:
        print(json.dumps(res, indent=2))
