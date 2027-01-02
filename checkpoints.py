import json
import os
import shutil
import torch
from device_utils import to_cpu_tree

FORMAT = "reasoning-lm-checkpoint-v1"
TOKENIZER_NAME = "microsoft/Phi-3-mini-4k-instruct"
STAGES = ("pretrain", "sft", "grpo", "polish", "grpo_r2")
ARCH_FIELDS = (
    "attn_res_blocks",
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
)
_DRIVE_DIR: str | None = None


def set_drive_dir(path: str | None) -> None:
    global _DRIVE_DIR
    _DRIVE_DIR = path.strip() if isinstance(path, str) and path.strip() else None


def get_drive_dir() -> str | None:
    return _DRIVE_DIR


def _drive_mirror_path(local_path: str, drive_dir: str) -> str:
    rel = local_path
    if os.path.isabs(local_path):
        rel_cwd = os.path.relpath(local_path, os.getcwd())
        if rel_cwd.startswith(".."):
            rel = os.path.relpath(local_path, os.path.sep)
        else:
            rel = rel_cwd
    return os.path.join(drive_dir, rel)


def _atomic_copy(src: str, dst: str) -> None:
    parent = os.path.dirname(dst)
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp_dst = f"{dst}.tmp"
    shutil.copy2(src, tmp_dst)
    os.replace(tmp_dst, dst)


def _sync_to_drive(local_path: str) -> None:
    if not _DRIVE_DIR or not os.path.exists(local_path):
        return
    try:
        dst = _drive_mirror_path(local_path, _DRIVE_DIR)
        if os.path.realpath(local_path) == os.path.realpath(dst):
            return
        _atomic_copy(local_path, dst)
    except Exception as exc:
        print(f"[drive] warning: failed to sync {local_path} -> {_DRIVE_DIR}: {type(exc).__name__}: {exc}", flush=True)


def restore_from_drive(cfg, drive_dir: str | None) -> list[str]:
    if not drive_dir or not os.path.exists(drive_dir):
        return []
    restored: list[str] = []
    for stage in STAGES:
        for local_path in stage_paths(cfg, stage):
            src = _drive_mirror_path(local_path, drive_dir)
            if not os.path.exists(src):
                continue
            if os.path.realpath(src) == os.path.realpath(local_path):
                continue
            if (not os.path.exists(local_path)) or (os.path.getmtime(src) > os.path.getmtime(local_path)):
                _atomic_copy(src, local_path)
                restored.append(local_path)
    return restored


def apply_arch_from_checkpoint(cfg, payload, clean_state: dict[str, torch.Tensor] | None = None):
    ckpt_cfg = payload.get("config") if isinstance(payload, dict) else None
    if isinstance(ckpt_cfg, dict):
        for field in ARCH_FIELDS:
            if ckpt_cfg.get(field) is not None and hasattr(cfg, field):
                cur = getattr(cfg, field)
                val = ckpt_cfg[field]
                if isinstance(cur, bool):
                    setattr(cfg, field, bool(val))
                elif isinstance(cur, int):
                    setattr(cfg, field, int(val))
                elif isinstance(cur, float):
                    setattr(cfg, field, float(val))
                else:
                    setattr(cfg, field, val)
    if clean_state is not None:
        if not any(k.startswith("final_attn_res.") for k in clean_state):
            cfg.attn_res_blocks = 0
        sl_gate_keys = []
        for k in clean_state:
            parts = k.split(".")
            if len(parts) == 4 and parts[0] == "layers" and parts[2] == "self_loop_gate" and parts[3] == "bias":
                try:
                    sl_gate_keys.append((int(parts[1]), k))
                except ValueError:
                    pass
        if not sl_gate_keys:
            cfg.self_loop_max = 1
        else:
            idxs = [idx for idx, _ in sl_gate_keys]
            cfg.self_loop_start = min(idxs)
            cfg.self_loop_end = max(idxs) + 1
            if cfg.self_loop_max <= 1:
                first_k = sl_gate_keys[0][1]
                cfg.self_loop_max = int(clean_state[first_k].shape[0]) + 1
        has_macro = ("macro_gate" in clean_state) or ("macro_pass_emb.weight" in clean_state)
        if not has_macro:
            cfg.macro_loops = 0
        elif "macro_adapter.weight" in clean_state:
            cfg.macro_loop_mode = "recurrent_routed" if "jump_bias" in clean_state else "recurrent"
            if cfg.macro_loops <= 0 and "macro_pass_emb.weight" in clean_state:
                cfg.macro_loops = int(clean_state["macro_pass_emb.weight"].shape[0])
        elif "jump_bias" not in clean_state:
            cfg.macro_loop_mode = "fixed"
    return cfg


def stage_paths(cfg, stage: str) -> tuple[str, str, str]:
    latest = {
        "pretrain": cfg.pretrain_output,
        "sft": cfg.sft_output,
        "grpo": cfg.grpo_output,
        "polish": cfg.polish_output,
        "grpo_r2": cfg.grpo_r2_output,
    }[stage]
    directory = os.path.dirname(latest) or os.path.join(cfg.ckpt_dir, stage)
    return latest, os.path.join(directory, "best.pt"), os.path.join(directory, "status.json")


def stage_handoff_path(cfg, stage: str) -> str:
    latest, best, _ = stage_paths(cfg, stage)
    return latest if os.path.exists(latest) else best


def build_payload(cfg, stage: str, step: int, model, *, complete: bool = False, metrics: dict | None = None, **extra) -> dict:
    payload = {
        "format": FORMAT,
        "stage": stage,
        "step": int(step),
        "complete": bool(complete),
        "model_class": "model.Model",
        "tokenizer": TOKENIZER_NAME,
        "config": vars(cfg).copy(),
        "metrics": dict(metrics or {}),
        "model": model.state_dict(),
    }
    payload.update(extra)
    return payload


def save_payload(path: str, payload: dict) -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp_path = f"{path}.tmp"
    torch.save(to_cpu_tree(payload), tmp_path)
    os.replace(tmp_path, path)
    _sync_to_drive(path)


def read_status(cfg, stage: str) -> dict:
    _, _, status_path = stage_paths(cfg, stage)
    if not os.path.exists(status_path):
        return {}
    try:
        with open(status_path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def save_status(cfg, stage: str, *, complete: bool, step: int, metric_name: str | None = None, latest_metric=None, best_metric=None) -> None:
    latest, best, status_path = stage_paths(cfg, stage)
    parent = os.path.dirname(status_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    data = {
        "stage": stage,
        "complete": bool(complete),
        "step": int(step),
        "metric_name": metric_name,
        "latest_metric": latest_metric,
        "best_metric": best_metric,
        "latest": latest,
        "best": best,
    }
    tmp_path = f"{status_path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp_path, status_path)
    _sync_to_drive(status_path)


def stage_complete(cfg, stage: str) -> bool:
    latest, _, status_path = stage_paths(cfg, stage)
    if not os.path.exists(latest) or not os.path.exists(status_path):
        return False
    return bool(read_status(cfg, stage).get("complete"))

