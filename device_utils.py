from __future__ import annotations

import contextlib
import torch


def has_xla() -> bool:
    try:
        import torch_xla  # noqa: F401
        return True
    except Exception:
        return False


def is_xla_device(device: torch.device) -> bool:
    return device.type == "xla"


def select_device(local_rank: int = 0, is_ddp: bool = False) -> torch.device:
    if torch.cuda.is_available():
        if is_ddp:
            return torch.device(f"cuda:{local_rank}")
        return torch.device("cuda")
    if has_xla():
        try:
            import torch_xla
            return torch_xla.device()
        except Exception:
            try:
                import torch_xla.core.xla_model as xm
                return xm.xla_device()
            except Exception:
                pass
    return torch.device("cpu")


def is_ampere_or_newer(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    try:
        return torch.cuda.get_device_capability(device)[0] >= 8
    except Exception:
        return False


def has_native_bf16(device: torch.device) -> bool:
    if device.type == "xla":
        return True
    if device.type != "cuda":
        return False
    if not is_ampere_or_newer(device):
        return False
    try:
        return bool(torch.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:
        return bool(torch.cuda.is_bf16_supported())


def amp_dtype(device: torch.device) -> tuple[torch.dtype, bool]:
    if device.type == "xla":
        return torch.bfloat16, True
    if device.type == "cuda":
        if has_native_bf16(device):
            return torch.bfloat16, True
        return torch.float16, True
    return torch.float32, False


def amp_context(device: torch.device):
    dt, enabled = amp_dtype(device)
    if not enabled:
        return contextlib.nullcontext()
    return torch.amp.autocast(device_type=device.type, dtype=dt, enabled=True)


def needs_grad_scaler(device: torch.device) -> bool:
    return device.type == "cuda" and not has_native_bf16(device)


def make_grad_scaler(device: torch.device):
    enabled = needs_grad_scaler(device)
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except Exception:
        return torch.cuda.amp.GradScaler(enabled=enabled)


def resolve_hf_dtype(device: torch.device, requested: str = "auto") -> str:
    if requested and requested != "auto":
        return requested
    if device.type == "xla":
        return "bfloat16"
    if device.type == "cuda":
        return "bfloat16" if has_native_bf16(device) else "float16"
    return "float32"


def xla_sync(device: torch.device) -> None:
    if device.type != "xla":
        return
    try:
        import torch_xla
        torch_xla.sync()
    except Exception:
        import torch_xla.core.xla_model as xm
        xm.mark_step()


def move_optimizer_state(optimizer: torch.optim.Optimizer, device: torch.device) -> None:
    for state in optimizer.state.values():
        if not isinstance(state, dict):
            continue
        for k, v in state.items():
            if isinstance(v, torch.Tensor) and v.device != device:
                state[k] = v.to(device)


def to_cpu_tree(obj):
    if isinstance(obj, torch.Tensor):
        return obj.detach().to("cpu")
    if isinstance(obj, dict):
        return {k: to_cpu_tree(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [to_cpu_tree(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(to_cpu_tree(v) for v in obj)
    return obj
