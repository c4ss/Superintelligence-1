import gc
import sys
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

from checkpoints import apply_arch_from_checkpoint
from config import Config
from data import build_eval_loader
from model import Model, build_flex_masks
from tokenizer import load_tokenizer
from train import _strip_compile_prefix


def _eval_metrics(logits_f: torch.Tensor, tgt: torch.Tensor) -> tuple[float, float, float]:
    mask = tgt != -100
    loss = F.cross_entropy(logits_f.view(-1, logits_f.size(-1)), tgt.view(-1), ignore_index=-100).item()
    acc = ((logits_f.argmax(dim=-1) == tgt) & mask).sum().item() / max(1, mask.sum().item())
    max_abs = logits_f.abs().max().item()
    return loss, acc, max_abs


def _run_fixes(m: Model, cfg: Config, xb: torch.Tensor, tgt: torch.Tensor, eos, ref_logits: torch.Tensor, device: torch.device) -> None:
    if device.type != "cuda":
        print("SKIP --test-fixes (no CUDA)")
        return
    import torch._inductor.config as inductor_cfg

    orig_allow_reuse = inductor_cfg.allow_buffer_reuse
    orig_inplace_buf = inductor_cfg.inplace_buffers
    orig_layers = m.layers
    bm_full = build_flex_masks(xb, cfg, eos_token_id=eos)
    bm_mb1 = build_flex_masks(xb[:1], cfg, eos_token_id=eos)

    def _bench(name: str, x_in: torch.Tensor, t_in: torch.Tensor, ref_in: torch.Tensor, bm_in, use_gc: bool, setup_fn, teardown_fn):
        m.zero_grad(set_to_none=True)
        torch._dynamo.reset()
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        m.cfg.grad_checkpoint = use_gc
        m.train(True)
        try:
            fn = setup_fn()
            # 1 warmup + 3 timed fwd+bwd steps
            dts = []
            logits_f = None
            for it in range(4):
                m.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                t0 = time.time()
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = fn(x_in, eos_token_id=eos, block_masks=bm_in)
                    loss_t = F.cross_entropy(logits.view(-1, logits.size(-1)), t_in.view(-1), ignore_index=-100)
                loss_t.backward()
                torch.cuda.synchronize()
                dt = time.time() - t0
                if it >= 1:
                    dts.append(dt)
                if it == 0:
                    logits_f = logits.detach().float()
            peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
            steady_dt = sum(dts) / max(1, len(dts))
            tok_s = (x_in.numel()) / max(steady_dt, 1e-9)
            loss, acc, _ = _eval_metrics(logits_f, t_in)
            diff = (logits_f - ref_in).abs().max().item()
            print(
                f"{name:26s} loss={loss:.4f} | acc={acc:.4f} | diff_vs_1={diff:.4e} | "
                f"peak={peak_gb:.2f} GiB | {tok_s:.0f} tok/s"
            )
        except Exception as exc:
            print(f"{name:26s} FAILED: {type(exc).__name__}: {exc}")
        finally:
            teardown_fn()
            m.layers = orig_layers
            inductor_cfg.allow_buffer_reuse = orig_allow_reuse
            inductor_cfg.inplace_buffers = orig_inplace_buf
            m.zero_grad(set_to_none=True)

    def _setup_no_reuse():
        inductor_cfg.allow_buffer_reuse = False
        return torch.compile(m)

    def _setup_no_inplace():
        inductor_cfg.allow_buffer_reuse = False
        inductor_cfg.inplace_buffers = False
        return torch.compile(m)

    def _setup_per_block():
        m.layers = nn.ModuleList([torch.compile(layer) for layer in orig_layers])
        return m

    def _setup_nogc_mb1():
        return torch.compile(m)

    print("\n=== Testing candidate Inductor/GC fixes (1 warmup + 3 timed fwd+bwd) ===")
    _bench("fixA_no_buf_reuse", xb, tgt, ref_logits, bm_full, True, _setup_no_reuse, lambda: None)
    _bench("fixB_no_inplace_buf", xb, tgt, ref_logits, bm_full, True, _setup_no_inplace, lambda: None)
    _bench("fixC_per_block_compile", xb, tgt, ref_logits, bm_full, True, _setup_per_block, lambda: None)
    _bench("fixD_nogc_mb1", xb[:1], tgt[:1], ref_logits[:1], bm_mb1, False, _setup_nogc_mb1, lambda: None)


def main() -> None:
    args = sys.argv[1:]
    test_fixes = "--test-fixes" in args
    pos_args = [a for a in args if a != "--test-fixes"]
    ckpt_path = pos_args[0] if pos_args else "runs/1b_fixed_v2_s1337/checkpoints/pretrain/latest.pt"
    print(f"Loading checkpoint: {ckpt_path}")
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    clean_state = _strip_compile_prefix(ck["model"] if isinstance(ck, dict) and "model" in ck else ck)

    cfg = Config()
    cfg.data_dir = "data"
    cfg.micro_batch_size = 2
    cfg.grad_checkpoint = True
    apply_arch_from_checkpoint(cfg, ck, clean_state)
    print(
        f"torch={torch.__version__} | macro_loops={cfg.macro_loops} mode={cfg.macro_loop_mode} "
        f"core=[{cfg.macro_loop_start},{cfg.macro_loop_end}) attn_res_blocks={cfg.attn_res_blocks}"
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    tok = load_tokenizer(max_vocab=cfg.vocab_size, data_dir=cfg.data_dir)
    m = Model(cfg).to(device)
    m.load_state_dict(clean_state, strict=True)
    if getattr(m.cfg, "tie_embeddings", True):
        m.lm_head.weight = m.tok_emb.weight

    xb, yb = next(iter(build_eval_loader(cfg, tok)))
    xb, yb = xb.to(device), yb.to(device)
    eos = getattr(tok, "eos_token_id", None)
    tgt = yb.masked_fill(xb == eos, -100) if eos is not None else yb

    if test_fixes:
        m.cfg.grad_checkpoint = False
        m.train(False)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            ref_logits = m(xb, eos_token_id=eos, block_masks=None).detach().float()
        loss, acc, max_abs = _eval_metrics(ref_logits, tgt)
        print(f"{'1_eval_eager_noflex':26s} loss={loss:.4f} | acc={acc:.4f} | max|logit|={max_abs:.4f} | diff_vs_1=0.0000e+00")
        _run_fixes(m, cfg, xb, tgt, eos, ref_logits, device)
        return

    bm = build_flex_masks(xb, cfg, eos_token_id=eos) if device.type == "cuda" else None

    # (name, train_mode, grad_checkpoint, backend, use_flex)
    modes = [
        ("1_eval_eager_noflex", False, False, None, False),
        ("2_train_eager_gc_noflex", True, True, None, False),
        ("3_train_eager_gc_flex", True, True, None, True),
        ("4_train_compile_nogc_flex", True, False, "inductor", True),
        ("5_train_compile_gc_noflex", True, True, "inductor", False),
        ("6_train_compile_gc_flex", True, True, "inductor", True),
        ("7_train_aot_eager_gc_flex", True, True, "aot_eager", True),
    ]

    ref_logits = None
    for name, train_mode, use_gc, backend, use_flex in modes:
        if use_flex and bm is None:
            print(f"{name:26s} SKIP (no flex block_mask)")
            continue
        if backend is not None and device.type != "cuda":
            print(f"{name:26s} SKIP (no CUDA)")
            continue
        m.cfg.grad_checkpoint = use_gc
        m.train(train_mode)
        if backend is not None:
            torch._dynamo.reset()
            fn = torch.compile(m, backend=backend)
        else:
            fn = m
        with torch.set_grad_enabled(train_mode):
            if device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = fn(xb, eos_token_id=eos, block_masks=(bm if use_flex else None))
            else:
                logits = fn(xb, eos_token_id=eos, block_masks=(bm if use_flex else None))
            logits_f = logits.detach().float()
        if ref_logits is None:
            ref_logits = logits_f
        diff = (logits_f - ref_logits).abs().max().item()
        loss, acc, max_abs = _eval_metrics(logits_f, tgt)
        print(
            f"{name:26s} loss={loss:.4f} | acc={acc:.4f} | "
            f"max|logit|={max_abs:.4f} | diff_vs_1={diff:.4e}"
        )


if __name__ == "__main__":
    main()
