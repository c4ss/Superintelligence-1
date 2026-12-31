import sys
import torch
import torch.nn.functional as F

from checkpoints import apply_arch_from_checkpoint
from config import Config
from data import build_eval_loader
from model import Model, build_flex_masks
from tokenizer import load_tokenizer
from train import _strip_compile_prefix


def main() -> None:
    ckpt_path = (
        sys.argv[1]
        if len(sys.argv) > 1
        else "runs/1b_fixed_v2_s1337/checkpoints/pretrain/latest.pt"
    )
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
    tok = load_tokenizer(max_vocab=cfg.vocab_size, data_dir=cfg.data_dir)
    m = Model(cfg).to(device)
    m.load_state_dict(clean_state, strict=True)
    if getattr(m.cfg, "tie_embeddings", True):
        m.lm_head.weight = m.tok_emb.weight

    xb, yb = next(iter(build_eval_loader(cfg, tok)))
    xb, yb = xb.to(device), yb.to(device)
    eos = getattr(tok, "eos_token_id", None)
    tgt = yb.masked_fill(xb == eos, -100) if eos is not None else yb
    mask = tgt != -100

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
        loss = F.cross_entropy(logits_f.view(-1, logits_f.size(-1)), tgt.view(-1), ignore_index=-100).item()
        acc = ((logits_f.argmax(dim=-1) == tgt) & mask).sum().item() / max(1, mask.sum().item())
        max_abs = logits_f.abs().max().item()
        print(
            f"{name:26s} loss={loss:.4f} | acc={acc:.4f} | "
            f"max|logit|={max_abs:.4f} | diff_vs_1={diff:.4e}"
        )


if __name__ == "__main__":
    main()
