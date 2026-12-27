import gc
import json
import math
import os
import random
import sys
import time
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_DIR = os.path.dirname(os.path.abspath(__file__))
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)

from checkpoints import apply_arch_from_checkpoint
from config import Config
from device_utils import amp_context, make_grad_scaler
from grpo import _sample_multi_prompts, extract_answer
from model import Model
from sft import _build_effort_reply, _split_gsm8k, effort_system_prompt

MODEL_ID = "plasmova/Superintelligence-1"
DEFAULT_OUT = os.path.join(REPO_DIR, "warmstart_screen_results.json")


def _build_train_examples(tok, max_seq_len: int, seed: int = 1337):
    rng = random.Random(seed)
    gsm_ds = load_dataset("openai/gsm8k", name="main", split="train")
    sciq_ds = load_dataset("allenai/sciq", split="train")

    gsm_items = []
    for ex in gsm_ds:
        split = _split_gsm8k(ex.get("answer") or "")
        q = (ex.get("question") or "").strip()
        if not q or split is None:
            continue
        prompt_text = tok.apply_chat_template(
            [
                {"role": "system", "content": effort_system_prompt("medium")},
                {"role": "user", "content": f"{q}\n\nPut your final answer inside \\boxed{{}}."},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        reply = _build_effort_reply(split[0], split[1], "medium") + "<|end|>"
        p_ids = tok(prompt_text, add_special_tokens=False).input_ids
        r_ids = tok(reply, add_special_tokens=False).input_ids
        full_ids = p_ids + r_ids
        if len(full_ids) <= max_seq_len and len(r_ids) > 2:
            labels = [-100] * len(p_ids) + r_ids
            gsm_items.append((full_ids, labels))

    sciq_items = []
    for ex in sciq_ds:
        q = (ex.get("question") or "").strip()
        correct = (ex.get("correct_answer") or "").strip()
        d1 = (ex.get("distractor1") or "").strip()
        d2 = (ex.get("distractor2") or "").strip()
        d3 = (ex.get("distractor3") or "").strip()
        support = (ex.get("support") or "").strip()
        if not q or not correct or not (d1 and d2 and d3):
            continue
        opts = [correct, d1, d2, d3]
        rng.shuffle(opts)
        ans_letter = "ABCD"[opts.index(correct)]
        opt_text = "\n".join(f"{l}. {t}" for l, t in zip("ABCD", opts))
        user_q = (f"{support}\n\n" if support else "") + f"{q}\n{opt_text}\nPut the final answer letter inside \\boxed{{}}."
        prompt_text = tok.apply_chat_template(
            [
                {"role": "system", "content": effort_system_prompt("medium")},
                {"role": "user", "content": user_q},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        reasoning = f"Based on the question and options, option {ans_letter} ({correct}) is correct."
        reply = _build_effort_reply(reasoning, f"\\boxed{{{ans_letter}}}", "medium") + "<|end|>"
        p_ids = tok(prompt_text, add_special_tokens=False).input_ids
        r_ids = tok(reply, add_special_tokens=False).input_ids
        full_ids = p_ids + r_ids
        if len(full_ids) <= max_seq_len and len(r_ids) > 2:
            labels = [-100] * len(p_ids) + r_ids
            sciq_items.append((full_ids, labels))

    rng.shuffle(gsm_items)
    rng.shuffle(sciq_items)
    return gsm_items, sciq_items


def _build_eval_sets(tok, max_seq_len: int, n_eval: int = 200, n_gen: int = 128):
    rng = random.Random(2026)
    gsm_ds = load_dataset("openai/gsm8k", name="main", split="test")
    sciq_ds = load_dataset("allenai/sciq", split="test")

    gsm_ce, gsm_gen = [], []
    for ex in gsm_ds:
        if len(gsm_ce) >= n_eval and len(gsm_gen) >= n_gen:
            break
        q = (ex.get("question") or "").strip()
        split = _split_gsm8k(ex.get("answer") or "")
        ans = extract_answer(ex.get("answer") or "")
        if not q or split is None or ans is None:
            continue
        user_q = f"{q}\n\nPut your final answer inside \\boxed{{}}."
        prompt_text = tok.apply_chat_template(
            [
                {"role": "system", "content": effort_system_prompt("medium")},
                {"role": "user", "content": user_q},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        p_ids = tok(prompt_text, add_special_tokens=False).input_ids
        if len(gsm_gen) < n_gen:
            gsm_gen.append((p_ids[-(max_seq_len - 1) :], ans))
        if len(gsm_ce) < n_eval:
            reply = _build_effort_reply(split[0], split[1], "medium") + "<|end|>"
            r_ids = tok(reply, add_special_tokens=False).input_ids
            full = (p_ids + r_ids)[:max_seq_len]
            if len(full) > len(p_ids):
                gsm_ce.append((full, [-100] * len(p_ids) + full[len(p_ids) :]))

    sciq_ce, sciq_mc = [], []
    for ex in sciq_ds:
        if len(sciq_ce) >= n_eval and len(sciq_mc) >= n_eval:
            break
        q = (ex.get("question") or "").strip()
        correct = (ex.get("correct_answer") or "").strip()
        d1 = (ex.get("distractor1") or "").strip()
        d2 = (ex.get("distractor2") or "").strip()
        d3 = (ex.get("distractor3") or "").strip()
        support = (ex.get("support") or "").strip()
        if not q or not correct or not (d1 and d2 and d3):
            continue
        # Fast exact SciQ MC (matches lm_eval format: support + Question + Answer: <choice>)
        if len(sciq_mc) < n_eval:
            ctx = f"{support.lstrip()}\nQuestion: {q}\nAnswer:"
            ctx_ids = tok(ctx, add_special_tokens=False).input_ids
            choices = [d1, d2, d3, correct]  # gold index = 3
            enc_choices = []
            ok = True
            for ch in choices:
                ch_ids = tok(" " + ch, add_special_tokens=False).input_ids
                if not ch_ids or len(ctx_ids) + len(ch_ids) > max_seq_len:
                    ok = False
                    break
                enc_choices.append((ctx_ids + ch_ids, len(ctx_ids)))
            if ok:
                sciq_mc.append((enc_choices, 3))

        if len(sciq_ce) < n_eval:
            opts = [correct, d1, d2, d3]
            rng.shuffle(opts)
            ans_letter = "ABCD"[opts.index(correct)]
            opt_text = "\n".join(f"{l}. {t}" for l, t in zip("ABCD", opts))
            user_q = (f"{support}\n\n" if support else "") + f"{q}\n{opt_text}\nPut the final answer letter inside \\boxed{{}}."
            prompt_text = tok.apply_chat_template(
                [
                    {"role": "system", "content": effort_system_prompt("medium")},
                    {"role": "user", "content": user_q},
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
            p_ids = tok(prompt_text, add_special_tokens=False).input_ids
            reasoning = f"Based on the question and options, option {ans_letter} ({correct}) is correct."
            reply = _build_effort_reply(reasoning, f"\\boxed{{{ans_letter}}}", "medium") + "<|end|>"
            r_ids = tok(reply, add_special_tokens=False).input_ids
            full = (p_ids + r_ids)[:max_seq_len]
            if len(full) > len(p_ids):
                sciq_ce.append((full, [-100] * len(p_ids) + full[len(p_ids) :]))

    return gsm_ce, gsm_gen, sciq_ce, sciq_mc


def _pack(batch, pad_id: int):
    L = max(len(x[0]) for x in batch)
    ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), L), -100, dtype=torch.long)
    for i, (s, l) in enumerate(batch):
        ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        labels[i, : len(l)] = torch.tensor(l, dtype=torch.long)
    return ids, labels


@torch.no_grad()
def _eval_ce(model: Model, items, pad_id: int, device: torch.device, batch_size: int = 2) -> float:
    was_tr = model.training
    model.eval()
    loss_sum = 0.0
    tok_sum = 0
    for b0 in range(0, len(items), batch_size):
        ids, labels = _pack(items[b0 : b0 + batch_size], pad_id)
        ids = ids.to(device)
        labels = labels.to(device)
        with amp_context(device):
            logits = model(ids[:, :-1])
            targets = labels[:, 1:]
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100, reduction="sum")
        loss_sum += float(loss.item())
        tok_sum += int((targets != -100).sum().item())
        del logits, targets, loss, ids, labels
    if was_tr:
        model.train()
    return loss_sum / max(1, tok_sum)


@torch.no_grad()
def _eval_sciq_mc(model: Model, items, pad_id: int, device: torch.device, batch_size: int = 8) -> float:
    was_tr = model.training
    model.eval()
    flat_seqs = []
    flat_ctx_lens = []
    for choices, _ in items:
        for seq, ctx_len in choices:
            flat_seqs.append(seq)
            flat_ctx_lens.append(ctx_len)
    scores = []
    for b0 in range(0, len(flat_seqs), batch_size):
        sub_s = flat_seqs[b0 : b0 + batch_size]
        sub_c = flat_ctx_lens[b0 : b0 + batch_size]
        L = max(len(s) for s in sub_s)
        xb = torch.full((len(sub_s), L), pad_id, dtype=torch.long, device=device)
        for i, s in enumerate(sub_s):
            xb[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
        with amp_context(device):
            logits = model(xb[:, :-1])
            logp = F.log_softmax(logits.float(), dim=-1)
        for i, (s, c_len) in enumerate(zip(sub_s, sub_c)):
            tgt = xb[i, c_len : len(s)]
            pos_lp = logp[i, c_len - 1 : len(s) - 1]
            tok_lp = pos_lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
            scores.append(float(tok_lp.sum().item()))
        del logits, logp, xb
    correct = 0
    for idx, (_, gold) in enumerate(items):
        ch_scores = scores[idx * 4 : (idx + 1) * 4]
        pred = max(range(4), key=lambda k: ch_scores[k])
        if pred == gold:
            correct += 1
    if was_tr:
        model.train()
    return correct / max(1, len(items))


@torch.no_grad()
def _eval_gen(model: Model, tok, items, device: torch.device, *, max_new_tokens: int = 384, batch_size: int = 16) -> float:
    was_tr = model.training
    model.eval()
    max_prompt = max(1, model.cfg.max_seq_len - min(max_new_tokens, model.cfg.max_seq_len - 1))
    prompts = [p[-max_prompt:] for p, _ in items]
    answers = [a for _, a in items]
    correct = 0
    for b0 in range(0, len(prompts), batch_size):
        sub_p = prompts[b0 : b0 + batch_size]
        sub_a = answers[b0 : b0 + batch_size]
        comps = _sample_multi_prompts(model, tok, sub_p, 1, max_new_tokens, 0.0, device)
        for cg, ans in zip(comps, sub_a):
            cids = cg[0] if cg else []
            pred = extract_answer(tok.decode(cids, skip_special_tokens=True))
            if pred == ans:
                correct += 1
    if was_tr:
        model.train()
    return correct / max(1, len(items))


def _is_new_loop_param(name: str) -> bool:
    return any(t in name for t in ("loop_emb", "self_loop_", "macro_gate", "macro_pass_emb", "jump_bias"))


def _make_arm_cfg(base_sd: dict[str, torch.Tensor], overrides: dict, *, max_seq_len: int = 768) -> Config:
    cfg = Config()
    apply_arch_from_checkpoint(cfg, None, base_sd)
    cfg.max_seq_len = max_seq_len
    cfg.grad_checkpoint = True
    cfg.loop_ponder_coef = 0.0
    cfg.dropout = 0.0
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg


def _free_cuda(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def _save_json(path: str, data: dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


def main():
    out_path = os.environ.get("SCREEN_OUT", DEFAULT_OUT)
    steps = int(os.environ.get("SCREEN_STEPS", "80"))
    mb = int(os.environ.get("SCREEN_MB", "1"))
    accum = int(os.environ.get("SCREEN_ACCUM", "8"))
    kl_coef = float(os.environ.get("SCREEN_KL", "0.25"))
    base_lr = float(os.environ.get("SCREEN_BASE_LR", "2e-5"))
    loop_lr = float(os.environ.get("SCREEN_LOOP_LR", "3e-3"))
    n_eval = int(os.environ.get("SCREEN_EVAL_N", "200"))
    n_gen = int(os.environ.get("SCREEN_GEN_N", "128"))
    train_seq_len = int(os.environ.get("SCREEN_TRAIN_SEQ_LEN", "384"))
    eval_seq_len = int(os.environ.get("SCREEN_EVAL_SEQ_LEN", "768"))

    run_cfg = {
        "steps": steps, "mb": mb, "accum": accum, "kl_coef": kl_coef,
        "base_lr": base_lr, "loop_lr": loop_lr, "n_eval": n_eval, "n_gen": n_gen,
        "train_seq_len": train_seq_len, "eval_seq_len": eval_seq_len,
        "loop_ponder_coef": 0.0, "train_mix": "gsm8k_100pct",
    }

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"[screen] device={device} | steps={steps} | mb={mb}x{accum} | kl={kl_coef} | "
        f"base_lr={base_lr} | loop_lr={loop_lr} | n_eval={n_eval} | n_gen={n_gen} | "
        f"train_seq={train_seq_len} | eval_seq={eval_seq_len} | mix=gsm8k_100pct",
        flush=True,
    )

    existing = None
    if os.path.exists(out_path):
        try:
            with open(out_path, encoding="utf-8") as f:
                cand = json.load(f)
            if isinstance(cand, dict) and cand.get("config") == run_cfg:
                existing = cand
                print(f"[screen] resuming from {out_path} (completed arms: {list(existing.get('arms', {}).keys())})", flush=True)
        except Exception:
            existing = None

    tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    pad_id = int(tok.pad_token_id)

    hf = AutoModelForCausalLM.from_pretrained(MODEL_ID, trust_remote_code=True, dtype=torch.float32)
    base_sd = {k.removeprefix("inner."): v.detach().cpu().clone() for k, v in hf.state_dict().items()}
    if "lm_head.weight" not in base_sd:
        base_sd["lm_head.weight"] = base_sd["tok_emb.weight"]
    del hf
    gc.collect()

    print("[screen] building cached train/eval splits...", flush=True)
    gsm_tr, _ = _build_train_examples(tok, train_seq_len, seed=1337)
    gsm_ce, gsm_gen, sciq_ce, sciq_mc = _build_eval_sets(tok, eval_seq_len, n_eval=n_eval, n_gen=n_gen)
    print(
        f"[screen] train: gsm8k={len(gsm_tr)} (100%) | "
        f"eval: gsm8k_ce={len(gsm_ce)}, gsm8k_gen={len(gsm_gen)}, sciq_ce={len(sciq_ce)}, sciq_mc={len(sciq_mc)}",
        flush=True,
    )

    # Frozen reference model in bf16 (fits in ~146 MB)
    ref_cfg = _make_arm_cfg(base_sd, {"macro_loops": 0, "self_loop_max": 1}, max_seq_len=eval_seq_len)
    ref_cfg.grad_checkpoint = False
    ref_model = Model(ref_cfg).to(device=device, dtype=torch.bfloat16)
    ref_model.load_state_dict({k: v.to(dtype=torch.bfloat16) for k, v in base_sd.items()}, strict=True)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    # Exact fp32 probe reference computed once on CPU for clean 0.00e+00 identity verification
    probe_x_cpu = torch.tensor([[1, 42, 100, 200, 500, 7]])
    ref_cpu = Model(ref_cfg).float().eval()
    ref_cpu.load_state_dict(base_sd, strict=True)
    with torch.no_grad():
        ref_probe_fp32 = ref_cpu(probe_x_cpu)
    del ref_cpu
    gc.collect()

    if existing is not None and "step0" in existing:
        results = existing
        step0 = results["step0"]
        print(f"[step0] loaded cached: {step0}", flush=True)
    else:
        print("\n=== Step-0 v1.1.0 Baseline Eval ===", flush=True)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        step0 = {
            "gsm8k_ce": round(_eval_ce(ref_model, gsm_ce, pad_id, device, batch_size=2), 4),
            "sciq_ce": round(_eval_ce(ref_model, sciq_ce, pad_id, device, batch_size=2), 4),
            "sciq_mc": round(_eval_sciq_mc(ref_model, sciq_mc, pad_id, device, batch_size=8), 4),
            "gsm8k_pass1": round(_eval_gen(ref_model, tok, gsm_gen, device, max_new_tokens=384, batch_size=16), 4),
            "elapsed_sec": round(time.time() - t0, 1),
            "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if device.type == "cuda" else 0.0,
        }
        print(f"[step0] {step0}", flush=True)
        _free_cuda(device)
        results = {
            "model": MODEL_ID,
            "config": run_cfg,
            "step0": step0,
            "arms": {},
        }
        _save_json(out_path, results)

    arms = [
        ("baseline", {"macro_loops": 0, "self_loop_max": 1}),
        ("fixed_core", {"macro_loops": 1, "macro_loop_mode": "fixed", "macro_loop_start": 4, "macro_loop_end": 16, "self_loop_max": 1}),
        ("self_loop", {"macro_loops": 0, "self_loop_max": 2}),
        ("routed_core", {"macro_loops": 1, "macro_loop_mode": "routed", "macro_loop_start": 4, "macro_loop_end": 16, "self_loop_max": 1}),
    ]

    for arm_name, overrides in arms:
        if arm_name in results["arms"]:
            print(f"\n=== Arm: {arm_name} (skipped, already saved in {out_path}) ===", flush=True)
            continue
        print(f"\n=== Arm: {arm_name} ({overrides}) ===", flush=True)
        torch.manual_seed(1337)
        _free_cuda(device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

        arm_cfg = _make_arm_cfg(base_sd, overrides, max_seq_len=eval_seq_len)
        # Verify exact fp32 step-0 identity on CPU first
        model_cpu = Model(arm_cfg).float().eval()
        missing, unexpected = model_cpu.load_state_dict(base_sd, strict=False)
        assert not unexpected, f"unexpected keys: {unexpected}"
        with torch.no_grad():
            id_diff = (ref_probe_fp32 - model_cpu(probe_x_cpu)).abs().max().item()
        assert id_diff == 0.0, f"{arm_name}: step-0 identity violated ({id_diff})"
        model = model_cpu.to(device)
        del model_cpu
        if arm_cfg.tie_embeddings:
            model.lm_head.weight = model.tok_emb.weight
        print(f"[{arm_name}] missing={len(missing)} | slots={model.num_kv_slots} | step0_fp32_diff={id_diff:.2e}", flush=True)

        base_params, loop_params = [], []
        seen = set()
        for pname, p in model.named_parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            if _is_new_loop_param(pname):
                loop_params.append(p)
            else:
                base_params.append(p)
        pgs = [{"params": base_params, "lr": base_lr, "base_lr": base_lr, "weight_decay": 0.0}]
        if loop_params:
            pgs.append({"params": loop_params, "lr": loop_lr, "base_lr": loop_lr, "weight_decay": 0.0})
        optimizer = torch.optim.AdamW(pgs, betas=(0.9, 0.95))
        scaler = make_grad_scaler(device)

        gsm_idx = 0

        def next_batch():
            nonlocal gsm_idx
            batch = []
            for _ in range(mb):
                batch.append(gsm_tr[gsm_idx % len(gsm_tr)])
                gsm_idx += 1
            return _pack(batch, pad_id)

        model.train()
        t_arm = time.time()
        warmup = max(1, steps // 10)
        for step in range(1, steps + 1):
            if step <= warmup:
                mult = step / warmup
            else:
                prog = (step - warmup) / max(1, steps - warmup)
                mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
            for pg in optimizer.param_groups:
                pg["lr"] = pg["base_lr"] * mult

            optimizer.zero_grad(set_to_none=True)
            ce_sum, kl_sum = 0.0, 0.0
            for _ in range(accum):
                ids, labels = next_batch()
                ids = ids.to(device)
                labels = labels.to(device)
                with amp_context(device):
                    logits = model(ids[:, :-1])
                    targets = labels[:, 1:]
                    ce_loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100)
                    mask = targets != -100
                    if kl_coef > 0.0 and mask.any():
                        with torch.no_grad():
                            ref_logits = ref_model(ids[:, :-1])
                        p_log = F.log_softmax(logits[mask].float(), dim=-1)
                        q_log = F.log_softmax(ref_logits[mask].float(), dim=-1)
                        kl_loss = F.kl_div(p_log, q_log, log_target=True, reduction="batchmean")
                        del ref_logits, p_log, q_log
                    else:
                        kl_loss = torch.zeros((), device=device, dtype=torch.float32)
                    loss = (ce_loss + kl_coef * kl_loss) / accum
                scaler.scale(loss).backward()
                ce_sum += float(ce_loss.item()) / accum
                kl_sum += float(kl_loss.item()) / accum
                del logits, targets, mask, ce_loss, kl_loss, loss, ids, labels
            if scaler.is_enabled():
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            if step == 1 or step % 10 == 0 or step == steps:
                diag = model.loop_diagnostics()
                gate_str = ""
                if "macro_gates" in diag:
                    gate_str = f" | macro_g={diag['macro_gates']}"
                if "self_loop_gate_abs_mean" in diag:
                    gate_str += f" | self_g|abs|={diag['self_loop_gate_abs_mean']:.4f}"
                if "macro_passes" in diag:
                    mp = diag["macro_passes"][0]
                    gate_str += f" | top=L{mp['top_layer']}({mp['top_prob']:.2f})"
                pv = f" | vram={torch.cuda.max_memory_allocated() / 1e9:.2f}GB" if device.type == "cuda" else ""
                print(
                    f"  [{arm_name}] step {step:>2}/{steps} | ce={ce_sum:.4f} | kl={kl_sum:.4f}{gate_str}{pv} | {time.time() - t_arm:.1f}s",
                    flush=True,
                )

        train_sec = round(time.time() - t_arm, 1)
        peak_vram = round(torch.cuda.max_memory_allocated() / 1e9, 2) if device.type == "cuda" else 0.0
        _free_cuda(device)
        t_ev = time.time()
        arm_res = {
            "overrides": overrides,
            "num_kv_slots": model.num_kv_slots,
            "n_loop_params": sum(p.numel() for p in loop_params),
            "train_sec": train_sec,
            "peak_vram_gb": peak_vram,
            "final_train_ce": round(ce_sum, 4),
            "final_train_kl": round(kl_sum, 4),
            "gsm8k_ce": round(_eval_ce(model, gsm_ce, pad_id, device, batch_size=2), 4),
            "sciq_ce": round(_eval_ce(model, sciq_ce, pad_id, device, batch_size=2), 4),
            "sciq_mc": round(_eval_sciq_mc(model, sciq_mc, pad_id, device, batch_size=8), 4),
            "gsm8k_pass1": round(_eval_gen(model, tok, gsm_gen, device, max_new_tokens=384, batch_size=16), 4),
            "eval_sec": round(time.time() - t_ev, 1),
            "loop_diagnostics": model.loop_diagnostics(),
        }
        print(f"[{arm_name}] RESULT: {json.dumps(arm_res)}", flush=True)
        results["arms"][arm_name] = arm_res
        _save_json(out_path, results)
        del model, optimizer, scaler
        _free_cuda(device)

    _save_json(out_path, results)

    print("\n=== Warm-Start Screen Summary ===")
    print(f"{'Arm':<13} {'GSM8K CE':>9} {'SciQ CE':>9} {'SciQ MC':>8} {'GSM8K p@1':>10} {'Time':>7} {'Loop Gates':>24}")
    print("-" * 86)
    print(
        f"{'step0 v1.1.0':<13} {step0['gsm8k_ce']:9.4f} {step0['sciq_ce']:9.4f} "
        f"{step0['sciq_mc']*100:7.2f}% {step0['gsm8k_pass1']*100:9.2f}% {step0['elapsed_sec']:6.1f}s {'n/a':>24}"
    )
    for arm_name, r in results["arms"].items():
        d = r["loop_diagnostics"]
        gtxt = "-"
        if "macro_gates" in d:
            gtxt = f"tanh={d['macro_gates']}"
        elif "self_loop_gate_abs_mean" in d:
            gtxt = f"|tanh|={d['self_loop_gate_abs_mean']:.4f}"
        print(
            f"{arm_name:<13} {r['gsm8k_ce']:9.4f} {r['sciq_ce']:9.4f} "
            f"{r['sciq_mc']*100:7.2f}% {r['gsm8k_pass1']*100:9.2f}% {r['train_sec']:6.1f}s {gtxt:>24}"
        )
    print(f"\nSaved full results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
