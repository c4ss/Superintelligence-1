import argparse
import collections
import json
import os
import subprocess
import sys
import time
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_DIR = os.path.dirname(os.path.abspath(__file__))
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)

from device_utils import resolve_hf_dtype
from grpo import _normalize_answer, _sample_multi_prompts, extract_answer
from sft import effort_system_prompt

BASELINE_JSON = os.path.join(REPO_DIR, "benchmarks", "v1.1.0_results.json")


def _load_gsm8k():
    ds = load_dataset("openai/gsm8k", name="main", split="test")
    items = []
    for ex in ds:
        ans = extract_answer(ex["answer"])
        if ans is not None:
            items.append((f"{ex['question']}\n\nPut your final answer inside \\boxed{{}}.", ans))
    return items


def _load_math500():
    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    items = []
    for ex in ds:
        ans = _normalize_answer(ex.get("answer"))
        if ans is None:
            ans = extract_answer(ex.get("solution") or "")
        if ans is not None:
            items.append((f"{ex['problem']}\n\nPut your final answer inside \\boxed{{}}.", ans))
    return items


def _run_lm_eval(model_id: str, tasks: str, batch_size: int, out_dir: str, dtype: str = "bfloat16") -> dict:
    os.makedirs(out_dir, exist_ok=True)
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{REPO_DIR}:{existing_pp}" if existing_pp else REPO_DIR
    cmd = [
        sys.executable,
        "-m",
        "lm_eval",
        "--model",
        "hf",
        "--model_args",
        f"pretrained={model_id},trust_remote_code=True,dtype={dtype}",
        "--tasks",
        tasks,
        "--batch_size",
        str(batch_size),
        "--output_path",
        out_dir,
    ]
    print(f"[lm_eval] running: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True, env=env)
    newest_json = None
    newest_mtime = -1.0
    for root, _, files in os.walk(out_dir):
        for fn in files:
            if fn.startswith("results_") and fn.endswith(".json"):
                fp = os.path.join(root, fn)
                mt = os.path.getmtime(fp)
                if mt > newest_mtime:
                    newest_mtime = mt
                    newest_json = fp
    if newest_json is None:
        raise FileNotFoundError(f"No lm_eval results JSON found under {out_dir}")
    with open(newest_json, encoding="utf-8") as f:
        data = json.load(f)
    return data.get("results", {})


@torch.no_grad()
def _eval_reasoning_dataset(
    name: str,
    items: list[tuple[str, str]],
    inner_model,
    tok,
    device: torch.device,
    *,
    batch_size: int = 64,
    max_new_tokens: int = 512,
    effort: str = "medium",
    maj_k: int = 1,
    temperature: float = 0.6,
) -> dict:
    max_prompt = max(1, inner_model.cfg.max_seq_len - min(max_new_tokens, inner_model.cfg.max_seq_len - 1))
    prompt_ids_all = []
    answers_all = []
    for question, ans in items:
        prompt_text = tok.apply_chat_template(
            [
                {"role": "system", "content": effort_system_prompt(effort)},
                {"role": "user", "content": question},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        prompt_ids_all.append(tok(prompt_text, add_special_tokens=False).input_ids[-max_prompt:])
        answers_all.append(ans)

    total = len(prompt_ids_all)
    pass1_correct = 0
    maj_correct = 0
    passk_correct = 0
    total_gen_tokens = 0
    temp = 0.0 if maj_k <= 1 else temperature
    effective_batch = max(1, batch_size // max(1, maj_k)) if maj_k > 1 else batch_size
    t0 = time.time()

    for b0 in range(0, total, effective_batch):
        sub_p = prompt_ids_all[b0 : b0 + effective_batch]
        sub_a = answers_all[b0 : b0 + effective_batch]
        comps = _sample_multi_prompts(inner_model, tok, sub_p, maj_k, max_new_tokens, temp, device)
        for comp_group, ans in zip(comps, sub_a):
            preds = []
            for comp_ids in comp_group:
                total_gen_tokens += len(comp_ids)
                pred = extract_answer(tok.decode(comp_ids, skip_special_tokens=True))
                preds.append(pred)
            if preds and preds[0] == ans:
                pass1_correct += 1
            if any(p == ans for p in preds):
                passk_correct += 1
            non_null = [p for p in preds if p is not None]
            if non_null:
                voted = collections.Counter(non_null).most_common(1)[0][0]
                if voted == ans:
                    maj_correct += 1
        done = min(b0 + effective_batch, total)
        print(
            f"[{name}] {done}/{total} | elapsed {time.time() - t0:.1f}s | "
            f"pass@1={pass1_correct / done:.4f}"
            + (f" | maj@{maj_k}={maj_correct / done:.4f} | pass@{maj_k}={passk_correct / done:.4f}" if maj_k > 1 else ""),
            flush=True,
        )

    out = {
        "samples": total,
        "pass_at_1": pass1_correct / max(1, total),
        "max_new_tokens": max_new_tokens,
        "effort": effort,
        "elapsed_sec": round(time.time() - t0, 2),
        "avg_gen_tokens": round(total_gen_tokens / max(1, total * max(1, maj_k)), 2),
    }
    if maj_k > 1:
        out[f"maj_at_{maj_k}"] = maj_correct / max(1, total)
        out[f"pass_at_{maj_k}"] = passk_correct / max(1, total)
    return out


def _print_comparison(results: dict) -> None:
    if not os.path.exists(BASELINE_JSON):
        return
    with open(BASELINE_JSON, encoding="utf-8") as f:
        ref = json.load(f)
    rows = []
    for k, label in (("gsm8k", "GSM8K pass@1"), ("math_500", "MATH-500 pass@1")):
        cur_v = results.get("reasoning", {}).get(k, {}).get("pass_at_1")
        ref_v = ref.get("reasoning", {}).get(k, {}).get("pass_at_1")
        if cur_v is not None and ref_v is not None:
            rows.append((label, ref_v * 100, cur_v * 100))
    lm_cur = results.get("lm_eval", {})
    lm_ref = ref.get("lm_eval_harness", {}).get("results", {})
    for task, metric in (
        ("arc_easy", "acc"),
        ("arc_challenge", "acc_norm"),
        ("hellaswag", "acc_norm"),
        ("piqa", "acc"),
        ("winogrande", "acc"),
        ("sciq", "acc"),
    ):
        cv = lm_cur.get(task, {}).get(f"{metric},none")
        rv = lm_ref.get(task, {}).get(metric)
        if cv is not None and rv is not None:
            rows.append((f"{task} ({metric})", rv * 100, cv * 100))
    if not rows:
        return
    print("\n=== Comparison vs benchmarks/v1.1.0_results.json ===")
    print(f"{'Benchmark':<26} {'v1.1.0':>9} {'Current':>9} {'Delta':>9}")
    print("-" * 57)
    for label, rv, cv in rows:
        print(f"{label:<26} {rv:8.2f}% {cv:8.2f}% {cv - rv:+8.2f}%")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Unified benchmark suite for Superintelligence 1")
    p.add_argument("--model", type=str, required=True, help="Local HF export dir or Hugging Face Hub model ID")
    p.add_argument("--output", type=str, required=True, help="Path to write output JSON summary")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--tasks", type=str, default="arc_easy,arc_challenge,hellaswag,piqa,winogrande,sciq")
    p.add_argument("--dtype", type=str, default="auto", help="Model dtype ('auto' -> bf16 on Ampere+/TPU, fp16 on T4, fp32 on CPU)")
    p.add_argument("--skip-lm-eval", action="store_true")
    p.add_argument("--skip-reasoning", action="store_true")
    p.add_argument("--maj-k", type=int, default=1, help="Samples per prompt (1=greedy pass@1; >1 enables maj@k/pass@k)")
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--effort", type=str, default="medium")
    args = p.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    resolved_dtype = resolve_hf_dtype(device, args.dtype)
    results: dict = {
        "model": args.model,
        "dtype": resolved_dtype,
        "batch_size": args.batch_size,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    if not args.skip_lm_eval:
        lm_dir = os.path.splitext(args.output)[0] + "_lm_eval"
        results["lm_eval"] = _run_lm_eval(args.model, args.tasks, args.batch_size, lm_dir, dtype=resolved_dtype)

    if not args.skip_reasoning:
        torch_dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16}.get(resolved_dtype, torch.float32)
        tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        hf_model = AutoModelForCausalLM.from_pretrained(
            args.model, trust_remote_code=True, dtype=torch_dtype
        ).to(device)
        hf_model.eval()
        inner = hf_model.inner
        if hasattr(inner, "loop_diagnostics") and (getattr(inner, "macro_loops", 0) > 0 or getattr(inner, "self_loop_max", 1) > 1):
            results["loop_diagnostics"] = inner.loop_diagnostics()
        results["reasoning"] = {
            "gsm8k": _eval_reasoning_dataset(
                "gsm8k", _load_gsm8k(), inner, tok, device,
                batch_size=args.batch_size, max_new_tokens=args.max_new_tokens,
                effort=args.effort, maj_k=args.maj_k, temperature=args.temperature,
            ),
            "math_500": _eval_reasoning_dataset(
                "math_500", _load_math500(), inner, tok, device,
                batch_size=args.batch_size, max_new_tokens=args.max_new_tokens,
                effort=args.effort, maj_k=args.maj_k, temperature=args.temperature,
            ),
        }

    out_parent = os.path.dirname(os.path.abspath(args.output))
    if out_parent:
        os.makedirs(out_parent, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved benchmark summary to {args.output}", flush=True)
    _print_comparison(results)


if __name__ == "__main__":
    main()
