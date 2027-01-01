"""4.0 第二阶段预检脚本（2B / 4B 通用，需 GPU；在本机经 SSH 调用或云端直接运行）。

一次运行检查一款模型：
1. 官方配置核验（model_type / 层数 / 词表 / hidden / eos）+ safetensors 分片完整；
2. 分词器词表大小与 eos 标记、聊天模板（enable_thinking=False）可渲染；
3. 加载 bf16 基座 + LoRA（train.toml 配置），输出 LoRA 命中/可训练参数报告；
4. 保存 adapter 到临时目录 → 重载到一份新基座 → LoRA 权重与 logits 一致；
5. 贪心生成 8 个 token 冒烟（检查停止标记处理不报错）。
结果写到 --out 的 JSON；全部通过返回码 0。
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--config", default=str(ROOT / "configs" / "train.toml"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-new-tokens", type=int, default=8)
    args = ap.parse_args(argv)

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["USE_HUB_KERNELS"] = "0"

    from budget import config as cfgmod
    from budget import model_spec, trainer as tr
    from budget.rollout import _load_model, build_prompt

    report: dict = {"model_dir": args.model_dir, "started_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    t0 = time.perf_counter()

    spec = model_spec.identify_model(args.model_dir)
    shards = model_spec.check_weight_shards(args.model_dir)
    report["spec"] = spec
    report["weight_shards"] = shards
    print(f"[preflight] 规格通过：{spec['name']}，{shards} 份权重", flush=True)

    import torch
    if not torch.cuda.is_available():
        raise RuntimeError(f"CUDA 不可用（torch {torch.__version__}）")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("GPU 不支持 BF16")
    free, total = torch.cuda.mem_get_info()
    report["gpu"] = {"name": torch.cuda.get_device_name(), "free_gib": round(free / 2**30, 2),
                     "total_gib": round(total / 2**30, 2), "torch": torch.__version__,
                     "cuda": torch.version.cuda}
    print(f"[preflight] {report['gpu']}", flush=True)

    tr.disable_hub_kernels()
    import transformers
    from transformers import AutoTokenizer
    from peft import PeftModel

    tok = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    vocab_ok = len(tok) == spec["vocab_size"]
    eos_ok = int(tok.eos_token_id) == spec["eos_token_id"]
    report["tokenizer"] = {"len": len(tok), "vocab_ok": vocab_ok,
                           "eos_token_id": int(tok.eos_token_id), "eos_ok": eos_ok}
    if not vocab_ok or not eos_ok:
        raise RuntimeError(f"分词器核验失败：{report['tokenizer']}")
    sample_prompt = build_prompt(
        "Write a function that returns the sum of two integers.", "def add(a, b):")
    chat_text = tok.apply_chat_template(
        [{"role": "user", "content": sample_prompt}], tokenize=False,
        add_generation_prompt=True, enable_thinking=False)
    if not isinstance(chat_text, str) or not chat_text:
        raise RuntimeError("聊天模板渲染失败")
    report["chat_template"] = {"ok": True, "chars": len(chat_text)}
    print(f"[preflight] 分词器 {len(tok)} 词、eos {tok.eos_token_id}、聊天模板 OK", flush=True)

    cfg = cfgmod.load_config(Path(args.config))
    tokenizer, model, lora_report = tr._build_policy(
        args.model_dir, cfg, "bfloat16", "cuda", seed=17)
    report["lora"] = lora_report
    print(f"[preflight] LoRA：命中 {lora_report['matched_modules']} 层，"
          f"可训练 {lora_report['trainable_params']:,}", flush=True)

    # 固定一段输入，记录 adapter 权重与 logits
    enc = tokenizer(chat_text, return_tensors="pt")
    ids = enc["input_ids"].to("cuda")
    mask = enc.get("attention_mask")
    model.eval()

    def _logits(m):
        with torch.inference_mode():
            out = m(input_ids=ids, attention_mask=mask.to("cuda") if mask is not None else None)
            return out.logits[0, -1].float().cpu()

    lora_state_ref = {k: v.detach().float().cpu().clone()
                      for k, v in model.state_dict().items() if "lora_" in k}
    logits_ref = _logits(model)
    top_ref = int(torch.argmax(logits_ref))

    tmp_dir = Path(tempfile.mkdtemp(prefix="preflight_adapter_"))
    try:
        model.save_pretrained(str(tmp_dir / "adapter"))
        n_files = len(list((tmp_dir / "adapter").glob("*")))
    finally:
        del model
        torch.cuda.empty_cache()

    base2 = _load_model(transformers, args.model_dir, torch.bfloat16)
    base2.generation_config = transformers.GenerationConfig()
    base2.to("cuda")
    reloaded = PeftModel.from_pretrained(base2, str(tmp_dir / "adapter"))
    reloaded.eval()
    lora_state_new = {k: v.detach().float().cpu() for k, v in reloaded.state_dict().items()
                      if "lora_" in k}
    weights_equal = (set(lora_state_ref) == set(lora_state_new) and all(
        torch.equal(lora_state_ref[k], lora_state_new[k]) for k in lora_state_ref))
    logits_new = _logits(reloaded)
    max_diff = float((logits_ref - logits_new).abs().max())
    top_new = int(torch.argmax(logits_new))
    gen_out = reloaded.generate(input_ids=ids, attention_mask=mask.to("cuda") if mask is not None else None,
                                max_new_tokens=args.max_new_tokens, do_sample=False,
                                eos_token_id=int(tokenizer.eos_token_id),
                                pad_token_id=int(tokenizer.eos_token_id))
    new_tokens = int(gen_out.shape[1] - ids.shape[1])
    report["save_reload"] = {
        "adapter_files": n_files,
        "lora_tensors": len(lora_state_ref),
        "weights_equal": weights_equal,
        "max_logit_abs_diff": max_diff,
        "argmax_equal": top_ref == top_new,
        "greedy_new_tokens": new_tokens,
    }
    report["elapsed_s"] = round(time.perf_counter() - t0, 1)
    report["ok"] = bool(weights_equal and max_diff < 0.05 and top_ref == top_new)
    shutil.rmtree(tmp_dir, ignore_errors=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[preflight] 保存/重载检查：{report['save_reload']}", flush=True)
    print(f"[preflight] {'通过' if report['ok'] else '未通过'}，用时 {report['elapsed_s']}s -> {args.out}",
          flush=True)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
