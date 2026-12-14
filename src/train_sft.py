"""
阶段一：KG-CoT 监督微调 (SFT)  —— 对应实验组 M2
================================================
本机适配版：不依赖 trl（避免降级 transformers 破坏 qwen3_5），
仅用 transformers Trainer + peft + 4bit QLoRA，单张 22G 卡可跑 9B。

运行:
  python src/train_sft.py \
      --data data/processed/sft.jsonl \
      --base /home/turing/wjl/workspace/OccuQ/pretrained/Qwen3.5-9B-Base \
      --out results/sft_adapter --max_samples 400 --epochs 1
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from torch.utils.data import Dataset
from transformers import (AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText,
                          AutoTokenizer, BitsAndBytesConfig,
                          Trainer, TrainingArguments, set_seed)

from evaluate import SYSTEM as EVAL_SYSTEM

LEGACY_SYSTEM = (
    "你是严谨的眼科临床推理助手。请直接用中文按四步作答："
    "第一步 临床线索分析；第二步 诊断；第三步 治疗决策；第四步 安全核查；"
    "并包含独立两行『诊断：<疾病>』『治疗：<方案>』。"
)
SYSTEM = EVAL_SYSTEM
IGNORE = -100


def _device_map_arg(device_map: str):
    if device_map == "cuda":
        return {"": 0}
    if device_map == "none":
        return None
    return device_map


def make_tokenize_fn(tok, max_len: int, system_prompt: str = SYSTEM):
    def _tok(ex):
        sys_user = [{"role": "system", "content": system_prompt},
                    {"role": "user", "content": ex["prompt"]}]
        try:
            prompt_text = tok.apply_chat_template(sys_user, add_generation_prompt=True,
                                                  tokenize=False, enable_thinking=False)
            full_text = tok.apply_chat_template(
                sys_user + [{"role": "assistant", "content": ex["completion"]}],
                add_generation_prompt=False, tokenize=False, enable_thinking=False)
        except TypeError:
            prompt_text = tok.apply_chat_template(sys_user, add_generation_prompt=True, tokenize=False)
            full_text = tok.apply_chat_template(
                sys_user + [{"role": "assistant", "content": ex["completion"]}],
                add_generation_prompt=False, tokenize=False)
        prompt_ids = tok(prompt_text, add_special_tokens=False)["input_ids"]
        full_ids = tok(full_text, add_special_tokens=False)["input_ids"]
        if full_ids[:len(prompt_ids)] != prompt_ids:
            raise ValueError("Chat-template prompt is not a prefix of the completed example; "
                             "refusing to mask supervision at an incorrect token boundary")
        full_ids = full_ids[:max_len]
        labels = list(full_ids)
        for i in range(min(len(prompt_ids), len(labels))):
            labels[i] = IGNORE   # 屏蔽 prompt 部分，只对 assistant 计损失
        return {"input_ids": full_ids, "labels": labels,
                "attention_mask": [1] * len(full_ids)}
    return _tok


class JsonlSftDataset(Dataset):
    def __init__(self, path: str, tok, max_len: int, max_samples: int = 0,
                 system_prompt: str = SYSTEM):
        tokenize = make_tokenize_fn(tok, max_len, system_prompt=system_prompt)
        self.rows = []
        with Path(path).open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = tokenize(json.loads(line))
                if not any(label != IGNORE for label in row["labels"]):
                    raise ValueError(f"Sample {len(self.rows)} has no supervised tokens after truncation; "
                                     "increase --max_len or fix the data before training")
                self.rows.append(row)
                if max_samples > 0 and len(self.rows) >= max_samples:
                    break

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        return self.rows[idx]


def collate(batch, pad_id):
    maxlen = max(len(b["input_ids"]) for b in batch)
    out = {"input_ids": [], "labels": [], "attention_mask": []}
    for b in batch:
        pad = maxlen - len(b["input_ids"])
        out["input_ids"].append(b["input_ids"] + [pad_id] * pad)
        out["labels"].append(b["labels"] + [IGNORE] * pad)
        out["attention_mask"].append(b["attention_mask"] + [0] * pad)
    return {k: torch.tensor(v) for k, v in out.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/sft.jsonl")
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", default="results/sft_adapter")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--bsz", type=int, default=1)
    ap.add_argument("--grad_accum", type=int, default=16)
    ap.add_argument("--max_len", type=int, default=1024)
    ap.add_argument("--max_samples", type=int, default=0, help=">0 时只用前 N 条，加速")
    ap.add_argument("--seed", type=int, default=42, help="模型初始化、数据顺序及 Trainer 的固定种子")
    ap.add_argument("--init_adapter", help="Continue an existing adapter with trainable weights (M2+S)")
    ap.add_argument("--max_steps", type=int, default=-1, help="Positive value only for a separate training preflight")
    ap.add_argument("--save_steps", type=int, default=100)
    ap.add_argument("--resume_from_checkpoint")
    ap.add_argument("--no_4bit", action="store_true",
                    help="服务器显存足够时使用普通 LoRA（bf16/fp16），不走 4bit QLoRA")
    ap.add_argument("--optim", default="paged_adamw_8bit",
                    help="Trainer optimizer；--no_4bit 时建议 adamw_torch")
    ap.add_argument("--device_map", default="auto", choices=["auto", "cuda", "none"],
                    help="'cuda' 强制整模型放入 GPU；'none' 加载后 model.to('cuda')")
    ap.add_argument("--use_legacy_system", action="store_true",
                    help="复现历史训练时使用旧版简短 SYSTEM 提示；默认与 evaluate.SYSTEM 对齐")
    args = ap.parse_args()
    set_seed(args.seed)  # Must precede LoRA initialization, not just Trainer creation.

    try:
        tok = AutoTokenizer.from_pretrained(args.base, trust_remote_code=True)
    except ValueError:
        tok = AutoTokenizer.from_pretrained(args.base, trust_remote_code=True, use_fast=False)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    # 4090/GB10 用 bf16 计算，老卡回落 fp16
    _bf16 = torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if _bf16 else torch.float16
    dm = _device_map_arg(args.device_map)
    model_kw = dict(dtype=dtype, trust_remote_code=True, attn_implementation="sdpa")
    config = AutoConfig.from_pretrained(args.base)
    # Match the inference loader so saved adapter module paths are identical.
    loader = AutoModelForImageTextToText if config.model_type == "qwen3_5" else AutoModelForCausalLM
    if dm is not None:
        model_kw["device_map"] = dm
    if args.no_4bit:
        model = loader.from_pretrained(args.base, **model_kw)
        if dm is None:
            model = model.to("cuda")
        model.gradient_checkpointing_enable()
    else:
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                 bnb_4bit_compute_dtype=dtype)
        model_kw["quantization_config"] = bnb
        model = loader.from_pretrained(args.base, **model_kw)
        if dm is None:
            model = model.to("cuda")
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model.config.use_cache = False
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
    if args.init_adapter:
        model = PeftModel.from_pretrained(model, args.init_adapter, is_trainable=True)
    else:
        model = get_peft_model(model, lora)
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    model.print_trainable_parameters()

    active_system = LEGACY_SYSTEM if args.use_legacy_system else SYSTEM
    ds = JsonlSftDataset(args.data, tok, args.max_len, args.max_samples, system_prompt=active_system)

    # New Transformers accepts a ratio in warmup_steps and removed warmup_ratio.
    warmup = ({"warmup_ratio": 0.03} if "warmup_ratio" in inspect.signature(TrainingArguments).parameters
              else {"warmup_steps": 0.03})
    targs = TrainingArguments(
        output_dir=args.out, num_train_epochs=args.epochs,
        per_device_train_batch_size=args.bsz, gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr, bf16=_bf16, fp16=not _bf16, logging_steps=1 if args.max_steps > 0 else 5,
        save_strategy="no" if args.max_steps > 0 else "steps", save_steps=args.save_steps,
        save_total_limit=2, max_steps=args.max_steps,
        report_to=[], optim=args.optim, lr_scheduler_type="cosine", **warmup,
        seed=args.seed, data_seed=args.seed,
    )
    Path(args.out).mkdir(parents=True, exist_ok=True)
    manifest = {**vars(args), "data_sha256": hashlib.sha256(Path(args.data).read_bytes()).hexdigest(),
                "n_examples": len(ds), "effective_batch_size": args.bsz * args.grad_accum,
                "input_tokens": sum(len(r["input_ids"]) for r in ds.rows),
                "supervised_tokens": sum(sum(x != IGNORE for x in r["labels"]) for r in ds.rows),
                "precision": str(dtype), "quantization": "none" if args.no_4bit else "nf4",
                "torch": torch.__version__, "lora_r": 16, "lora_alpha": 32,
                "enable_thinking": False, "warmup": warmup,
                "model_class": type(model.base_model.model).__name__,
                "training_stage": "continue_adapter" if args.init_adapter else "from_base",
                "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    if args.init_adapter:
        manifest["initial_adapter_hashes"] = {
            f.name: hashlib.sha256(f.read_bytes()).hexdigest()
            for f in Path(args.init_adapter).glob("adapter*") if f.is_file()}
    (Path(args.out) / "experiment_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    trainer = Trainer(model=model, args=targs, train_dataset=ds,
                      data_collator=lambda b: collate(b, tok.pad_token_id))
    result = trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    (Path(args.out) / "training_metrics.json").write_text(
        json.dumps({**result.metrics, "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                    "peak_reserved_bytes": torch.cuda.max_memory_reserved()}, indent=2))
    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    print(f"[done] SFT adapter saved to {args.out}")


if __name__ == "__main__":
    main()
