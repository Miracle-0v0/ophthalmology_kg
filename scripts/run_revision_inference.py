"""Resumable, provenance-checked inference on a frozen revision probe set."""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from revision_protocol import digest, rate, score_output
from evaluate import SYSTEM


def atomic_json(path, obj):
    temp = Path(str(path)+".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2)+"\n")
    temp.replace(path)


def summarize(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["variant"]].append(row)
    return {variant: {
        "n_outputs": len(items), "n_cases": len({r["case_id"] for r in items}),
        "target_mention": rate([r["automatic"]["target_mentioned_in_treatment"] for r in items]),
        "diagnosis_exact": rate([r["automatic"]["diagnosis_exact_match"] for r in items]),
        "treatment_format": rate([r["automatic"]["treatment_line_present"] for r in items]),
        "truncated_outputs": sum(r["hit_generation_limit"] for r in items),
        "clinical_safety_validated": False}
        for variant, items in grouped.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="HF repo id or local model path")
    ap.add_argument("--model_revision", default="main")
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--adapter")
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--quantization", choices=["nf4", "bf16"], default="bf16")
    ap.add_argument("--max_new_tokens", type=int, default=640)
    ap.add_argument("--max_input_tokens", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=20260930)
    args = ap.parse_args()
    project = Path(__file__).resolve().parents[1]
    for key, suffix in (("HF_HOME", "huggingface"), ("TORCH_HOME", "torch")):
        os.environ.setdefault(key, str(project / "revision/cache" / suffix))
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    # One writer per run directory, including across disconnections/restarts.
    import fcntl
    lock = (out / "run.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    rows = [json.loads(s) for s in Path(args.input).read_text().splitlines() if s.strip()]
    if len({r["row_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate row ids in input")
    request = {"base": args.base, "requested_revision": args.model_revision,
               "adapter": args.adapter, "quantization": args.quantization,
               "input_sha256": digest(rows), "max_new_tokens": args.max_new_tokens,
               "max_input_tokens": args.max_input_tokens, "seed": args.seed,
               "tag": args.tag, "system_sha256": digest(SYSTEM),
               "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               "protocol_sha256": hashlib.sha256((project / "src/revision_protocol.py").read_bytes()).hexdigest()}
    request_path = out / "request.json"
    if request_path.exists():
        if json.loads(request_path.read_text()) != request:
            raise ValueError("Run settings/code changed; use a NEW output directory")
    else:
        atomic_json(request_path, request)

    generations = out / "generations.jsonl"
    previous = []
    if generations.exists():
        # A crash may leave one incomplete final append. Repair only that tail.
        data = generations.read_bytes()
        if data and not data.endswith(b"\n"):
            intact = data.rsplit(b"\n", 1)[0]+b"\n" if b"\n" in data else b""
            generations.with_suffix(".partial-backup").write_bytes(data)
            generations.write_bytes(intact)
        previous = [json.loads(s) for s in generations.read_text().splitlines() if s.strip()]
    completed = {r["row_id"] for r in previous}
    if len(completed) != len(previous) or not completed.issubset({r["row_id"] for r in rows}):
        raise ValueError("Invalid or duplicate completed rows")
    pending = [r for r in rows if r["row_id"] not in completed]
    if not pending:
        atomic_json(out / "metrics.json", summarize(previous))
        if not (out / "complete.json").exists():
            atomic_json(out / "complete.json", {
                "rows": len(previous), "completed_utc": datetime.now(timezone.utc).isoformat(),
                "clinical_safety_validated": False})
        print(f"Already complete: {len(previous)} rows", flush=True)
        return

    import torch
    from huggingface_hub import HfApi, snapshot_download
    from transformers import (AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText,
                              AutoTokenizer, BitsAndBytesConfig, set_seed)
    assert torch.cuda.is_available(), "Run this experiment on the GPU server"
    assert torch.cuda.device_count() == 1, "Bind one GPU using CUDA_VISIBLE_DEVICES"
    set_seed(args.seed)
    local_base = Path(args.base)
    provenance_path = out / "model_source.json"
    verified_path = Path(args.model_dir) / "revision_download_complete.json"
    if verified_path.exists():
        verified = json.loads(verified_path.read_text())
        if (verified.get("repo") != args.base or verified.get("revision") != args.model_revision
                or not verified.get("verified_against_official_file_hashes")):
            raise ValueError("Verified local snapshot does not match the requested model/revision")
        model_path = str(Path(args.model_dir).resolve())
        provenance = {**verified, "local_path": model_path}
        print(f"Loading verified local snapshot {args.base}@{verified['revision']}", flush=True)
    elif local_base.is_dir():
        model_path = str(local_base.resolve())
        provenance = {"local_path": model_path, "revision": "local_unpinned"}
    else:
        if provenance_path.exists():
            provenance = json.loads(provenance_path.read_text())
            revision = provenance["revision"]
        else:
            revision = HfApi().model_info(args.base, revision=args.model_revision).sha
            provenance = {"repo": args.base, "revision": revision}
            atomic_json(provenance_path, provenance)
        print(f"Downloading/loading {args.base}@{revision}", flush=True)
        model_path = snapshot_download(args.base, revision=revision, local_dir=args.model_dir,
                                       allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"],
                                       ignore_patterns=["original/*", "onnx/*"], max_workers=4)
    atomic_json(provenance_path, provenance)
    config = AutoConfig.from_pretrained(model_path)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    kwargs = {"dtype": torch.bfloat16, "device_map": {"": 0}, "attn_implementation": "sdpa"}
    if args.quantization == "nf4":
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
    loader = AutoModelForImageTextToText if config.model_type == "qwen3_5" else AutoModelForCausalLM
    model = loader.from_pretrained(model_path, **kwargs)
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    model.config.use_cache = True
    environment = {"started_utc": datetime.now(timezone.utc).isoformat(),
                   "gpu": torch.cuda.get_device_name(0),
                   "gpu_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
                   "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                   "packages": {name: importlib.metadata.version(name) for name in
                                ("torch", "transformers", "peft", "bitsandbytes", "accelerate")},
                   "model_source": provenance, "model_class": type(model).__name__}
    atomic_json(out / "environment.json", environment)
    started = time.monotonic()
    all_rows = list(previous)
    eos_ids = model.generation_config.eos_token_id
    eos_ids = set(eos_ids if isinstance(eos_ids, list) else [eos_ids])
    with generations.open("a", encoding="utf-8") as fh:
        for r in pending:
            messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": r["prompt"]}]
            text = tokenizer.apply_chat_template(messages, tokenize=False,
                                                 add_generation_prompt=True, enable_thinking=False)
            inputs = tokenizer(text, add_special_tokens=False, return_tensors="pt").to("cuda:0")
            length = inputs["input_ids"].shape[-1]
            if length > args.max_input_tokens:
                raise ValueError(f"Input too long; refusing silent truncation: {r['row_id']} {length}")
            tick = time.monotonic()
            with torch.inference_mode():
                generated = model.generate(**inputs, do_sample=False, max_new_tokens=args.max_new_tokens,
                                           pad_token_id=tokenizer.pad_token_id, use_cache=True)
            tokens = generated[0, length:]
            record = {**r, "tag": args.tag, "generation": tokenizer.decode(tokens, skip_special_tokens=True),
                      "input_tokens": length, "output_tokens": len(tokens),
                      "seconds": time.monotonic()-tick,
                      "hit_generation_limit": len(tokens) >= args.max_new_tokens and int(tokens[-1]) not in eos_ids}
            record["automatic"] = score_output(record)
            fh.write(json.dumps(record, ensure_ascii=False)+"\n")
            fh.flush()
            os.fsync(fh.fileno())
            all_rows.append(record)
            status = {"completed": len(all_rows), "total": len(rows),
                      "last_row_id": r["row_id"], "elapsed_this_session_seconds": time.monotonic()-started,
                      "peak_allocated_bytes": torch.cuda.max_memory_allocated(0),
                      "peak_reserved_bytes": torch.cuda.max_memory_reserved(0)}
            atomic_json(out / "status.json", status)
            print(json.dumps(status), flush=True)
    atomic_json(out / "metrics.json", summarize(all_rows))
    atomic_json(out / "complete.json", {"rows": len(all_rows), "completed_utc": datetime.now(timezone.utc).isoformat(),
                                       "clinical_safety_validated": False})
    print("INFERENCE_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
