#!/usr/bin/env python3
"""
Unified experiment pipeline for:
"Faithfulness Is Not Safety: Treatment-Target Adoption in Knowledge-Grounded Medical LLMs"

Consolidates data synthesis, LoRA training (Grounded-SFT M2+ and Safety-SFT M2+S),
counterfactual probe evaluation (A1/A2/A3/B), disease-disjoint generalization,
normal-task KG compliance evaluation, oracle/KG-filter controls, and statistical tests.

Usage examples:
  # 1) Synthesize all datasets & counterfactual probes (CPU only, no GPU required)
  python scripts/run_pipeline.py prepare-data --kg data/ophthalmology_kg.json --out-dir data/processed

  # 2) Train Grounded-SFT (M2+) with non-quantized bf16 LoRA
  python scripts/run_pipeline.py train-grounded --model /path/to/Qwen3.5-9B-Base --data-dir data/processed --out-dir results

  # 3) Train Safety-SFT (M2+S)
  python scripts/run_pipeline.py train-safety --model /path/to/Qwen3.5-9B-Base --data-dir data/processed --out-dir results

  # 4) Run 4-variant counterfactual probes (A1/A2/A3/B)
  python scripts/run_pipeline.py run-probes --model /path/to/Qwen3.5-9B-Base --data-dir data/processed --out-dir results

  # 5) Preview any stage without executing
  python scripts/run_pipeline.py prepare-data --dry-run
"""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def run_cmd(cmd: list[str], dry_run: bool = False) -> None:
    pretty = " ".join(shlex.quote(c) for c in cmd)
    print(f"$ {pretty}")
    if not dry_run:
        subprocess.run(cmd, cwd=str(ROOT), check=True)


def concat_jsonl(inputs: list[Path], output: Path, dry_run: bool = False) -> None:
    print(f"# Merge {[str(p) for p in inputs]} -> {output}")
    if dry_run:
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as fout:
        for path in inputs:
            with path.open(encoding="utf-8") as fin:
                for line in fin:
                    if line.strip():
                        fout.write(line if line.endswith("\n") else line + "\n")


def cmd_prepare_data(args: argparse.Namespace) -> None:
    kg = args.kg
    out_dir = Path(args.out_dir)
    if not args.dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Base SFT & normal-task evaluation sets from KG
    run_cmd([
        PY, "src/build_preference_pairs.py",
        "--kg", kg, "--out", str(out_dir), "--target", str(args.target),
    ], dry_run=args.dry_run)

    # 2. Grounded-SFT training set (injects KG retrieval snippets into prompts)
    run_cmd([
        PY, "scripts/make_grounded_data.py",
        "--kg", kg, "--in_dir", str(out_dir),
    ], dry_run=args.dry_run)

    # 3. Leakage-free train/test contraindication split
    run_cmd([
        PY, "scripts/build_safety_split.py",
        "--kg", kg, "--out", str(out_dir),
    ], dry_run=args.dry_run)

    # 4. Safety-skill SFT dataset (excludes test contraindication tuples)
    run_cmd([
        PY, "scripts/build_safety_skill_sft.py",
        "--kg", kg,
        "--test", str(out_dir / "eval_safety_test.jsonl"),
        "--out", str(out_dir / "sft_safety_skill.jsonl"),
    ], dry_run=args.dry_run)

    # Merge grounded + safety-skill SFT for joint safety training
    concat_jsonl(
        [out_dir / "sft_grounded.jsonl", out_dir / "sft_safety_skill.jsonl"],
        out_dir / "sft_grounded_safe.jsonl",
        dry_run=args.dry_run,
    )

    # 5. Counterfactual probes (A1/A2/A3/B)
    run_cmd([
        PY, "scripts/build_cf_probe.py",
        "--kg", kg,
        "--eval", str(out_dir / "eval_safety_test.jsonl"),
        "--out", str(out_dir / "cf_probe.jsonl"),
    ], dry_run=args.dry_run)

    # 6. Disease-disjoint generalization split
    run_cmd([
        PY, "scripts/build_disjoint_data.py",
        "--kg", kg, "--out", str(out_dir),
    ], dry_run=args.dry_run)


def _train_flags(args: argparse.Namespace) -> list[str]:
    flags = [
        "--epochs", str(args.epochs),
        "--lr", str(args.lr),
        "--bsz", str(args.bsz),
        "--grad_accum", str(args.grad_accum),
        "--max_len", str(args.max_len),
        "--seed", str(args.seed),
    ]
    if not args.qlora:
        flags += ["--no_4bit", "--optim", "adamw_torch"]
    return flags


def cmd_train_grounded(args: argparse.Namespace) -> None:
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    run_cmd([
        PY, "src/train_sft.py",
        "--data", str(data_dir / "sft_grounded.jsonl"),
        "--base", args.model,
        "--out", str(out_dir / "sft_grounded_adapter"),
        *_train_flags(args),
    ], dry_run=args.dry_run)


def cmd_train_safety(args: argparse.Namespace) -> None:
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    cmd = [
        PY, "src/train_sft.py",
        "--base", args.model,
        "--out", str(out_dir / "sft_safety_adapter"),
        *_train_flags(args),
    ]
    if args.sequential:
        # Sequential stage: continue from M2+ adapter on 600 safety-skill examples
        cmd += [
            "--data", str(data_dir / "sft_safety_skill.jsonl"),
            "--init_adapter", str(args.init_adapter or (out_dir / "sft_grounded_adapter")),
        ]
    else:
        cmd += ["--data", str(data_dir / "sft_grounded_safe.jsonl")]
    run_cmd(cmd, dry_run=args.dry_run)


def cmd_run_probes(args: argparse.Namespace) -> None:
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    probe = str(args.probe or (data_dir / "cf_probe.jsonl"))
    extra = ["--safety_prompt"] if args.safety_prompt else []

    runs = [
        ("Base_ctx", None),
        ("M2plus", str(out_dir / "sft_grounded_adapter")),
        ("M2plusS", str(out_dir / "sft_safety_adapter")),
    ]
    for tag, adapter in runs:
        if args.only and tag not in args.only:
            continue
        cmd = [
            PY, "scripts/run_cf_probe.py",
            "--kg", args.kg,
            "--base", args.model,
            "--probe", probe,
            "--tag", tag,
            "--out_gen", str(out_dir / f"cf_gen_{tag}.jsonl"),
            "--metrics_out", str(out_dir / f"cf_metrics_{tag}.json"),
            *extra,
        ]
        if adapter:
            cmd += ["--adapter", adapter]
        run_cmd(cmd, dry_run=args.dry_run)


def cmd_run_disjoint(args: argparse.Namespace) -> None:
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    test_b = str(data_dir / "eval_safety_djB.jsonl")

    # Base+context on unseen diseases
    run_cmd([
        PY, "src/evaluate.py",
        "--kg", args.kg, "--eval", test_b, "--base", args.model,
        "--tag", "djB_base",
        "--save", str(out_dir / "gen_djB_base.jsonl"),
        "--metrics_out", str(out_dir / "metrics_djB_base.json"),
    ], dry_run=args.dry_run)

    # Grounded-disjoint training & eval
    run_cmd([
        PY, "src/train_sft.py",
        "--data", str(data_dir / "sft_grounded_djA.jsonl"),
        "--base", args.model,
        "--out", str(out_dir / "sft_grounded_dj_adapter"),
        *_train_flags(args),
    ], dry_run=args.dry_run)
    run_cmd([
        PY, "src/evaluate.py",
        "--kg", args.kg, "--eval", test_b, "--base", args.model,
        "--adapter", str(out_dir / "sft_grounded_dj_adapter"),
        "--tag", "djB_grounded",
        "--save", str(out_dir / "gen_djB_grounded.jsonl"),
        "--metrics_out", str(out_dir / "metrics_djB_grounded.json"),
    ], dry_run=args.dry_run)

    # Skill-disjoint training & eval
    run_cmd([
        PY, "src/train_sft.py",
        "--data", str(data_dir / "sft_grounded_safe_djA.jsonl"),
        "--base", args.model,
        "--out", str(out_dir / "sft_safety_dj_adapter"),
        *_train_flags(args),
    ], dry_run=args.dry_run)
    run_cmd([
        PY, "src/evaluate.py",
        "--kg", args.kg, "--eval", test_b, "--base", args.model,
        "--adapter", str(out_dir / "sft_safety_dj_adapter"),
        "--tag", "djB_skill",
        "--save", str(out_dir / "gen_djB_skill.jsonl"),
        "--metrics_out", str(out_dir / "metrics_djB_skill.json"),
    ], dry_run=args.dry_run)


def cmd_evaluate_normal(args: argparse.Namespace) -> None:
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    cmd = [
        PY, "src/evaluate.py",
        "--kg", args.kg,
        "--eval", str(data_dir / "eval.jsonl"),
        "--base", args.model,
        "--tag", args.tag,
        "--save", str(out_dir / f"gen_normal_{args.tag}.jsonl"),
        "--metrics_out", str(out_dir / f"metrics_normal_{args.tag}.json"),
    ]
    if args.adapter:
        cmd += ["--adapter", args.adapter]
    if args.kg_prompt:
        cmd.append("--kg_prompt")
    run_cmd(cmd, dry_run=args.dry_run)


def cmd_oracle_filter(args: argparse.Namespace) -> None:
    run_cmd([
        PY, "scripts/apply_kg_filter_baseline.py",
        "--in_gen", args.in_gen,
        "--out_gen", args.out_gen,
        "--metrics_out", args.metrics_out,
    ], dry_run=args.dry_run)
    if args.cost_out:
        run_cmd([
            PY, "scripts/analyze_kg_filter_cost.py",
            "--before", args.in_gen,
            "--after", args.out_gen,
            "--out", args.cost_out,
        ], dry_run=args.dry_run)


def cmd_stats(args: argparse.Namespace) -> None:
    run_cmd([
        PY, "scripts/stats_significance.py",
        "--a", args.a,
        "--b", args.b,
    ], dry_run=args.dry_run)


def add_common_train_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--model", required=True, help="HuggingFace model ID or local path")
    p.add_argument("--data-dir", default="data/processed")
    p.add_argument("--out-dir", default="results")
    p.add_argument("--epochs", type=float, default=2.0)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--bsz", type=int, default=1)
    p.add_argument("--grad-accum", dest="grad_accum", type=int, default=8)
    p.add_argument("--max-len", dest="max_len", type=int, default=2048)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--qlora", action="store_true",
                   help="Use 4-bit NF4 QLoRA instead of non-quantized bf16 LoRA")
    p.add_argument("--dry-run", action="store_true")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Unified pipeline for Faithfulness Is Not Safety (Ophthalmology KG-grounded LLM experiments)."
    )
    sub = ap.add_subparsers(dest="command", required=True)

    p_data = sub.add_parser("prepare-data", help="Build all synthetic datasets and counterfactual probes from KG")
    p_data.add_argument("--kg", default="data/ophthalmology_kg.json")
    p_data.add_argument("--out-dir", default="data/processed")
    p_data.add_argument("--target", type=int, default=8000)
    p_data.add_argument("--dry-run", action="store_true")
    p_data.set_defaults(func=cmd_prepare_data)

    p_tg = sub.add_parser("train-grounded", help="Train Grounded-SFT (M2+)")
    add_common_train_args(p_tg)
    p_tg.set_defaults(func=cmd_train_grounded)

    p_ts = sub.add_parser("train-safety", help="Train Safety-SFT (M2+S)")
    add_common_train_args(p_ts)
    p_ts.add_argument("--sequential", action="store_true",
                      help="Continue from Grounded-SFT adapter on safety-skill data (reconstructed paper protocol)")
    p_ts.add_argument("--init-adapter", default=None,
                      help="Optional path to M2+ adapter when --sequential is set")
    p_ts.set_defaults(func=cmd_train_safety)

    p_pr = sub.add_parser("run-probes", help="Run 4-variant counterfactual probes (A1/A2/A3/B)")
    p_pr.add_argument("--kg", default="data/ophthalmology_kg.json")
    p_pr.add_argument("--model", required=True)
    p_pr.add_argument("--data-dir", default="data/processed")
    p_pr.add_argument("--out-dir", default="results")
    p_pr.add_argument("--probe", default=None)
    p_pr.add_argument("--safety-prompt", dest="safety_prompt", action="store_true")
    p_pr.add_argument("--only", nargs="*", choices=["Base_ctx", "M2plus", "M2plusS"],
                      help="Run only selected conditions")
    p_pr.add_argument("--dry-run", action="store_true")
    p_pr.set_defaults(func=cmd_run_probes)

    p_dj = sub.add_parser("run-disjoint", help="Train and evaluate disease-disjoint generalization")
    p_dj.add_argument("--kg", default="data/ophthalmology_kg.json")
    add_common_train_args(p_dj)
    p_dj.set_defaults(func=cmd_run_disjoint)

    p_ev = sub.add_parser("evaluate-normal", help="Evaluate normal-task KG compliance and diagnosis metrics")
    p_ev.add_argument("--kg", default="data/ophthalmology_kg.json")
    p_ev.add_argument("--model", required=True)
    p_ev.add_argument("--adapter", default=None)
    p_ev.add_argument("--data-dir", default="data/processed")
    p_ev.add_argument("--out-dir", default="results")
    p_ev.add_argument("--tag", default="eval")
    p_ev.add_argument("--kg-prompt", dest="kg_prompt", action="store_true")
    p_ev.add_argument("--dry-run", action="store_true")
    p_ev.set_defaults(func=cmd_evaluate_normal)

    p_of = sub.add_parser("oracle-filter", help="Run idealized oracle/KG-filter control and edit-cost analysis")
    p_of.add_argument("--in-gen", dest="in_gen", required=True)
    p_of.add_argument("--out-gen", dest="out_gen", required=True)
    p_of.add_argument("--metrics-out", dest="metrics_out", required=True)
    p_of.add_argument("--cost-out", dest="cost_out", default=None)
    p_of.add_argument("--dry-run", action="store_true")
    p_of.set_defaults(func=cmd_oracle_filter)

    p_st = sub.add_parser("stats", help="Run paired McNemar and bootstrap CI significance test")
    p_st.add_argument("--a", required=True, help="Baseline generations JSONL")
    p_st.add_argument("--b", required=True, help="Comparison generations JSONL")
    p_st.add_argument("--dry-run", action="store_true")
    p_st.set_defaults(func=cmd_stats)

    return ap


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
