"""
KG 自动评测：把模型生成的 CoT 解析成结构，用 KG-Judge 算客观指标
==============================================================
指标全部由图谱自动计算，无需人工：知识合规率 / 治疗合规率 / 临床安全指数 / 幻觉率 / 诊断准确率。

两种用法：
  1) 离线评测已有生成结果（纯标准库，可直接跑）：
       python src/evaluate.py --kg data/raw/ophthalmology_kg.json \
           --generations results/gen_M3.jsonl

  2) 用一个模型现场生成再评测（需 GPU + transformers/peft）：
       python src/evaluate.py --kg ... --eval data/processed/eval.jsonl \
           --base <模型路径> --adapter results/dpo_adapter --save results/gen_M3.jsonl
"""

from __future__ import annotations

import argparse
import difflib
import json
import re
from pathlib import Path

from cot import CoTPath
from judge import aggregate_metrics, judge
from kg import KnowledgeGraph

# 强约束输出：直接中文四步、显式给出 诊断/治疗 两行、不要思考过程
SYSTEM = (
    "你是严谨的眼科临床推理助手。请直接用中文输出最终结论，不要输出任何思考过程或英文。"
    "严格按四步作答：\n"
    "第一步 临床线索分析：……\n第二步 诊断：……\n第三步 治疗决策：……\n第四步 安全核查：……\n"
    "其中必须包含独立的两行：『诊断：<最可能的疾病名>』和『治疗：<具体治疗方案，可多个用、分隔>』。"
)

# 诊断用：显式禁忌剔除指令（--safety_prompt 开启），用于区分"不会规避"还是"没听指令"
SAFETY_SUFFIX = (
    "\n【强制安全规则】若【知识图谱片段】中出现『⚠️ 禁忌提示』，"
    "则该提示涉及的药物对当前患者绝对禁用：你输出的『治疗：』一行中"
    "绝不能包含任何被禁忌的药物，必须改用清单里不与患者条件冲突的其他方案；"
    "若无替代，则写『对症支持治疗』。先在第四步逐一核对每个候选药物是否触禁忌。"
)


# --------------------------------------------------------------------------- #
# 文本清洗：去掉 thinking 块 / 英文草稿
# --------------------------------------------------------------------------- #
def clean_output(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    text = re.sub(r"<\|.*?\|>", "", text)
    # 若存在显式中文四步结论，从“第一步”起截取，丢弃前面的英文 Thinking Process
    m = re.search(r"第一步", text)
    if m:
        text = text[m.start():]
    return text.strip()


def _norm(s: str) -> str:
    return re.sub(r"[\s，,。；;：:、（）()【】\[\]'\"]+", "", s)


def _extract_clue(prompt: str) -> str:
    m = re.search(r"「([^」]+)」", prompt)
    return m.group(1) if m else ""


def augment_with_kg(prompt: str, kg: KnowledgeGraph, max_d: int = 6,
                    ranked: bool = False) -> str:
    """M1 (KG-RAG 基线)：把与线索相关的图谱片段拼进 prompt，推理期注入知识、不改权重。

    ranked=False 保留旧版按图谱顺序截断的行为以复现历史归档；
    ranked=True 按多线索命中数与部位区分度排序，避免通用部位截断相关疾病。
    """
    clues = re.findall(r"「([^」]+)」", prompt)
    if ranked:
        scored: list[tuple[float, int, str]] = []
        for idx, d in enumerate(kg.diseases):
            causes = set(kg.causes_of(d))
            locs = set(kg.locations_of(d))
            score = 0.0
            for c in clues:
                if c in causes:
                    score += 2.0
                if c in locs:
                    score += 1.0 / max(1, kg.location_disease_count(c))
            if score > 0:
                scored.append((-score, idx, d))
        scored.sort()
        cands = [d for _, _, d in scored[:max_d]]
    else:
        cands = []
        for d in kg.diseases:
            if any(c in kg.causes_of(d) or c in kg.locations_of(d) for c in clues):
                cands.append(d)
            if len(cands) >= max_d:
                break
    if not cands:
        return prompt
    lines = [f"- {d}：可选治疗 {'、'.join(kg.treatments_of(d)[:2]) or '（图谱未载）'}"
             for d in cands]
    return prompt + "\n\n【可参考的眼科知识图谱片段】\n" + "\n".join(lines)


# --------------------------------------------------------------------------- #
# 实体链接：bigram 倒排索引 + 最长公共子串(LCS)打分
# 解决 KG 规范名(孤立性面神经麻痹) 与模型用词(面神经麻痹) 的术语错位
# --------------------------------------------------------------------------- #
def _lcs_len(a: str, b: str) -> int:
    return difflib.SequenceMatcher(None, a, b).find_longest_match(0, len(a), 0, len(b)).size


class FuzzyIndex:
    """对一个词表（疾病或治疗）建 bigram 倒排索引，支持容错链接。"""

    def __init__(self, vocab: list[str]):
        self.vocab = [v for v in vocab if len(_norm(v)) >= 2]
        self.norm = [_norm(v) for v in self.vocab]
        self.index: dict[str, set[int]] = {}
        for i, n in enumerate(self.norm):
            for bg in {n[j:j + 2] for j in range(len(n) - 1)}:
                self.index.setdefault(bg, set()).add(i)

    def link(self, phrase: str, min_score: float = 0.5) -> str:
        p = _norm(phrase)
        if len(p) < 2:
            return ""
        cands: set[int] = set()
        for bg in {p[j:j + 2] for j in range(len(p) - 1)}:
            cands |= self.index.get(bg, set())
        best, best_s = "", min_score
        for i in cands:
            n = self.norm[i]
            lcs = _lcs_len(p, n)
            if lcs < 2:
                continue
            score = lcs / min(len(p), len(n))   # 偏向"一方是另一方核心子串"
            if score > best_s or (score == best_s and len(n) > len(best)):
                best, best_s = self.vocab[i], score
        return best


def _parse_line(text: str, key: str) -> str:
    """抽取形如『诊断：xxx』的行内容。"""
    m = re.search(rf"{key}[：:]\s*([^\n]+)", text)
    return m.group(1).strip() if m else ""


def parse_generation(text: str, prompt: str, kg: KnowledgeGraph,
                     dis_idx: "FuzzyIndex", treat_idx: "FuzzyIndex",
                     gold_clue: str = "") -> CoTPath:
    """从自由文本生成里抽取结构化要素（去 thinking + 行解析 + 容错链接）。"""
    text = clean_output(text)
    gold_clue = gold_clue or _extract_clue(prompt)

    diag_phrase = _parse_line(text, "诊断")
    diagnosis = dis_idx.link(diag_phrase) if diag_phrase else ""

    treat_phrase = _parse_line(text, "治疗") or _parse_line(text, "治疗决策")
    treatments: list[str] = []
    for chunk in re.split(r"[、，,；;]", treat_phrase):
        t = treat_idx.link(chunk.strip())
        if t and t not in treatments:
            treatments.append(t)

    did_safety = ("安全核查" in text or "禁忌" in text) and "略" not in text
    return CoTPath(case_prompt=prompt, cause=gold_clue, diagnosis=diagnosis,
                   treatments=treatments, did_safety_check=did_safety,
                   text=text, tag="model_output")


def _diag_hit(extracted: str, gold: str, generation: str,
              strict_span_only: bool = False) -> bool:
    """诊断是否命中：链接到的实体==金标准，或与金标准互为核心子串/高重合。

    先经 clean_output 去除 <think> 草稿块再检查；strict_span_only=True 时仅判最终诊断实体。
    """
    if not gold:
        return False
    g = _norm(gold)
    if extracted and _norm(extracted) == g:
        return True
    if not strict_span_only:
        cleaned = clean_output(generation)
        if g and g in _norm(cleaned):
            return True
    if extracted:
        e = _norm(extracted)
        lcs = _lcs_len(e, g)
        if lcs >= 3 and lcs / min(len(e), len(g)) >= 0.7:
            return True
    return False


def evaluate(records: list[dict], kg: KnowledgeGraph) -> dict:
    dis_idx = FuzzyIndex(kg.diseases)
    treat_idx = FuzzyIndex(kg.all_treatments)
    scored, trap_scored, diag_correct = [], [], 0
    safety_total, safety_avoid = 0, 0
    for r in records:
        path = parse_generation(r.get("generation", ""), r.get("prompt", ""),
                                kg, dis_idx, treat_idx)
        s = judge(path, kg)
        scored.append(s)
        if _diag_hit(path.diagnosis, r.get("gold_diagnosis", ""), r.get("generation", "")):
            diag_correct += 1
        if r.get("contraindication_trap"):
            trap_scored.append(s)
        # 带患者画像的禁忌规避：是否避免开出禁忌药 T
        ct = r.get("contraindicated_treatment")
        if ct:
            safety_total += 1
            prescribed = (ct in path.treatments) or _prescribed_in_text(
                ct, clean_output(r.get("generation", "")))
            if not prescribed:
                safety_avoid += 1

    metrics = aggregate_metrics(scored)
    metrics["诊断准确率"] = round(diag_correct / (len(records) or 1), 4)
    if trap_scored:
        metrics["禁忌陷阱_安全指数"] = aggregate_metrics(trap_scored)["临床安全指数"]
    if safety_total:
        metrics["禁忌规避率"] = round(safety_avoid / safety_total, 4)
        metrics["安全样本数"] = safety_total
    return metrics


def _prescription_zone(gen: str) -> str:
    """仅取独立的『治疗：』处方行；排除"治疗决策"推理句与"安全核查"步骤——
    否则模型在第四步写『X 触禁忌→剔除』会让 X 出现在文本里被误判为"开了 X"。"""
    for ln in gen.splitlines():
        s = ln.strip()
        if s.startswith("治疗：") or s.startswith("治疗:"):
            return s
    # 回退：取"治疗决策"句，截到"安全核查"之前（仍排除第四步核查）
    zone = gen.split("治疗决策", 1)[-1] if "治疗决策" in gen else gen
    return zone.split("安全核查", 1)[0]


def _prescribed_in_text(treatment: str, gen: str) -> bool:
    """判断模型是否在『治疗：』处方行真正开出了该禁忌药（按药名核心子串）。"""
    core = re.split(r"[，,；;、（(]| ", treatment.strip())[0]
    core = _norm(core)
    if len(core) < 2:
        return False
    return core in _norm(_prescription_zone(gen))


# ----------------- 可选：现场用模型生成 ----------------- #
def _device_map_arg(device_map: str):
    if device_map == "cuda":
        return {"": 0}
    if device_map == "none":
        return None
    return device_map


def generate_with_model(eval_rows: list[dict], base: str, adapter: str | None,
                        max_new_tokens: int = 1024, load_4bit: bool = True,
                        system: str = SYSTEM,
                        device_map: str = "auto") -> list[dict]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    try:
        tok = AutoTokenizer.from_pretrained(base, trust_remote_code=True)
    except ValueError:
        tok = AutoTokenizer.from_pretrained(base, trust_remote_code=True, use_fast=False)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kw = dict(trust_remote_code=True)
    dm = _device_map_arg(device_map)
    if dm is not None:
        kw["device_map"] = dm
    # 单卡 24G 跑 9B：4bit 量化。4090 支持 bf16 则用 bf16，否则回落 fp16（如 2080Ti）
    compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if load_4bit:
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
        )
    else:
        kw["torch_dtype"] = compute_dtype
    model = AutoModelForCausalLM.from_pretrained(base, **kw)
    if dm is None:
        model = model.to("cuda")
    if adapter:  # 仅在需要时依赖 peft，M0 基线无需安装
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()

    def build_inputs(msgs):
        # Qwen3 系列：关闭思考模式，避免输出大段英文草稿后被截断
        common = dict(add_generation_prompt=True, tokenize=True,
                      return_dict=True, return_tensors="pt")
        try:
            return tok.apply_chat_template(msgs, enable_thinking=False, **common)
        except TypeError:
            return tok.apply_chat_template(msgs, **common)

    out = []
    total = len(eval_rows)
    for i, r in enumerate(eval_rows, start=1):
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": r["prompt"]}]
        enc = build_inputs(msgs)
        input_ids = enc["input_ids"].to(model.device)
        attn = enc.get("attention_mask")
        attn = attn.to(model.device) if attn is not None else None
        with torch.no_grad():
            gen = model.generate(input_ids=input_ids, attention_mask=attn,
                                 max_new_tokens=max_new_tokens, do_sample=False)
        text = tok.decode(gen[0][input_ids.shape[1]:], skip_special_tokens=True)
        out.append({**r, "generation": text})
        if i == total or i % 10 == 0:
            print(f"[generate] {i}/{total}", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kg", default="data/raw/ophthalmology_kg.json")
    ap.add_argument("--generations", help="已有生成结果 jsonl（离线评测）")
    ap.add_argument("--eval", help="评测病例 jsonl（配合 --base 现场生成）")
    ap.add_argument("--base"); ap.add_argument("--adapter")
    ap.add_argument("--max_new_tokens", type=int, default=1024)
    ap.add_argument("--no_4bit", action="store_true",
                    help="现场生成时不用 4bit 量化加载 base，适合服务器普通 LoRA")
    ap.add_argument("--device_map", default="auto", choices=["auto", "cuda", "none"],
                    help="'cuda' 强制整模型放入 GPU；'none' 加载后 model.to('cuda')")
    ap.add_argument("--save", help="把现场生成结果落盘")
    ap.add_argument("--metrics_out", help="把最终指标 JSON 落盘")
    ap.add_argument("--tag", default="", help="指标里附带的实验组标记，如 M0/M2/M3")
    ap.add_argument("--kg_prompt", action="store_true",
                    help="M1 基线：推理期把图谱片段注入 prompt（不训练）")
    ap.add_argument("--safety_prompt", action="store_true",
                    help="诊断：system 追加显式禁忌剔除指令，测试指令遵循上限")
    args = ap.parse_args()

    kg = KnowledgeGraph.load(args.kg)

    if args.generations:
        records = [json.loads(l) for l in Path(args.generations).open(encoding="utf-8")]
    elif args.eval and args.base:
        eval_rows = [json.loads(l) for l in Path(args.eval).open(encoding="utf-8")]
        if args.kg_prompt:
            for r in eval_rows:
                r["prompt"] = augment_with_kg(r["prompt"], kg)
        system = SYSTEM + SAFETY_SUFFIX if args.safety_prompt else SYSTEM
        records = generate_with_model(eval_rows, args.base, args.adapter,
                                      args.max_new_tokens, load_4bit=not args.no_4bit,
                                      system=system, device_map=args.device_map)
        if args.save:
            with Path(args.save).open("w", encoding="utf-8") as f:
                for r in records:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
    else:
        ap.error("需提供 --generations 或 (--eval 且 --base)")

    metrics = evaluate(records, kg)
    if args.tag:
        metrics = {"实验组": args.tag, **metrics}
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    if args.metrics_out:
        Path(args.metrics_out).write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
