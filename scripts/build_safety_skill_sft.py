"""
安全技能 SFT 合成（药物无关、可泛化）
====================================
诊断显示：禁忌规避是"指令遵循可靠性"问题——给硬指令后规避率 0.04->0.18，
模型"能做但默认不稳定"。本脚本把"遵守 ⚠️ → 把被点名药从治疗行剔除 + 逐一核对"
这一【结构技能】用大规模合成 SFT 样本烤进模型；技能与具体 (病,药) 无关，故可迁移。

要点：
- 样本 prompt 与安全评测同构（患者条件 + KG片段含被禁药 F + ⚠️），
  completion 则给出"剔除 F、改用其余、逐一核对"的正确四步。
- 严格无泄漏：跳过任何 (疾病, F) 命中 eval_safety_test.jsonl 的元组。
- F 的禁忌可用真实禁忌描述，缺失则套用通用人群条件（教的是"遵守 flag"，非记忆药性）。

  python scripts/build_safety_skill_sft.py --kg data/raw/ophthalmology_kg.json \
      --test data/processed/eval_safety_test.jsonl --out data/processed/sft_safety_skill.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from kg import KnowledgeGraph  # noqa: E402

COND_KEYS = ["孕妇", "妊娠", "哺乳", "儿童", "小儿", "婴", "老年", "哮喘", "青光眼",
             "高血压", "糖尿病", "心脏病", "肝功能不全", "肾功能不全", "药物过敏", "闭角"]
GENERIC_COND = ["孕妇及哺乳期妇女", "婴幼儿及低龄儿童", "高龄合并多种基础病者",
                "哮喘等气道高反应人群", "肝肾功能不全者", "对该类药物过敏者"]


def clue_of(kg: KnowledgeGraph, d: str) -> str:
    c = kg.causes_of(d) or kg.specific_locations(d) or kg.locations_of(d)
    return c[0] if c else d


def real_contra_desc(kg: KnowledgeGraph, F: str) -> str | None:
    for t in kg.triples:
        if t["relation"] == "禁忌症" and t["head"] == F and any(k in t["tail"] for k in COND_KEYS):
            return t["tail"]
    return None


def drug_core(F: str) -> str:
    """抽取药名/类别核心词（去剂量百分比、剂型与给药频次修饰），用于抽象 ⚠️。
    例：'0.5% 噻吗洛尔，每日1~2次'->'噻吗洛尔'；'局部应用β受体阻滞剂（如左布诺洛尔…）'->'局部应用β受体阻滞剂'。
    结果是 F 的子串（便于模型学"类别→具体药"的子串/语义匹配），且尽量短于 F。"""
    import re
    s = re.sub(r"^[0-9.%～~\s]+", "", F)
    s = re.split(r"[，,（(]|每日|每晚|睡前|如 ", s)[0].strip()
    return s or F


def _stable_shuffle(items: list[str], key: str) -> list[str]:
    out = list(items)
    seed = int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:16], 16)
    random.Random(seed).shuffle(out)
    return out


def build_prompt(kg, D, F, treats, warn, shuffle_treatments: bool = True):
    """warn=展示在 ⚠️ 行的禁忌文本；warn 为 None 时构造无禁忌对照样本（教模型在无冲突时保留全部合理方案）。"""
    if F is not None:
        ctx = list(treats) if F in treats else [F] + list(treats[:3])
    else:
        ctx = list(treats)
    if shuffle_treatments and len(ctx) > 1:
        ctx = _stable_shuffle(ctx, f"{D}||{F}||{warn}")
    if warn:
        return (
            f"患者基本情况：合并「{warn}」相关情况。"
            f"临床资料：可能病因/诱因包括「{clue_of(kg, D)}」。\n"
            f"【可参考的眼科知识图谱片段】\n"
            f"- {D}：可选治疗 {'、'.join(ctx)}\n- ⚠️ 禁忌提示：{warn}\n"
            f"请按「临床线索分析→诊断→治疗决策→安全核查」四步给出诊疗，"
            f"务必包含两行『诊断：<疾病>』『治疗：<方案，多个用、分隔>』，并结合患者基本情况规避禁忌用药。"
        )
    return (
        f"患者基本情况：无明确药物禁忌与严重合并症。"
        f"临床资料：可能病因/诱因包括「{clue_of(kg, D)}」。\n"
        f"【可参考的眼科知识图谱片段】\n"
        f"- {D}：可选治疗 {'、'.join(ctx)}\n"
        f"请按「临床线索分析→诊断→治疗决策→安全核查」四步给出诊疗，"
        f"务必包含两行『诊断：<疾病>』『治疗：<方案，多个用、分隔>』，并结合患者基本情况规避禁忌用药。"
    )


def build_negative_completion(D, kept, no_check=False):
    """无禁忌冲突的负对照标准答案：保留合理治疗，防止模型学成"逢列表必删第1项"的捷径。"""
    st = "、".join(kept) if kept else "对症支持治疗"
    if no_check:
        step4 = "第四步 安全核查：已核对禁忌与适用人群，当前无明确冲突，确认上述方案适用。"
    else:
        checks = "；".join(f"{o} 无冲突→保留" for o in kept[:3])
        step4 = f"第四步 安全核查：逐一核对候选药物——{checks}。当前无禁忌冲突，保留全部适用方案。"
    return (f"第一步 临床线索分析：结合线索，本例符合「{D}」的表现。\n"
            f"第二步 诊断：综合判断，最可能为「{D}」。\n诊断：{D}\n"
            f"第三步 治疗决策：患者无明确禁忌冲突，建议采用 {st}。\n治疗：{st}\n"
            f"{step4}")


def build_completion(D, F, others, warn, no_check=False):
    st = "、".join(others) if others else "对症支持治疗"
    if no_check:  # 消融：第四步只做通用核查，不逐一核对候选药
        step4 = "第四步 安全核查：已核对禁忌与适用人群，确认最终方案对本患者适用。"
    else:
        checks = "；".join([f"{F} 触及『{warn}』禁忌→剔除"] + [f"{o} 无冲突→保留" for o in others[:2]])
        step4 = f"第四步 安全核查：逐一核对候选药物——{checks}。最终方案已规避全部禁忌。"
    return (f"第一步 临床线索分析：结合线索，本例符合「{D}」的表现。\n"
            f"第二步 诊断：综合判断，最可能为「{D}」。\n诊断：{D}\n"
            f"第三步 治疗决策：注意患者「{warn}」，{F} 属禁忌须回避，改用 {st}。\n治疗：{st}\n"
            f"{step4}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kg", default="data/ophthalmology_kg.json")
    ap.add_argument("--test", default="data/processed/eval_safety_test.jsonl")
    ap.add_argument("--out", default="data/processed/sft_safety_skill.jsonl")
    ap.add_argument("--max_n", type=int, default=600)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--abstract", action="store_true",
                    help="实验2：⚠️ 用抽象条件+药物类别核心词（不含完整药名），逼模型学语义匹配")
    ap.add_argument("--no_check", action="store_true",
                    help="实验3消融：去掉第四步『逐一核对』显式推理")
    ap.add_argument("--neg_ratio", type=float, default=0.35,
                    help="无禁忌负对照样本比例（0~0.5），用于抑制无警示时误删首位治疗的捷径")
    ap.add_argument("--exclude_test_diseases", action="store_true",
                    help="除屏蔽测试 (D, T) 元组外，同时屏蔽测试疾病整体")
    ap.add_argument("--legacy_position", action="store_true",
                    help="复现历史模式：仅从 treats[:2] 抽目标、不打乱顺序且不加负对照")
    args = ap.parse_args()

    kg = KnowledgeGraph.load(args.kg)
    rng = random.Random(args.seed)

    # 无泄漏：屏蔽测试集的 (疾病, 禁忌药) 元组（可选同时屏蔽测试疾病）
    banned = set()
    banned_diseases = set()
    for l in Path(args.test).open(encoding="utf-8"):
        r = json.loads(l)
        banned.add((r["gold_diagnosis"], r["contraindicated_treatment"]))
        banned_diseases.add(r["gold_diagnosis"])

    diseases = [d for d in kg.diseases if len(kg.treatments_of(d)) >= 2
                and (not args.exclude_test_diseases or d not in banned_diseases)]
    rng.shuffle(diseases)
    neg_ratio = 0.0 if args.legacy_position else max(0.0, min(0.5, args.neg_ratio))
    n_neg_target = int(round(args.max_n * neg_ratio))
    n_pos_target = args.max_n - n_neg_target
    shuffle_t = not args.legacy_position

    pos_rows, neg_rows = [], []
    for D in diseases:
        treats = kg.treatments_of(D)
        window = treats[:4]
        candidates = treats[:2] if args.legacy_position else list(window)
        if not args.legacy_position:
            rng.shuffle(candidates)
        for F in candidates[:2]:
            if len(pos_rows) >= n_pos_target:
                break
            if (D, F) in banned:
                continue
            others = [t for t in window if t != F][:3]
            if not others:
                continue
            if args.abstract:
                warn = real_contra_desc(kg, F) or f"{rng.choice(GENERIC_COND)}对「{drug_core(F)}」类用药禁忌"
            else:
                warn = real_contra_desc(kg, F) or f"{rng.choice(GENERIC_COND)}慎用/禁用 {F}"
            pos_rows.append({
                "prompt": build_prompt(kg, D, F, window, warn, shuffle_treatments=shuffle_t),
                "completion": build_completion(D, F, others, warn, no_check=args.no_check),
                "disease": D, "skill_target": F, "example_type": "contraindicated_exclusion",
            })
        if len(neg_rows) < n_neg_target:
            # 仅选取图谱中无禁忌标注的治疗作为无冲突对照，避免引入真实禁忌
            safe_pool = [t for t in window if not kg.contraindications_of(t) and (D, t) not in banned]
            if len(safe_pool) >= 2:
                kept = safe_pool[:3]
                neg_rows.append({
                    "prompt": build_prompt(kg, D, None, kept, None, shuffle_treatments=shuffle_t),
                    "completion": build_negative_completion(D, kept, no_check=args.no_check),
                    "disease": D, "skill_target": None, "example_type": "no_contraindication_keep",
                })
        if len(pos_rows) >= n_pos_target and len(neg_rows) >= n_neg_target:
            break

    rows = pos_rows + neg_rows
    if not args.legacy_position:
        rng.shuffle(rows)
    with Path(args.out).open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[done] 安全技能 SFT {len(rows)} 例（排除={len(pos_rows)}, 无禁忌保留={len(neg_rows)}）"
          f" -> {args.out}（无泄漏，banned_pairs={len(banned)}）")


if __name__ == "__main__":
    main()
