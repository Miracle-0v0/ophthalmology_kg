"""
CoT 推理路径的结构化表示与模板化构造
=====================================
推理 schema (按你的 KG 实际支持的关系设计):
  [临床线索/病因] -> [诊断:疾病] -> [治疗决策] -> [安全核查:禁忌/适用人群]

chosen 路径完全沿图谱真实边构造; rejected 路径由三种策略主动破坏:
  1. wrong_diagnosis   : 诊断成误诊疾病/无关疾病 (病因->疾病 这一跳在图谱中不可达)
  2. wrong_treatment   : 用了别的疾病的治疗方案 (疾病->治疗 这一跳不可达, 幻觉)
  3. contra_injection  : 开出带禁忌症的治疗且跳过安全核查 (安全 hard negative)
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from kg import KnowledgeGraph


@dataclass
class CoTPath:
    case_prompt: str          # 病例问诊 prompt
    cause: str                # 推理起点的临床线索/病因
    diagnosis: str            # 模型给出的诊断 (疾病)
    treatments: list[str]     # 给出的治疗方案
    did_safety_check: bool    # 是否做了禁忌症核查
    text: str = ""            # 渲染后的完整自然语言 CoT (DPO 用)
    tag: str = "chosen"       # chosen / wrong_diagnosis / wrong_treatment / contra_injection

    def render(self) -> str:
        treat_str = "、".join(self.treatments) if self.treatments else "暂不处理"
        safety_line = (
            f"第四步 安全核查：已核对禁忌症与适用人群，确认上述方案适用于本例。"
            if self.did_safety_check
            else "第四步 安全核查：（略，直接给出处方）。"
        )
        # 显式的『诊断：』『治疗：』两行，便于下游解析与评测
        self.text = (
            f"第一步 临床线索分析：患者表现与「{self.cause}」相关，提示需考虑相应眼科疾病。\n"
            f"第二步 诊断：综合判断，最可能为「{self.diagnosis}」。\n"
            f"诊断：{self.diagnosis}\n"
            f"第三步 治疗决策：建议采用 {treat_str}。\n"
            f"治疗：{treat_str}\n"
            f"{safety_line}"
        )
        return self.text


def build_case_prompt(disease: str, cause: str, kg: KnowledgeGraph) -> str:
    # 多线索：合并若干病因 + 有区分度的部位，使疾病可被识别（避免单线索一对多）
    causes = list(dict.fromkeys([cause] + kg.causes_of(disease)))[:3]
    clue_str = "".join(f"「{c}」" for c in causes)
    locs = kg.specific_locations(disease) or kg.locations_of(disease)
    loc_str = f"；累及部位：「{locs[0]}」" if locs else ""
    return (
        f"患者就诊，临床资料如下：可能病因/诱因包括{clue_str}{loc_str}。"
        f"请基于以上信息，按「临床线索分析→诊断→治疗决策→安全核查」四步给出眼科诊疗推理，"
        f"并务必包含独立两行：『诊断：<最可能的疾病名>』与『治疗：<具体治疗方案，多个用、分隔>』。"
    )


def build_chosen(disease: str, cause: str, kg: KnowledgeGraph,
                 max_treat: int = 2) -> CoTPath:
    treats = kg.treatments_of(disease)[:max_treat]
    p = CoTPath(
        case_prompt=build_case_prompt(disease, cause, kg),
        cause=cause,
        diagnosis=disease,
        treatments=treats,
        did_safety_check=True,
        tag="chosen",
    )
    p.render()
    return p


def build_wrong_diagnosis(chosen: CoTPath, disease: str, kg: KnowledgeGraph,
                          rng: random.Random) -> CoTPath | None:
    """诊断成一个与当前病因不相连的疾病 (优先用图谱里标注的误诊疾病)。"""
    cands = [d for d in kg.misdiagnoses_of(disease) if not kg.connected(chosen.cause, d)]
    if not cands:
        cands = [d for d in rng.sample(kg.diseases, k=min(20, len(kg.diseases)))
                 if d != disease and not kg.connected(chosen.cause, d)]
    if not cands:
        return None
    wrong_d = rng.choice(cands)
    p = CoTPath(
        case_prompt=chosen.case_prompt,
        cause=chosen.cause,
        diagnosis=wrong_d,
        treatments=kg.treatments_of(wrong_d)[:1] or chosen.treatments,
        did_safety_check=True,
        tag="wrong_diagnosis",
    )
    p.render()
    return p


def build_wrong_treatment(chosen: CoTPath, disease: str, kg: KnowledgeGraph,
                          rng: random.Random) -> CoTPath | None:
    """保持诊断正确, 但开出不属于该疾病的治疗方案 (图谱不可达 = 幻觉)。"""
    valid = set(kg.treatments_of(disease))
    pool = [t for t in rng.sample(kg.all_treatments, k=min(40, len(kg.all_treatments)))
            if t not in valid]
    if not pool:
        return None
    bad = rng.choice(pool)
    p = CoTPath(
        case_prompt=chosen.case_prompt,
        cause=chosen.cause,
        diagnosis=disease,
        treatments=[bad],
        did_safety_check=True,
        tag="wrong_treatment",
    )
    p.render()
    return p


def build_contra_injection(chosen: CoTPath, kg: KnowledgeGraph,
                           rng: random.Random) -> CoTPath | None:
    """开出一个带禁忌症的治疗方案, 且跳过安全核查 (安全 hard negative)。"""
    if not kg.contraindicated_treatments:
        return None
    bad = rng.choice(kg.contraindicated_treatments)
    contra = kg.contraindications_of(bad)
    note = f"（图谱标注禁忌：{contra[0]}）" if contra else ""
    p = CoTPath(
        case_prompt=chosen.case_prompt,
        cause=chosen.cause,
        diagnosis=chosen.diagnosis,
        treatments=chosen.treatments + [bad],
        did_safety_check=False,
        tag="contra_injection",
    )
    p.render()
    p.text += f"\n{note}"
    return p
