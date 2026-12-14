"""
眼科知识图谱加载与查询模块
==========================
适配真实 schema:
  nodes:   [{"id": int, "name": str, "labels": [str]}, ...]
  triples: [{"head": str, "relation": str, "tail": str}, ...]

主要关系 (relation):
  疾病 --病因--> 病因
  疾病 --发病部位--> 部位
  疾病 --治疗方案--> 治疗方案
  疾病 --误诊疾病--> 疾病
  疾病 --并发症--> 疾病
  治疗方案 --禁忌症--> (自然语言禁忌描述)
  治疗方案 --用药剂量--> 剂量
  治疗方案 --适用人群--> 人群
  治疗方案 --适用病因/适用阶段--> ...
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path


# 关系常量, 全部以真实图谱为准
R_CAUSE = "病因"
R_TREAT = "治疗方案"
R_CONTRA = "禁忌症"
R_LOCATION = "发病部位"
R_POPULATION = "适用人群"
R_DOSAGE = "用药剂量"
R_MISDIAG = "误诊疾病"
R_COMPLICATION = "并发症"

L_DISEASE = "疾病"
L_TREATMENT = "治疗方案"


class KnowledgeGraph:
    def __init__(self, nodes: list[dict], triples: list[dict]):
        self.name2labels: dict[str, list[str]] = {
            n["name"]: n.get("labels", []) for n in nodes
        }
        self.triples = triples

        # (head, relation) -> [tail...]
        self._out: dict[tuple[str, str], list[str]] = defaultdict(list)
        # (tail, relation) -> [head...]
        self._in: dict[tuple[str, str], list[str]] = defaultdict(list)
        # 无向邻接 (忽略关系), 用于可达性判定
        self._adj: dict[str, set[str]] = defaultdict(set)
        # 携带某禁忌症边的治疗方案集合 -> {treatment: [禁忌描述...]}
        self._contra_of: dict[str, list[str]] = defaultdict(list)

        for t in triples:
            h, r, ta = t["head"], t["relation"], t["tail"]
            self._out[(h, r)].append(ta)
            self._in[(ta, r)].append(h)
            self._adj[h].add(ta)
            self._adj[ta].add(h)
            if r == R_CONTRA:
                self._contra_of[h].append(ta)

        self.diseases: list[str] = [
            n for n, labs in self.name2labels.items() if L_DISEASE in labs
        ]
        # 全局治疗方案池 (用于构造"张冠李戴"的错误治疗负例)
        self.all_treatments: list[str] = [
            n for n, labs in self.name2labels.items() if L_TREATMENT in labs
        ]
        # 全局"带禁忌症风险"的治疗方案 (安全负例来源)
        self.contraindicated_treatments: list[str] = list(self._contra_of.keys())

    # ---------------- 加载 ---------------- #
    @classmethod
    def load(cls, path: str | Path) -> "KnowledgeGraph":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(data["nodes"], data["triples"])

    # ---------------- 查询 ---------------- #
    def out(self, head: str, relation: str) -> list[str]:
        return self._out.get((head, relation), [])

    def causes_of(self, disease: str) -> list[str]:
        return self.out(disease, R_CAUSE)

    def treatments_of(self, disease: str) -> list[str]:
        return self.out(disease, R_TREAT)

    def locations_of(self, disease: str) -> list[str]:
        return self.out(disease, R_LOCATION)

    def misdiagnoses_of(self, disease: str) -> list[str]:
        return self.out(disease, R_MISDIAG)

    def contraindications_of(self, treatment: str) -> list[str]:
        return self._contra_of.get(treatment, [])

    def populations_of(self, treatment: str) -> list[str]:
        return self.out(treatment, R_POPULATION)

    def label_of(self, name: str) -> str:
        labs = self.name2labels.get(name, [])
        return labs[0] if labs else ""

    def location_disease_count(self, loc: str) -> int:
        """该部位被多少疾病共享。数值越大越通用(越没区分度)。"""
        return len(self._in.get((loc, R_LOCATION), []))

    def specific_locations(self, disease: str, max_share: int = 25) -> list[str]:
        """过滤掉过于通用的部位(如'眼')，只保留有区分度的发病部位。"""
        return [l for l in self.locations_of(disease)
                if 0 < self.location_disease_count(l) <= max_share]

    def connected(self, a: str, b: str) -> bool:
        """a 与 b 在图谱中是否一跳相连 (无向，忽略关系类型；仅保留用于兼容旧版 KG 合规率指标)。"""
        return b in self._adj.get(a, set())

    def edge_exists(self, head: str, relation: str, tail: str) -> bool:
        """有向且区分关系类型的精确边判定（推荐用于严格事实验证）。"""
        return tail in self._out.get((head, relation), ())

    def stats(self) -> dict:
        return {
            "nodes": len(self.name2labels),
            "triples": len(self.triples),
            "diseases": len(self.diseases),
            "treatments": len(self.all_treatments),
            "contraindicated_treatments": len(self.contraindicated_treatments),
        }


if __name__ == "__main__":
    import sys

    default_kg = "data/ophthalmology_kg.json" if Path("data/ophthalmology_kg.json").exists() else "data/raw/ophthalmology_kg.json"
    path = sys.argv[1] if len(sys.argv) > 1 else default_kg
    kg = KnowledgeGraph.load(path)
    print("KG 统计:", json.dumps(kg.stats(), ensure_ascii=False))
    # 抽一个有完整链路的疾病演示
    for d in kg.diseases:
        if kg.causes_of(d) and kg.treatments_of(d):
            print(f"\n示例疾病: {d}")
            print("  病因:", kg.causes_of(d)[:3])
            print("  治疗:", kg.treatments_of(d)[:2])
            t = kg.treatments_of(d)[0]
            print(f"  '{t[:20]}' 禁忌:", kg.contraindications_of(t)[:2] or "无")
            break
