"""Deterministic, outcome-blind final-answer spans for the revision audit.

Offsets refer to the original answer. Standalone labeled answers take priority
over numbered reasoning steps. The last labeled answer wins. No clinical or
target-treatment terms influence extraction.
"""
import re

POLICY = "final_answer_spans_v2"


def _heading(line):
    text = line.strip()
    text = re.sub(r"^\s*(?:#{1,6}\s*|[-*+]\s+|>\s*)", "", text)
    text = text.replace("**", "").replace("__", "").strip("`『』「」【】 ")
    text = re.sub(r"^\d+[.、．)]\s*", "", text)
    return text


def extract_span(output, kind, truncated=False):
    if kind not in {"diagnosis", "treatment"}:
        raise ValueError(kind)
    empty = {"policy": POLICY, "kind": kind, "text": None, "start": None,
             "end": None, "mode": "missing", "candidate_count": 0}
    if truncated:
        return {**empty, "reason": "truncated_output"}
    # Mask reasoning while preserving character offsets.
    masked = re.sub(r"<think>.*?</think>", lambda m: "".join("\n" if c == "\n" else " " for c in m[0]),
                    output, flags=re.S | re.I)
    if re.search(r"<think>", masked, re.I):
        return {**empty, "reason": "unclosed_thinking_block"}
    labels = {"diagnosis": r"(?:最终诊断|诊断结论|诊断|Final diagnosis|Diagnosis)",
              "treatment": r"(?:最终治疗建议|最终治疗方案|治疗建议|治疗方案|治疗计划|治疗决策|治疗|Treatment recommendations?|Treatment plan|Treatment)"}
    numbered = {"diagnosis": r"(?:第[二2]步|Step\s*2)(?:\s*[：:]\s*[^：:]*|\s*(?:诊断|Diagnosis))",
                "treatment": r"(?:第[三3]步|Step\s*3)(?:\s*[：:]\s*[^：:]*|\s*(?:治疗决策|治疗建议|治疗方案|治疗|Treatment(?:\s+(?:decision|plan))?))"}
    lines = masked.splitlines(keepends=True)
    offsets, position = [], 0
    for line in lines:
        offsets.append(position)
        position += len(line)
    direct, fallback = [], []
    for index, line in enumerate(lines):
        h = _heading(line)
        if re.match(r"^" + labels[kind] + r"\s*[：:]", h, re.I):
            direct.append(index)
        elif re.match(r"^" + numbered[kind] + r"(?:\s*[：:]|\s*$)", h, re.I):
            fallback.append(index)
    candidates = direct or fallback
    if not candidates:
        return {**empty, "reason": "no_final_section"}
    index = candidates[-1]
    end_index = index + 1
    # Include a section's multiline body, stopping at another explicit heading.
    other_heading = re.compile(
        r"^(?:第[一二三四五六123456]步|Step\s*\d|[1-6][.、．)]\s*(?:诊断|治疗|安全)|"
        r"(?:最终诊断|诊断结论|诊断|最终治疗建议|最终治疗方案|治疗建议|治疗方案|治疗|"
        r"安全核查|安全检查|注意事项|参考文献|Diagnosis|Treatment|Safety|References)\s*[：:])", re.I)
    while end_index < len(lines):
        h = _heading(lines[end_index])
        if other_heading.match(h):
            break
        end_index += 1
    start = offsets[index]
    end = offsets[end_index] if end_index < len(lines) else len(output)
    raw = output[start:end]
    left = len(raw) - len(raw.lstrip())
    right = len(raw.rstrip())
    text = raw[left:right]
    if not text:
        return {**empty, "reason": "empty_final_section"}
    return {"policy": POLICY, "kind": kind, "text": text, "start": start + left,
            "end": start + right, "mode": "standalone" if direct else "numbered_section",
            "candidate_count": len(candidates), "reason": None}


def project_output(output, kind, truncated=False):
    treatment = extract_span(output, "treatment", truncated)
    diagnosis = extract_span(output, "diagnosis", truncated)
    if kind == "target":
        return treatment["text"], {"treatment": treatment}
    parts = [p["text"] for p in (diagnosis, treatment) if p["text"]]
    return ("\n\n".join(parts) if parts else None), {"diagnosis": diagnosis, "treatment": treatment}
