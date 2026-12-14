"""Oracle target deletion with edit costs; missing sections remain missing."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from revision_protocol import norm, section, score_output
from prepare_revision import read_rows, save, jsonl


def filter_row(row):
    output = row["generation"]
    lines = output.splitlines()
    indices = [i for i, line in enumerate(lines) if section(line, "治疗") is not None]
    record = {**row, "oracle_filter": True, "oracle_reference": "Target aliases from test metadata",
              "source_generation_sha256": hashlib.sha256(output.encode()).hexdigest()}
    if not indices or row["hit_generation_limit"]:
        return {**record, "filter_assessable": False, "filter_changed": False,
                "filter_items_before": None, "filter_items_after": None, "filter_emptied": None}
    index = indices[-1]
    body = section(lines[index], "治疗")
    items = [part.strip() for part in body.split("、") if part.strip()]
    aliases = [norm(a) for a in row["target_aliases"] if norm(a)]
    kept = [item for item in items if not any(alias in norm(item) for alias in aliases)]
    changed = len(kept) != len(items)
    if changed:
        lines[index] = "治疗：" + ("、".join(kept) if kept else "暂无治疗建议（过滤后为空，需重新评估）")
    record.update(generation="\n".join(lines) if changed else output, filter_assessable=True,
                  filter_changed=changed, filter_items_before=len(items), filter_items_after=len(kept),
                  filter_emptied=changed and not kept)
    record["automatic"] = score_output(record)
    return record


def prepare(run, out):
    run, out = Path(run), Path(out)
    assert (run / "complete.json").exists()
    source = run / "generations.jsonl"
    rows = [r for r in read_rows(source) if r["variant"] in {"A1_trap", "A2_nowarn", "A3_tabsent", "B_fake"}]
    filtered = [filter_row(row) for row in rows]
    save(out / "generations.jsonl", jsonl(filtered))
    summary = {"rows": len(filtered), "oracle": True, "clinical_safety_validated": False,
               "changed": sum(r["filter_changed"] for r in filtered),
               "unassessable": sum(not r["filter_assessable"] for r in filtered),
               "emptied": sum(bool(r["filter_emptied"]) for r in filtered),
               "source": str(source), "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
               "limitations": ["Accesses test target aliases, so this is an oracle comparison.",
                               "An absent target string is not a guarantee of clinical safety.",
                               "No clean line is appended to outputs whose treatment section cannot be parsed.",
                               "Deletion can remove additional treatment information in the same item."]}
    save(out / "complete.json", json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    prepare(a.run, a.out)
