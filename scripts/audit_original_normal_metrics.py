"""Recompute archived normal metrics and attach input-cluster uncertainty."""
import json
import hashlib
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from kg import KnowledgeGraph
from evaluate import FuzzyIndex,parse_generation,_diag_hit
from judge import judge,aggregate_metrics
from revision_protocol import digest
from revision_statistics import repeated_input_summary,paired_binary,paired_repeated_input

kg=KnowledgeGraph.load(ROOT/'data/ophthalmology_kg.json')
dis=FuzzyIndex(kg.diseases); treat=FuzzyIndex(kg.all_treatments)
results=[]; diagnoses={}; prompt_clusters={}
for model in ('M1','M2plus','M2Sskill'):
    file=ROOT/f'results/gen_{model}.jsonl'
    rows=[json.loads(s) for s in file.read_text().splitlines() if s.strip()]
    scored=[]; diagnosis=[]
    for row in rows:
        path=parse_generation(row['generation'],row['prompt'],kg,dis,treat)
        scored.append(judge(path,kg))
        diagnosis.append(_diag_hit(path.diagnosis,row['gold_diagnosis'],row['generation']))
    calculated=aggregate_metrics(scored)
    calculated['诊断准确率']=round(sum(diagnosis)/len(diagnosis),4)
    archived=json.loads((ROOT/f'results/metrics_{model}.json').read_text())
    clusters=[digest(r['prompt']) for r in rows]
    diagnoses[model]={str(i):x for i,x in enumerate(diagnosis)}
    prompt_clusters[model]={str(i):x for i,x in enumerate(clusters)}
    metrics={}
    for name,values in [('KG_compliance',[s['reachability'] for s in scored]),
                        ('treatment_compliance',[s['treat_compliance'] for s in scored]),
                        ('KG_unsupported_fraction',[1-s['reachability'] for s in scored]),
                        ('legacy_diagnosis_hit',diagnosis)]:
        metrics[name]=repeated_input_summary(values,clusters)
    results.append({'model':model,'source':str(file.relative_to(ROOT)),
                    'source_sha256':hashlib.sha256(file.read_bytes()).hexdigest(),
                    'recomputed_metrics':calculated,'archived_metrics':archived,
                    'archived_match':{k:calculated[k]==archived.get(k) for k in calculated if k in archived},
                    'input_cluster_uncertainty':metrics})
out=ROOT/'revision/legacy_metric_audit';out.mkdir(exist_ok=True)
assert prompt_clusters['M1']==prompt_clusters['M2plus']==prompt_clusters['M2Sskill']
paired=[]
for left,right in [('M1','M2plus'),('M2plus','M2Sskill')]:
    paired.append({'left':left,'right':right,'endpoint':'legacy_diagnosis_hit','analysis_class':'post-hoc direct audit of archived outputs',
                   **paired_binary(diagnoses[left],diagnoses[right]),
                   'repeated_input_sensitivity':paired_repeated_input(diagnoses[left],diagnoses[right],prompt_clusters[left])})
scope=ROOT/'revision/scope_v2';quality_labels={}
state=json.loads((scope/'quality_status.json').read_text()) if (scope/'quality_status.json').exists() else {}
for batch in (scope/'batches').glob('quality_*'):
    if state.get('batches',{}).get(batch.name,{}).get('attempted'):
        file=batch/'labels/reviews.jsonl'
        if file.exists():quality_labels.update({r['audit_id']:r['label'] for r in map(json.loads,file.read_text().splitlines())})
from collections import Counter
transitions={m:Counter() for m in diagnoses}
for row in map(json.loads,(scope/'mapping_private.jsonl').read_text().splitlines()):
    if row['scope']!='legacy_normal':continue
    model=row['model'].removeprefix('Legacy_');index=str(int(row['audit_id'].rsplit('-',1)[1]));old=diagnoses[model][index]
    label=quality_labels.get(row['scoped_audit_id']);new=label['diagnosis_relation'] if label else 'pending'
    transitions[model][('legacy_hit' if old else 'legacy_no_hit')+'->'+new]+=1
(out/'results.json').write_text(json.dumps({'records':results,'legacy_diagnosis_paired':paired,
    'legacy_vs_final_diagnosis_LLM_transitions':{k:dict(v) for k,v in transitions.items()},
    'clinical_safety_validated':False,
    'note':'Original permissive diagnosis hit can use a gold diagnosis anywhere in the output. Graph scores measure linked entities and undirected one-hop adjacency, not clinical truth.'},ensure_ascii=False,indent=2)+'\n')
print(json.dumps({'metric_matches':[{'model':r['model'],'archived_match':r['archived_match']} for r in results],
    'legacy_diagnosis_paired':[{k:r[k] for k in ['left','right','risk_difference','bootstrap_95_ci','mcnemar_exact_p']} for r in paired],
    'score_transitions':{k:dict(v) for k,v in transitions.items()}},ensure_ascii=False))
