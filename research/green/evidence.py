"""GREEN evidence. Keep binary cases separate from utilities and partial credit."""
from collections import Counter
from audit import report as magneto
from pathlib import Path
import json
from anra_v5.palantiri import GauntletBridge as Bridge


def save(p,x):
    p.write_text(json.dumps(x,allow_nan=False,sort_keys=True),encoding='utf8')


def read(p):
    return json.loads(p.read_bytes())


def attach(root,out,smoke,identity):
    path=out/'GREEN_REFERENCES.json'
    data=read(path)
    if data['source']!=identity['source'] or data['pins']!=identity['revisions']:
        raise ValueError('stale preflight evidence')
    save(root/path.name,data)
    for name in ('GREEN_LAUNCH.json','GREEN_ADMISSION.json'):
        if (out/name).exists():
            save(root/name,read(out/name))


def score(root,rows,plan,reports):
    byid={r['model_id']:r for r in reports}
    stage0=[]
    for r,obs in rows.values():
        j=r['job']
        name=j['job_id']
        if name not in byid:
            continue
        stage0.append(read(root/name/'stage0.json'))
        item=byid[name]
        # Never compare generic numeric transport outcomes as domain competence.
        item['case_outcomes']={}
        # E02 optimizes two finite table groups. E04 uses 16 plus three after switch 1.
        batch={'E02':2,'E04':18.25}.get(j['block_id'],16)
        item['training_metadata']=dict(attempted_updates=r['optimizer_updates'],
                successful_updates=r['optimizer_updates'],effective_batch_size=batch)
        if j['block_id'].startswith('M') or j['block_id'] in ('G7','acquire','X6','E01','E02','E04','E05'):
            item['case_outcomes']={k:bool(v) for k,v in obs.items()}
    pairs=[]
    integrated=[]
    for spec in plan['spec']['contrasts']:
        for seed in (7,19,41):
            keys=[(spec[a+'_arm'],seed) for a in ('control','treatment')]
            if not all(k in rows for k in keys):
                continue
            ids=[rows[k][0]['job']['job_id'] for k in keys]
            if all(i in byid for i in ids):
                pair=Bridge.run_v4_stage2_campaign([byid[i] for i in ids])
                if pair['has_adapter_error']:
                    save(root/'STAGE2_ERROR.json',dict(jobs=ids,errors=pair['adapter_errors']))
                    raise RuntimeError(str((ids,pair['adapter_errors'])))
                pair['jobs']=ids
                integrated.append(pair)
                pairs.append(dict(jobs=ids,verdicts=pair['verdicts']))
    save(root/'paired_stage2.json',pairs)
    # GAUNTLET compares the first two reports. Run each registered pair separately.
    from gauntlet.v4.scorecard import write_gpu_scorecard
    board=root/'GAUNTLET_LEADERBOARD.jsonl'
    board.write_text('')
    if not integrated:
        integrated.append(Bridge.run_v4_stage2_campaign([]))
    write_gpu_scorecard([*stage0,*reports,*integrated],root,leaderboard_path=board)
    save(root/'stage2.json',dict(schema='green-paired-v1',reports=integrated))
    counts={}
    for key,group in [('stage0',stage0),('stage1',reports),('stage2',integrated)]:
        c=Counter(v['status'] for r in group for v in r['verdicts'])
        counts[key]={k:c[k] for k in ['PASS','FAIL','NOT_APPLICABLE','ADAPTER_ERROR']}
    warning='GAUNTLET_NO_COGNITIVE_BENCHMARKS_MEASURED'
    native={r['job']['job_id']:r['metrics']['primary'] for r,_ in rows.values()}
    coverage=dict(counts=counts,warnings=[warning],coverage_summary=dict(
        generic_cognitive_panels=0,live_models=len(reports),matched_live_pairs=len(pairs)),
        numeric_overrides='I02/I03/E02 except X6. C01-C07 unavailable for all specialist readouts.',
        native=native)
    save(root/'coverage.json',coverage)
    print(warning,counts,coverage['coverage_summary'],flush=True)
    lines=['# GREEN development report','',warning,
        'C01–C07 are unavailable on specialist numeric readouts. No sealed confirmation.',
        coverage['numeric_overrides'],'',str(counts),'',str(coverage['coverage_summary']),'',
        'Each Stage 2 report covers one matched live pair. See paired_stage2.json for all comparisons.',
        'Utility and fractional-credit endpoints use contrasts.json. E02 counts two finite groups. E04 averages 18.25 examples per step.',
        '', '| Job | Native primary |','|---|---:|']
    lines.extend(f'| {k} | {v:.6f} |' for k,v in native.items())
    lines+=['',(root/'MAGNETO.md').read_text(encoding='utf8'),'','## Stock Gauntlet scorecard','',(root/'GAUNTLET_GPU_SCORECARD.md').read_text(encoding='utf8')]
    (root/'REPORT.md').write_text('\n'.join(lines),encoding='utf8')


def finish(root,status,smoke):
    status.update(reference_suites=['HX01-HX19','V10','Neon','Magneto'],
                  generic_cognition_measured=False,release='GREEN',sealed=False)
    controls=read(root/'GREEN_REFERENCES.json')
    if not controls['scorer_controls']==[1,0]:
        raise ValueError('broken scorer controls')
    if not smoke:
        pairs=read(root/'contrasts.json')
        decisions=[]
        for item in pairs:
            effects=[v['difference'] for v in item['pairs']]
            decisions.append(dict(block=item['block_id'],candidate=item['treatment_arm'],
                control=item['control_arm'],effects=effects,
                exploratory_signal=all(d>=.02 for d in effects),
                leave_one_out=[(sum(effects)-d)/2 for d in effects]))
        save(root/'signals.json',decisions)
