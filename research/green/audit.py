"""Separate neural evidence, mechanistic analogues and reference-only limits."""
import json
import hashlib
from pathlib import Path
from collections import defaultdict

# Each block lists an operational question. No finite score proves the theorem.
MAP=[
 ('E03 E03-reverse Mgrow','Does prior learning shorten the target learning curve after charging prior work?'),
 ('Mlift E02','Can coprime products identify held-out operators under shear?'),
 ('Mcore Mlift','Compare reversible and collapsing compositions, lengths and snapping.'),
 ('E01 G7','Separate prefix, terminal, shuffled, collision and trace supervision.'),
 ('Mcore Mscale Mwide','Can a single learner bind, execute, price a query and adapt?'),
 ('E04 Mcore','Measure projected optimizer leakage and conflicting objectives.'),
 ('Mgrow E04 Malloc','Check activation drift and subsequent learnability.'),
 ('E03 E03-reverse Mgrow','Separate positive from negative transfer in both directions.'),
 ('Malloc Mgrow','Track occupied rank and acquisition versus retention.'),
 ('Mtransfer Mlift','Can active anchors split a spectrally ambiguous family?'),
 ('Mtransfer','Independent development gate versus ungated transfer. No sealed promotion.'),
 ('Mthink Mpolicy E06','Compare accuracy and utility with paid evidence and stopping.'),
 ('My8 Mstack Mcore E05','Erase or replace a binding without corrupting the rest.'),
 ('Malloc Mcore','Account for parameter, fact, code and working-state bits separately.'),
 ('Mcore Mtransfer Mgrow','Report six axes, paired units and causal interventions separately.'),
 ('Mlift Mscale Mwide','Test low-dimensional quotient recovery and large-model sensitivity to supplied whitening.'),
 ('Mthink Mpolicy','Compare verification, revision and a paid two-hop bridge with myopic stopping.'),
 ('Mtransfer','Trace-only versus singular-value features and priced anchors.'),
 ('Malloc Mgrow','Compare allocation policies under a fixed information budget.'),
 ('Mtransfer Mlift','Challenge spectral matching with Jordan and nuisance cycles. Sylvester recovery is a separate numerical test.'),
 ('Mlift Mcore Mscale Mwide','Sweep condition, noise, whitening and long-horizon survival.'),
 ('Mpolicy Mthink','Measure false purchases, under-thinking and drift by calibration size.'),
 ('Malloc Mgrow','Compare growth and rebuild work under domain changes and recurring demand.')]


def report(root,rows,plan,smoke):
    folder=Path(root)
    registry=json.loads((Path(__file__).resolve().parents[2]/'Magneto/MATHEMATICAL_RESULT_REGISTRY.json').read_bytes())
    grouped=defaultdict(list)
    completed=set()
    strata={}
    signatures={}
    warm={}
    checkpoints={}
    for (arm,seed),(r,obs) in rows.items():
        j=r['job']
        name=j['job_id']
        b=j['block_id']
        completed.add(name)
        if not b.startswith('M'):
            continue
        cases=json.loads((folder/name/'cases.json').read_bytes())
        signature={c['id']:(c['world_id'],c['target']) for c in cases}
        if signature!=signatures.setdefault((b,seed),signature):
            raise ValueError('Mismatched evaluation targets or world keys '+name)
        if b=='Mx7':
            if seed not in checkpoints:
                checkpoints[seed]=hashlib.sha256((folder/f'mx7-warm-{seed}.pt').read_bytes()).hexdigest()
            if r['metrics']['warm_sha256']!=checkpoints[seed]:
                raise ValueError('Unmatched warm checkpoint '+name)
            sha=r['metrics']['warm_digest']
            if warm.setdefault(seed,sha)!=sha:
                raise ValueError('Unmatched warm parent '+name)
        slices=defaultdict(list)
        for c in cases:
            for key in ('domain','length','condition','noise','reversible','erase','depth','kind','drill',
                        'task','hops','cycle','operator','n','shift'):
                if key in c:
                    slices[f'{key}={c[key]}'].append(c)
        strata[name]={}
        for key,cs in slices.items():
            stats={'rows':len(cs),'worlds':len(set(c['world_id'] for c in cs))}
            for metric in ('score','utility','regret','paid','operator_error','fact_error'):
                if metric in cs[0]:
                    stats[metric]=sum(c[metric] for c in cs)/len(cs)
            if b=='Mpolicy':
                stats['false_purchase']=sum(c['prediction'] and not c['target'] for c in cs)
                stats['missed_purchase']=sum(not c['prediction'] and c['target'] for c in cs)
            strata[name][key]=stats
        grouped[arm].append(dict(job=name,seed=seed,rows=len(obs),distinct_worlds=len(set(c['world_id'] for c in cases)),
            seconds=r['wall_seconds'],parameters=r['parameters'],checkpoint_bytes=(folder/name/'weights.pt').stat().st_size,
            metrics=r['metrics']))
    claims={}
    # Preserve the registered I–III study even as the branch adds new theories.
    by_id={t['id']:t for t in registry['theorems']}
    for number,(blocks,question) in enumerate(MAP,1):
        thm=by_id[f'M-THM-{number:02d}']
        ids=[j['job_id'] for j in plan['jobs'] if j['block_id'] in blocks.split()]
        pending=sorted(set(ids)-completed)
        claims[thm['id']]=dict(title=thm['title'],probe=question,blocks=blocks.split(),jobs=ids,pending=pending,
            status='pending' if pending else ('smoke only' if smoke else 'development measured'))
    lines=['# Magneto Iâ€“III','', 'Smoke data only. No effect claims.' if smoke else 'Development data only. No sealed promotion.',
        '', 'Each row links a theoretical question to the measured analogue. Read MAGNETO.json for every required job and missing receipt.',
        '', '| Question | Blocks | Status |','|---|---|---|']
    lines.extend(f"| {k} {v['probe']} | {', '.join(v['blocks'])} | {v['status']} |" for k,v in claims.items())
    lines+=['','## Native outcomes by seed','', '| Arm | 7 | 19 | 41 |','|---|---:|---:|---:|']
    for arm,records in sorted(grouped.items()):
        results={r['seed']:round(r['metrics']['primary'],5) for r in records}
        lines.append('| '+arm+' | '+' | '.join(str(results.get(i,'pending')) for i in (7,19,41))+' |')
    lines+=['','Inspect MAGNETO_SLICES.json for errors by domain, condition, depth and evidence budget. A shared case, an intervention and a different seed are different units. Do not pool them.',
        'The exact certificate suites, finite probes and owner-data replays in GREEN_REFERENCES.json are separate evidence. No result here proves unrestricted learning or an asymptotic guarantee.']
    (folder/'MAGNETO.md').write_text('\n'.join(lines),encoding='utf8')
    for filename,data in [('MAGNETO.json',dict(claims=claims,by_arm=grouped,warm_parents=warm)),
                          ('MAGNETO_SLICES.json',strata)]:
        (folder/filename).write_text(json.dumps(data,sort_keys=True,allow_nan=False),encoding='utf8')
