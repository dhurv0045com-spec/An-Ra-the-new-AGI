"""Verify a downloaded campaign against the tracked notebook and plan without torch."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import io
from pathlib import Path
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
NOTEBOOK = HERE.parents[1] / 'notebooks/MAGNETO_192_KAGGLE.ipynb'


def check(condition, message):
    if not condition:
        raise ValueError(message)


def digest(stream):
    h = sha256()
    for block in iter(lambda: stream.read(1 << 20), b''):
        h.update(block)
    return h.hexdigest()


def verify_stage(report, stage, job, modern):
    check(report.get('stage') == stage, job+' stage number')
    check(report.get('model_id') == job, job+' stage model')
    check(not report['has_adapter_error'], job+' adapter error')
    rows = report['verdicts']
    ids = [r['test_id'] for r in rows]
    check(len(ids) == len(set(ids)), job+' duplicate testers')
    if modern:
        expected = ({'H01','D01','D02','D03','D04','L01','L02','L03','A01','A02'}
                    if stage == 0 else
                    {'I01','I02','I03','A03','A04','C01','C02','C03','C04','C05','C06','C07','E01','E02'})
        check(set(ids) == expected, job+' tester inventory')
    for row in rows:
        check(row['status'] in ('PASS','FAIL','NOT_APPLICABLE'), job+' invalid verdict')
        if stage == 0:
            check(row['status'] != 'FAIL', job+' failed preflight')
    if stage == 0:
        check(report['preflight_passed'], job+' preflight')
    return rows


def verify_handoff(blob, job, identity, result):
    with ZipFile(io.BytesIO(blob)) as bundle:
        names = bundle.namelist()
        check(len(names) == len(set(names)), job+' duplicate handoff entries')
        manifest = json.loads(bundle.read('EVALUATION_HANDOFF_MANIFEST.json'))
        check(manifest['schema'] == 'gauntlet-handoff-manifest-v1', job+' handoff schema')
        check(manifest['model_id'] == job and manifest['source_commit_sha'] == identity['source'],
              job+' handoff identity')
        check(manifest['io_contract']['kind'] == 'byte_lm', job+' handoff contract')
        ckpt = manifest['checkpoint_file']
        check(ckpt in names, job+' missing handoff checkpoint')
        with bundle.open(ckpt) as stream:
            check(digest(stream) == manifest['checkpoint_sha256'] == result['hashes']['weights.pt'],
                  job+' handoff checkpoint checksum')
        check('model_snapshot/magneto_x6_portable.py' in names, job+' missing portable loader')


def verify_crossed(cases, metrics, job):
    panel = [c for c in cases if c['id'].startswith('2-')]
    check(bool(panel), job+' missing depth two')
    hits = copies = 0
    for case in panel:
        x = case['prompt']
        table = dict(zip(x[:36:2], x[1:36:2]))
        start = x[36]-32
        targets = [table[13+table[7+(start+k)%6]-32]-32 for k in range(4)]
        record = case['crossed']
        check(len(set(targets)) == 4 and targets == record['target'], job+' crossed oracle')
        check(record['last_row'] == [x[35]-32]*4 or 7 <= x[34] <= 12, job+' last row')
        last = table[7+(x[34]-7+2)%6] if 7 <= x[34] <= 12 else x[35]
        check(record['last_row'] == [x[35]-32]*2+[last-32]*2, job+' copy control')
        check(record['joint'] == (targets == record['prediction']), job+' joint score')
        check(record['copy_joint'] == (targets == record['last_row']), job+' copy score')
        hits += record['joint']
        copies += record['copy_joint']
    check(metrics['crossed_joint'] == hits/len(panel) and
          metrics['crossed_copy_joint'] == copies/len(panel), job+' crossed mean')


def verify(archive):
    plan = json.loads((HERE / 'development_plan.json').read_bytes())
    nb = json.loads(NOTEBOOK.read_bytes())
    sidecar = Path(str(archive)+'.sha256')
    with archive.open('rb') as data:
        zip_digest = digest(data)
    check(sidecar.read_text().split()[0].lower() == zip_digest, 'Archive checksum')
    with ZipFile(archive) as z:
        def read(name):
            return json.loads(z.read(name))
        check(len(z.namelist()) == len(set(z.namelist())), 'Duplicate archive members')
        check(read('development_plan.json') == plan, 'Unexpected plan')
        identity = read('identity.json')
        status = read('STATUS.json')
        meta = nb['metadata']
        check(identity['source'] == meta['planthir_source_commit'], 'Unexpected source')
        check(identity['protocol'] == plan['protocol_sha256'], 'Protocol mismatch')
        check(identity['platform'] == plan['platform_commit'], 'Wrong Palantiri version')
        revisions = identity.get('revisions', {})
        expected_revisions = meta.get('magneto_revisions')
        if expected_revisions is not None:
            check(revisions == expected_revisions, 'Revision mismatch')
        modern = bool(revisions) or 'live.py' in identity.get('code', {})
        if modern:
            check(isinstance(revisions, dict), 'Invalid revisions')
            check(set(revisions) == {'Elendril','hitchhiker','palantiri','gauntlet-v3'},
                  'Incomplete revision custody')
            check(all(isinstance(v, str) and len(v) == 40 and
                      all(c in '0123456789abcdef' for c in v.lower())
                      for v in revisions.values()), 'Invalid revision hash')
            check('live.py' in identity.get('code', {}), 'Missing live adapter revision')
            check(expected_revisions is not None, 'Notebook lacks revision pins')
        check(identity['smoke'] == (status['mode'] == 'SMOKE'), 'Mode mismatch')
        pending = set(status['pending'])
        planned = {j['job_id'] for j in plan['jobs']}
        check(len(planned) == 192 and pending <= planned, 'Unknown jobs')
        check({p.split('/')[0] for p in z.namelist() if p.endswith('/result.json')} == planned-pending,
              'Result inventory mismatch')
        stages, blocks = Counter(), Counter()
        total, updates = 0, 0
        for j in plan['jobs']:
            job = j['job_id']
            if job in pending:
                continue
            prefix = job+'/'
            r = read(prefix+'result.json')
            check(r['job'] == j and r['smoke'] == identity['smoke'], job)
            required = {'cases.json','weights.pt','curve.json'}
            fixed = j['architecture'] in ('myopic','price_rule')
            expected = 0 if fixed else (4 if identity['smoke'] else j['updates'])
            check(r['optimizer_updates'] == expected, job+' updates')
            updates += expected
            if not fixed:
                required.update(['stage0.json','stage1.json','gradient.json'])
                if modern:
                    required.add('diagnostics.json')
                for stage in ('stage0','stage1'):
                    report = read(prefix+stage+'.json')
                    for row in verify_stage(report, int(stage[-1]), job, modern):
                        stages[stage+'/'+row['status']] += 1
                if modern:
                    diag = read(prefix+'diagnostics.json')
                    check(diag['model_id'] == job and diag['stage'] == 1 and
                          not diag['has_adapter_error'] and not diag['adapter_errors'], job+' diagnostics')
                    gradient = read(prefix+'gradient.json')
                    check(gradient.get('reached') and gradient.get('initial'), job+' gradient receipt')
                    if j['block_id'] == 'X6' and j['architecture'] == 'graft' and j['init_seed'] == 7:
                        required.add('GAUNTLET_X6_HANDOFF.zip')
            check(required <= set(r['hashes']), job+' incomplete hashes')
            for name,h in r['hashes'].items():
                check(Path(name).name == name, job+' invalid artifact name')
                with z.open(prefix+name) as stream:
                    check(digest(stream) == h, prefix+name)
            if 'GAUNTLET_X6_HANDOFF.zip' in r['hashes']:
                verify_handoff(z.read(prefix+'GAUNTLET_X6_HANDOFF.zip'), job, identity, r)
            cases = read(prefix+'cases.json')
            check(cases and len(cases)==len({c['id'] for c in cases}), job+' duplicate cases')
            if modern:
                check(all(len(c['world_id']) == 64 for c in cases), job+' world identifiers')
                if j['block_id']=='acquire':
                    verify_crossed(cases,r['metrics'],job)
            total += len(cases)
            blocks[j['block_id']] += 1
        contrasts = read('contrasts.json')
        check(status['completed'] == sum(blocks.values()), 'Completion count')
        check(len(contrasts) == status['comparisons'], 'Comparison count')
        if not pending:
            key = lambda x:(x['block_id'],x['control_arm'],x['treatment_arm'])
            check(len(contrasts)==54 and {key(x) for x in contrasts} ==
                  {key(x) for x in plan['spec']['contrasts']}, 'Comparison scope')
        return dict(status=status,source=identity['source'],platform=identity['platform'],
                    protocol=identity['protocol'],torch=identity['torch'],devices=identity['devices'],
                    notebook_bytes=NOTEBOOK.stat().st_size,notebook_sha256=sha256(NOTEBOOK.read_bytes()).hexdigest(),
                    archive_sha256=zip_digest,by_block=blocks,case_rows=total,
                    reported_optimizer_updates=updates,tester_status=stages,revisions=revisions)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('archive',type=Path)
    parser.add_argument('--report',type=Path)
    args=parser.parse_args()
    report=json.dumps(verify(args.archive),indent=2,sort_keys=True)
    print(report)
    if args.report:
        args.report.write_text(report+'\n',encoding='utf8')
