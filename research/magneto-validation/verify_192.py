"""Verify a downloaded campaign against the tracked notebook and plan without torch."""
import argparse
from collections import Counter
from hashlib import sha256
import json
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
                check(read(prefix+'stage0.json')['preflight_passed'], job+' preflight')
                for stage in ('stage0','stage1'):
                    report = read(prefix+stage+'.json')
                    check(not report['has_adapter_error'], job+' adapter error')
                    for row in report['verdicts']:
                        stages[stage+'/'+row['status']] += 1
            check(required <= set(r['hashes']), job+' incomplete hashes')
            for name,h in r['hashes'].items():
                with z.open(prefix+name) as stream:
                    check(digest(stream) == h, prefix+name)
            cases = read(prefix+'cases.json')
            check(cases and len(cases)==len({c['id'] for c in cases}), job+' duplicate cases')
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
                    reported_optimizer_updates=updates,tester_status=stages)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('archive',type=Path)
    parser.add_argument('--report',type=Path)
    args=parser.parse_args()
    report=json.dumps(verify(args.archive),indent=2,sort_keys=True)
    print(report)
    if args.report:
        args.report.write_text(report+'\n',encoding='utf8')
