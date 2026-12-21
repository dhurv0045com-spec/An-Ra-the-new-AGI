"""Rescore an intact original Kaggle jobs directory. Never dispatch training."""
import sys, subprocess
import tempfile
from pathlib import Path
from prepare import BASE
sys.path.insert(0,str(BASE))
import run


def recover(root,out):
    identity=run.read(root/'identity.json')
    if not run.GREEN or identity['smoke'] or identity['protocol']!=run.PLAN['protocol_sha256']:
        raise ValueError('Requires original FULL jobs for the registered Magneto protocol')
    if identity['source']!='a243d574d011316fbe201a22a2e70c01bdd2f6a9':
        raise ValueError('Unexpected source')
    out.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as d:
        work=Path(d)
        for j in run.JOBS:
            if not run.valid(j,root,False):
                raise ValueError('Missing '+j['job_id'])
            (work/j['job_id']).symlink_to(root/j['job_id'],target_is_directory=True)
        for name in ['identity.json','GREEN_REFERENCES.json','GREEN_ADMISSION.json','GREEN_LAUNCH.json',
                     'mx7-warm-7.pt','mx7-warm-19.pt','mx7-warm-41.pt']:
            if (root/name).exists():
                (work/name).symlink_to(root/name)
        status=run.analyze(work,False)
        run.write(work/'RESCORE.json',dict(original_source=identity['source'],mode='analysis only',
            correction='exact integer McNemar ratio',analysis_source=subprocess.check_output(
                ['git','rev-parse','HEAD'],cwd=BASE,text=True).strip()))
        files={p.name:p for p in work.iterdir() if p.is_file() and p.suffix in ('.md','.json','.jsonl')}
        files['development_plan.json']=run.PLAN_FILE
        bundle=run.export_session_archives(work,out,prefix='GREEN_RECOVERED',source_commit=identity['source'],
            protocol_sha256=identity['protocol'],summary_files=files,write_full_zip=False,
            summary_max_bytes=64*1024**2,strict_summary_cap=True)
        assert run.verify_session_archive(bundle['archives']['summary'],expected_source_commit=identity['source'])['verified']
        print(status,bundle['archives'])


if __name__=='__main__':
    recover(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve())
