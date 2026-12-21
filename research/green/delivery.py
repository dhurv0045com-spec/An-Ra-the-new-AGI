"""Publish measured outcomes before attempting a second copy of final models."""
import errno
import json
import shutil
from anra_v5.palantiri import export_session_archives, verify_session_archive


def deliver(root,out,prefix,files,summary,source,protocol,status,smoke):
    def emit(mapping,brief,full=True):
        result=export_session_archives(root,out,prefix=prefix,source_commit=source,
            protocol_sha256=protocol,full_files=mapping,summary_files=brief,
            include_v6_manifest=True,stored_binaries=True,write_full_zip=full,
            summary_max_bytes=64*1024**2,strict_summary_cap=True,
            rescore={'status':'PASS' if status.get('cold_case_rescore') else 'INCOMPLETE'},
            status='COMPLETE' if status.get('training_complete') else 'PARTIAL')
        for path in result['archives'].values():
            if not verify_session_archive(path,expected_source_commit=source)['verified']:
                raise ValueError(path)
            print('Verified',path,flush=True)

    weights={n:p for n,p in files.items() if n.endswith('/weights.pt')}
    compact={n:p for n,p in files.items() if n not in weights}
    notice=root/'STORAGE.json'
    def layout(split):
        notice.write_text(json.dumps(dict(
            external_weights={n:'jobs/'+n for n in sorted(weights)} if split else {},
            free_bytes=shutil.disk_usage(out).free,
            instructions='Keep jobs/ beside GREEN_FULL.zip for model verification and resume.' if split else 'Self contained.'
        )),encoding='utf8')
        for m in (summary,files,compact):
            m[notice.name]=notice

    needed=sum(p.stat().st_size for p in files.values())+512*1024**2
    split=not smoke and shutil.disk_usage(out).free<needed
    layout(split)
    # A failed full export must never suppress the paired scorecard or cases.
    emit({},summary,False)
    if not split:
        try:
            emit(files,summary)
            return
        except OSError as exc:
            if smoke or exc.errno not in (errno.ENOSPC,errno.EDQUOT if hasattr(errno,'EDQUOT') else 122):
                raise
            layout(True)
            emit({},summary,False)
    print('Space-limited export. Keep jobs/ beside GREEN_FULL.zip. All original weights retained.',flush=True)
    emit(compact,summary)
