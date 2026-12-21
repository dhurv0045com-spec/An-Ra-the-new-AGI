"""Regress the two failures seen after Magneto training on Kaggle."""
import errno
import json
import math
import tempfile
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile
from anra_v5.palantiri import GauntletBridge
from anra_v5.planthir.design import exact_mcnemar_test
from research.green import delivery


def test_paired():
    for n in [1,2,31,1023,1024,2048,4096,8192]:
        for k in [0,n//3,n//2]:
            a=[True]*k+[False]*(n-k)
            b=[not x for x in a]
            p=exact_mcnemar_test(a,b)['p_value']
            if n<=1024:
                assert p==min(1,2*sum(math.comb(n,i) for i in range(k+1))/(1<<n))
            if k==n//2:
                assert p==1
            assert p==exact_mcnemar_test(b,a)['p_value']
    for n in (1024,4096):
        reports=[dict(model_id=str(i),case_outcomes={str(j):bool(i) for j in range(n)},
                      training_metadata=dict(attempted_updates=1,successful_updates=1,effective_batch_size=16))
                 for i in (1,0)]
        pair=GauntletBridge.run_v4_stage2_campaign(reports)
        assert not pair['has_adapter_error'],pair['adapter_errors']
        assert next(v for v in pair['verdicts'] if v['test_id']=='G02')['status']=='FAIL'


def test_disk():
    with tempfile.TemporaryDirectory() as tmp:
        out=Path(tmp)
        root=out/'jobs'
        (root/'one').mkdir(parents=True)
        files={k:root/k for k in ['one/weights.pt','one/cases.json','STATUS.json']}
        for p in files.values():
            p.write_bytes(b'{}')
        real=delivery.export_session_archives
        calls=[]
        def fail_once(*args,**kw):
            calls.append(kw['write_full_zip'])
            if len(calls)==2:
                assert (out/'GREEN_SUMMARY.zip').exists()
                raise OSError(errno.ENOSPC,'simulated disk exhaustion')
            return real(*args,**kw)
        with patch.object(delivery,'export_session_archives',fail_once),patch.object(
                delivery.shutil,'disk_usage',return_value=type('Space',(),dict(free=10**11))()):
            delivery.deliver(root,out,'GREEN',files,{'STATUS.json':files['STATUS.json']},
                             'a'*40,'b'*64,dict(training_complete=True,cold_case_rescore=True),False)
        assert calls==[False,True,False,True]
        with ZipFile(out/'GREEN_FULL.zip') as z, ZipFile(out/'GREEN_SUMMARY.zip') as b:
            assert z.read('one/cases.json')==b'{}'
            assert z.read('STORAGE.json')==b.read('STORAGE.json')
            assert (out/json.loads(z.read('STORAGE.json'))['external_weights']['one/weights.pt']).read_bytes()==b'{}'


if __name__=='__main__':
    test_paired()
    test_disk()
    print('PASS')
