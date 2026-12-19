"""Live GAUNTLET custody for native numeric campaign models."""
from dataclasses import replace
import hashlib
from pathlib import Path
import json
import os
import numpy as np
import torch
from anra_v5.planthir.gauntlet_bridge import GauntletBridge as Bridge
import acquire


def _write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, allow_nan=False, sort_keys=True), encoding='utf8')
    tmp.replace(path)


def audit_data(seed):
    result = {}
    for split in ('train', 'eval'):
        a, b, y = acquire.worlds(seed*100000+(50002 if split == 'eval' else 1), 16, 2, split == 'eval')
        rows = []
        for x, view in ((a, 'base'), (b, 'irrelevant_edit')):
            expected = acquire.oracle(x)
            for i in range(len(y)):
                rows.append(dict(prompt=str(x[i].tolist()), gold=int(y[i]),
                    oracle_expected=int(expected[i]), parent_id=f'{split}-{i}',
                    view=view, case_id=f'{split}-{i}-{view}'))
        result[split] = rows
    return result


def numeric_integrity(spec, ctx):
    """Check numeric transport with numeric gold at the typed boundary."""
    from gauntlet.v4 import testers as t
    cases = [replace(c, gold=c.gold.split(':')[-1], value_kind='numeric')
             for c in t.build_compositional_tasks()[:8]]
    ad = ctx.adapter
    batch = ad.predict_batch(cases)
    if len(batch) != len(cases):
        raise RuntimeError('Numeric batch length mismatch')
    scores = [t.strict_parse_and_score(v, c, contract=ad.io_contract) for c, v in zip(cases, batch)]
    if spec.test_id == 'I02':
        serial = [ad.predict_batch([c])[0] for c in cases]
        for c, v in zip(cases, serial):
            t.strict_parse_and_score(v, c, contract=ad.io_contract)
        rate = float(np.isclose(np.asarray(batch, float), np.asarray(serial, float), rtol=1e-5, atol=1e-6).mean())
        metric = 'numeric_serial_batch_parity'
    else:
        rate = 1 - sum(r['truncated'] for r in scores)/len(scores)
        metric = 'numeric_non_truncation'
    if rate != 1:
        return t._fail(spec, metric, rate, n=len(cases), code='NUMERIC_INTEGRITY',
            subsystem='numeric_adapter', detail='Numeric transport mismatch',
            next_action='Inspect batched evaluation', g_corr_hint='FIX_IO')
    return t._pass(spec, metric, rate, n=len(cases))


def unavailable_panel(spec, ctx):
    from gauntlet.v4 import testers as t
    return t._na(spec, 'Generic cognitive panel has no native campaign task interface; use cold-rescored domain cases.')


def numeric_throughput(spec, ctx):
    from gauntlet.v4 import testers as t
    cases = [replace(c, gold=c.gold.split(':')[-1], value_kind='numeric')
             for c in t.build_compositional_tasks()[:8]]
    t._eval_cases_scored(ctx, 'numeric_throughput', cases)
    return t._run_e02(spec, ctx)


class Log:
    """Bind a live module once, preflight before updates and evaluate after training."""
    def __init__(self, job, device, folder):
        self.job, self.device, self.folder = job, device, Path(folder)
        self.logs = []
        self.adapter = None
        self.handles = []

    def __call__(self, step, **metrics):
        self.logs.append(dict(step=int(step), **metrics))
        _write(self.folder/'curve.json', self.logs)

    def bind(self, module, predict, *, dataset=None, loss_fn=None, weighted_loss_fn=None, train_step_fn=None):
        if self.adapter is not None:
            raise ValueError('duplicate model binding')
        self.module = module
        self.params = sum(p.numel() for p in module.parameters())
        self.initial = hashlib.sha256(b''.join(p.detach().cpu().numpy().tobytes()
                                              for p in module.parameters())).hexdigest()
        self.reached = set()
        # Native modules require task-specific inputs. The callback owns rendering.
        self.adapter = Bridge.build_live_adapter(model_id=self.job['job_id'],
            architecture_id=self.job['arm_id'], io_contract='numeric_readout',
            device=self.device, predict_numeric_fn=predict,
            training_metadata={'block_id': self.job['block_id'], 'seed': self.job['init_seed'],
                               'generic_panels': 'unavailable without native task interface'})
        if dataset is None and self.job['block_id'] == 'acquire':
            dataset = audit_data(self.job['init_seed'])
        training = module.training
        module.eval()
        devices = [torch.device(self.device).index or 0] if str(self.device).startswith('cuda') else []
        try:
            with torch.random.fork_rng(devices=devices):
                report = Bridge.run_v4_stage0_preflight(self.adapter, dataset=dataset,
                    loss_fn=loss_fn, weighted_loss_fn=weighted_loss_fn,
                    train_step_fn=train_step_fn, fail_fast=True)
        finally:
            module.train(training)
        _write(self.folder/'stage0.json', report)
        if not report['preflight_passed'] or report['has_adapter_error']:
            failures = [v for v in report.get('verdicts', [])
                        if v.get('status') in ('FAIL', 'ADAPTER_ERROR')]
            raise RuntimeError('Stage 0 rejected ' + str(self.folder) + ': ' +
                               json.dumps(failures, default=str, sort_keys=True))
        # Only training gradients count toward the reachability receipt.
        for name, p in module.named_parameters():
            if p.requires_grad:
                self.handles.append(p.register_hook(lambda grad, n=name: self.reached.add(n)))

    def finish(self):
        if self.adapter is None:
            if self.job['architecture'] not in ('price_rule', 'myopic'):
                raise RuntimeError('Missing live model')
            return
        if not self.reached:
            raise RuntimeError('no training gradients')
        for h in self.handles:
            h.remove()
        _write(self.folder/'gradient.json', dict(initial=self.initial, reached=sorted(self.reached),
            missing=sorted({n for n,p in self.module.named_parameters() if p.requires_grad}-self.reached)))
        self.module.eval()
        self.adapter.module = self.module
        before = self.adapter.get_parameter_digest()
        overrides = {f'C{i:02d}': unavailable_panel for i in range(1,8)}
        if not (os.environ.get('HEX_GREEN') == '1' and self.job['block_id'].lower() == 'x6'):
            overrides.update(I02=numeric_integrity, I03=numeric_integrity, E02=numeric_throughput)
        report = Bridge.run_v4_stage1_checkpoint(self.adapter, batch_size=64, tester_overrides=overrides)
        if before != self.adapter.get_parameter_digest():
            raise RuntimeError('weight mutation')
        _write(self.folder/'stage1.json', report)
        diagnostics = Bridge.v4_report_to_diagnostics_payload(report)
        _write(self.folder/'diagnostics.json', diagnostics)
        if report['has_adapter_error']:
            raise RuntimeError('Stage 1 adapter error '+str(self.folder))
