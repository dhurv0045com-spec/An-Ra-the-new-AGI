"""Development screens only. Evaluate every seed separately and keep missingness."""
def screen(rows,smoke):
    output={}
    for seed in (7,19,41):
        def m(block,arm,key='primary'):
            return rows[block+'_'+arm,seed][0]['metrics'][key]
        def check(name,fn):
            try:
                values=fn()
                status='PASS' if all(values.values()) else 'FAIL'
            except KeyError as e:
                values={'missing':str(e)}
                status='PENDING'
            output[f'{name}/{seed}']=dict(status='SMOKE_ONLY' if smoke else status,checks=values)
        def acq():
            t=lambda k:m('acquire','tied_executor',k)
            return dict(retrieval=t('d1')>=.85,depth2=t('d2')>=.85,
                        route=t('d2')>t('off_d2'),sham=t('d2')>m('acquire','shuffled_witness','d2'))
        check('acquire',acq)
        def prefix():
            t=lambda k:m('E01','true_prefix',k)
            b=lambda k:m('E01','bijective',k)
            return dict(iid=min(t('iid'),b('iid'))>=.85,collision=m('E01','collision_2to1','iid')<b('iid'),
                        extrapolation=all(t(k)>=.85 and b(k)<=1/8+.02 for k in ['plus1','plus2','cross']))
        check('E01',prefix)
        def lift():
            return dict(gap=all(m('E02','lift',k)-m('E02',a,k)>=.25
                                for k in ['l1','mixed'] for a in ['bptt','so_only']),
                        parity=m('E02','so_only','l1_parity0')>m('E02','so_only','l1_parity1'))
        check('E02',lift)
        def transfer():
            def crossing(block,arm):
                c=m(block,arm,'crossing_steps')
                if c<0:
                    raise KeyError('censored '+block+'/'+arm)
                return c
            def total(b):
                return m(b,'canonical_transfer','pre_samples')+16*crossing(b,'canonical_transfer')
            return dict(speed=crossing('E03','canonical_transfer')<=.6*crossing('E03','scratch'),
                        negative=m('E03','low_rank')<m('E03','scratch'),
                        order=total('E03')<total('E03-reverse'))
        check('E03',transfer)
        def retain():
            candidate='post_project_replay_expand'
            relevant=[candidate,'phased_orthogonal','pre_project','dead_expand']
            if min(m('E04',a,'parent_accuracy') for a in relevant)<.85:
                raise KeyError('parent acquisition below 85%')
            t=lambda k:m('E04',candidate,k)
            return dict(old=t('task0')>=.9,new=min(t('task'+str(i)) for i in (1,2,3))>=.85,
                        expansion=t('expansion_drift')==0,
                        value=m('E04','phased_orthogonal','task0')>=m('E04','phased_orthogonal','parent_accuracy')-.01,
                        controls=all(t('task0')>m('E04',a,'task0') for a in relevant[2:]))
        check('E04',retain)
        def memory():
            if not all(m('E05',a,'timing_device_is_t4') for a in ['delta_sparse','recency']):
                raise KeyError('T4 timing unavailable')
            return dict(accuracy=all(m('E05','delta_sparse',k)-m('E05','recency',k)>=.10
                                     for k in ['erase_64','erase_128','stack_64','stack_128']),
                        speed=m('E05','delta_sparse','fp16_ms_per_update')<=1.5*m('E05','recency','fp16_ms_per_update'))
        check('E05',memory)
        for b in ('E06','E06-large'):
            def decide():
                t=lambda k:m(b,'factored_dp',k)
                return dict(utility=all(t('primary')>m(b,a) for a in ['price_rule','myopic','mlp']),
                            regret=t('stationary_regret')<=.01,units=t('unit_invariance')==1,
                            reversal=t('cost_swap_flip_accuracy')>=.85)
            check(b,decide)
        def graft():
            return dict(joint=all(m('X6','graft')>m('X6',a) for a in ['parent','sham','dense']),
                        supported=m('X6','graft','terminal_supported')>=m('X6','parent','terminal_supported'),
                        regret=m('X6','graft','regret')<=m('X6','dense','regret'))
        check('X6',graft)
    return output
