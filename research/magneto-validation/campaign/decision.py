"""Matched two-sensor decisions and finite-horizon revision experiments."""
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def terminal(p):
    return abs(2 * p - 1)


def posterior(p, q, y):
    a, b = (q, 1-q) if y else (1-q, q)
    return p*a / (p*a + (1-p)*b)


def values(p, qs, costs, stake, remaining=(0, 1), depth=True):
    out = [stake*terminal(p)]
    for i in remaining:
        q = qs[i]
        py = p*q + (1-p)*(1-q)
        rest = tuple(j for j in remaining if j != i)
        def child(y):
            pp = posterior(p, q, y)
            return max(values(pp, qs, costs, stake, rest)) if depth else stake*terminal(pp)
        out.append(-costs[i] + py*child(1) + (1-py)*child(0))
    return out


def features(p, qs, cs, stake, rem):
    return [p, *qs, cs[0]/stake, cs[1]/stake, float(0 in rem), float(1 in rem)]


def trace_step(p, qs, cs, stake, rem, action, answer):
    """True-belief one-step values with optimal continuation, in stake units."""
    v = values(p, qs, cs, stake, rem)
    query = max(v[1:]) if rem else v[0]
    selected = v[1 + rem.index(action)] if action != -1 else stake * (2*p-1) * (1 if answer else -1)
    best = int(np.argmax(v))
    oracle = -1 if best == 0 else rem[best-1]
    return dict(oracle_query_value=query/stake, best_nonquery_value=v[0]/stake,
                selected_action_value=selected/stake,
                chosen_kind="QUERY" if action != -1 else "STOP",
                chosen_action=str(action) if action != -1 else "stop_"+str(answer),
                oracle_action=str(oracle) if oracle != -1 else "stop_"+str(int(p >= .5)),
                belief=p, remaining=list(rem), qualities=list(qs),
                costs=[c/stake for c in cs])


def run(arm, seed, steps, device, scale, log):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    large = str(scale).upper() == 'S20'
    # Independent calibration bank and evaluation generator.
    qtrain = rng.uniform(.52, .98, (32768 if large else 8192, 2))
    correct = rng.random(qtrain.shape) < qtrain
    x = torch.tensor(np.log(qtrain/(1-qtrain)), dtype=torch.float32, device=device)
    y = torch.tensor(correct, dtype=torch.float32, device=device)
    cal = nn.Linear(1, 1).to(device)
    opt = torch.optim.AdamW(cal.parameters(), lr=.015, weight_decay=.01)
    learned = arm in ('factored_dp', 'stale_price', 'no_guard', 'no_dp', 'no_crn')
    width = 128 if str(scale).upper() == 'S20' else 64
    model = nn.Sequential(nn.Linear(7, width), nn.Tanh(), nn.Linear(width, width),
                          nn.Tanh(), nn.Linear(width, 3)).to(device)
    if hasattr(log, 'bind') and (learned or arm == 'mlp'):
        module = model if arm == 'mlp' else cal
        def predict(prompts):
            import hashlib
            width = 7 if arm == 'mlp' else 1
            rows = [[(b/127.5-1) for b in hashlib.sha256(s.encode()).digest()[:width]] for s in prompts]
            with torch.no_grad():
                return module(torch.tensor(rows, dtype=torch.float32, device=device)).reshape(len(rows), -1)[:, 0].cpu().tolist()
        log.bind(module, predict)
    if arm == 'mlp':
        # Independent supervised oracle bank, including partial observations.
        xx, yy = [], []
        for _ in range(16384 if large else 4096):
            p = rng.uniform(.03, .97)
            qs = rng.uniform(.53, .98, 2)
            cs = rng.uniform(.005, .24, 2)
            rem = [(0, 1), (0,), (1,)][int(rng.integers(3))]
            v = values(p, qs, cs, 1., rem)
            target = [-2., -2., -2.]
            target[0] = v[0]
            for i, val in zip(rem, v[1:]):
                target[i+1] = val
            xx.append(features(p, qs, cs, 1., rem))
            yy.append(target)
        for _ in range(4096 if large else 1024):
            p, pinf, cost = rng.uniform(.4, .98), rng.uniform(.55, .85), rng.uniform(.01, .08)
            xx.append([p, pinf, 0., cost, 0., 0., 0.])
            yy.append([p, pinf-cost, -2.])
        mx = torch.tensor(xx, dtype=torch.float32, device=device)
        my = torch.tensor(yy, dtype=torch.float32, device=device)
        optm = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.01)
    trainable = learned or arm == 'mlp'
    active = model if arm == 'mlp' else cal
    optimizer = optm if arm == 'mlp' else opt
    start = log.restore(active,optimizer) if trainable and hasattr(log,'restore') else 0
    for step in range(start,steps):
        if learned:
            idx = torch.randint(x.numel(), (16,), device=device)
            loss = F.binary_cross_entropy_with_logits(cal(x.reshape(-1, 1)[idx]).flatten(),
                                                       y.flatten()[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        elif arm == 'mlp':
            idx = torch.randint(len(mx), (16,), device=device)
            loss = F.mse_loss(model(mx[idx]), my[idx])
            optm.zero_grad()
            loss.backward()
            optm.step()
        if step == 0 or step == steps-1:
            log(step+1, loss=float(loss.detach()) if learned or arm == 'mlp' else 0.)
        if trainable and hasattr(log,'checkpoint'):
            log.checkpoint(step+1,active,optimizer)
    with torch.no_grad():
        slope = float(cal.weight.item())
        bias = float(cal.bias.item())

    def calibrate(q):
        if not learned:
            return q
        z = slope * math.log(q/(1-q)) + bias
        return float(np.clip(1/(1+math.exp(-z)), .50001, .9999))

    def policy(p, qs, cs, stake, rem):
        if not rem:
            return -1
        if arm == 'mlp':
            with torch.no_grad():
                out = model(torch.tensor(features(p, qs, cs, stake, rem),
                                         dtype=torch.float32, device=device)).tolist()
            return max((-1, *rem), key=lambda i: out[i+1])
        if arm == 'price_rule':
            # Fixed confidence threshold, using only the cheapest available sensor.
            i = min(rem, key=lambda j: cs[j])
            return i if terminal(p) < .35 and cs[i]/stake < .10 else -1
        costs = cs if arm != 'stale_price' else [stake*.06, stake*.06]
        qq = [calibrate(float(q)) for q in qs]
        v = values(p, qq, costs, stake, rem, depth=arm not in ('myopic', 'no_dp'))
        if arm in ('factored_dp', 'no_crn', 'no_guard', 'stale_price'):
            # Counterfactual samples share uniforms across candidate actions.
            # The no-CRN control uses independent draws for each action.
            draws = 256 if large else 128
            common = np.random.default_rng(177).random(draws)
            sampled = [v[0]]
            for pos, i in enumerate(rem):
                u = np.random.default_rng(177+1009*(pos+1)).random(draws) if arm == 'no_crn' else common
                prob = p*qq[i]+(1-p)*(1-qq[i])
                rest = tuple(j for j in rem if j != i)
                hi = max(values(posterior(p, qq[i], 1), qq, costs, stake, rest))
                lo = max(values(posterior(p, qq[i], 0), qq, costs, stake, rest))
                sampled.append(-costs[i] + np.where(u < prob, hi, lo).mean())
            v = sampled
        best = int(np.argmax(v))
        return -1 if best == 0 else rem[best-1]

    # Freeze distinct pair panels across seeds and arms.
    ev = np.random.default_rng(913771)
    cases = []
    swap_hits = 0
    invariant_hits = 0
    route_changes = shuffled_changes = 0
    for n in range(96):
        for attempt in range(10000):
            p = float(ev.uniform(.18, .82))
            stake = float(ev.uniform(.5, 1.0))
            cs = (ev.uniform(.015, .12, 2)*stake).tolist()
            base = ev.uniform(.57, .91, 2).tolist()
            qa = base.copy()
            qb = base.copy()
            which = n % 2
            qa[which], qb[which] = .55, .96
            va, vb = values(p, qa, cs, stake), values(p, qb, cs, stake)
            if np.argmax(va) != np.argmax(vb) and all(
                sorted(v)[-1]-sorted(v)[-2] >= .01*stake for v in (va, vb)):
                break
        else:
            raise RuntimeError('Could not construct reversal')
        # Shared latent truth and sensor uniforms across arms and pair members.
        truth = int(ev.random() < p)
        uniforms = ev.random(2)
        result = []
        for label, qs in [('low', qa), ('high', qb)]:
            pp, true_p, rem, paid, buys = p, p, (0, 1), 0., 0
            trajectory = []
            first = policy(pp, qs, cs, stake, rem)
            action = first
            while action != -1:
                i = action
                obs = truth if uniforms[i] < qs[i] else 1-truth
                trajectory.append(trace_step(true_p, qs, cs, stake, rem, action, None))
                true_p = posterior(true_p, qs[i], obs)
                paid += cs[i]
                buys += 1
                pp = posterior(pp, calibrate(qs[i]), obs)
                rem = tuple(j for j in rem if j != i)
                action = policy(pp, qs, cs, stake, rem)
            answer = int(pp >= .5)
            trajectory.append(trace_step(true_p, qs, cs, stake, rem, -1, answer))
            reward = (stake if answer == truth else -stake) - paid
            oracle_first = int(np.argmax(va if label == 'low' else vb))-1
            result.append(dict(utility=reward/stake, first=first, oracle=oracle_first,
                               buys=buys, answer=answer, paid=paid/stake,
                               unnecessary=int(first != -1 and oracle_first == -1),
                               fee=float(min(cs)/stake), trajectory=trajectory))
        cases.append(dict(id=f'sensor-{n:03d}', score=float(np.mean([r['utility'] for r in result])),
                          first_correct=float(all(r['first']==r['oracle'] for r in result)),
                          low=result[0], high=result[1]))
        # Equivalent unit change preserves the policy's normalized costs.
        original = policy(p, qa, cs, stake, (0, 1))
        route_changes += original != -1
        shuffled_changes += original != policy(p, qa[::-1], cs, stake, (0, 1))
        invariant_hits += original == policy(p, qa, [100*c for c in cs], 100*stake, (0, 1))
        cases[-1]['no_flip_control'] = dict(first=original, repeat=policy(p, qa, cs, stake, (0, 1)),
                                            utility=result[0]['utility'])
    # Independent cost intervention panel. Only prices change within a pair.
    cost_rng = np.random.default_rng(450881)
    for n in range(96):
        for attempt in range(10000):
            p = float(cost_rng.uniform(.18, .82))
            stake = float(cost_rng.uniform(.5, 1.))
            qs = cost_rng.uniform(.65, .98, 2).tolist()
            cs = (cost_rng.uniform(.005, .22, 2)*stake).tolist()
            swapped = cs[::-1]
            va, vb = values(p, qs, cs, stake), values(p, qs, swapped, stake)
            if np.argmax(va) != np.argmax(vb) and all(
                sorted(v)[-1]-sorted(v)[-2] >= .01*stake for v in (va, vb)):
                break
        else:
            raise RuntimeError('Could not construct cost reversal')
        truth = int(cost_rng.random() < p)
        uniforms = cost_rng.random(2)
        results = []
        for prices, v in ((cs, va), (swapped, vb)):
            pp, true_p, rem, paid = p, p, (0, 1), 0.
            trajectory = []
            first = action = policy(pp, qs, prices, stake, rem)
            while action != -1:
                i = action
                obs = truth if uniforms[i] < qs[i] else 1-truth
                trajectory.append(trace_step(true_p, qs, prices, stake, rem, action, None))
                true_p = posterior(true_p, qs[i], obs)
                paid += prices[i]
                pp = posterior(pp, calibrate(qs[i]), obs)
                rem = tuple(j for j in rem if j != i)
                action = policy(pp, qs, prices, stake, rem)
            answer = int(pp >= .5)
            trajectory.append(trace_step(true_p, qs, prices, stake, rem, -1, answer))
            oracle = int(np.argmax(v))-1
            results.append(dict(first=first, oracle=oracle, answer=answer, paid=paid/stake,
                                trajectory=trajectory,
                                utility=float((stake if answer == truth else -stake)/stake-paid/stake)))
        hit = all(r['first'] == r['oracle'] for r in results)
        swap_hits += hit
        cases.append(dict(id=f'cost-{n:03d}', score=float(np.mean([r['utility'] for r in results])),
                          first_correct=float(hit), original=results[0], swapped=results[1]))
    # Independent stationary revision calibration bank. Future candidate correctness
    # is Bernoulli(p_inf), with a fixed cost per revision and observable probabilities.
    rev_rng = np.random.default_rng(712 + seed)
    pinf_true = .72
    pinf = float(np.mean(rev_rng.random(8192) < pinf_true))
    def revise(pcur, cost, forecast):
        if arm == 'mlp':
            with torch.no_grad():
                z = model(torch.tensor([pcur, pinf, 0., cost, 0., 0., 0.],
                                       dtype=torch.float32, device=device))
            return bool(z[1] > z[0])
        if arm == 'price_rule':
            return pcur < .65 and cost < .04
        if arm == 'stale_price':
            cost = .04
        if arm not in ('myopic', 'no_guard', 'no_dp') and pcur >= pinf:
            return False
        # A small independent counterfactual bank gives a noisy continuation
        # estimate. The cap suppresses optimistic repeat revisions.
        continuation = pinf if arm in ('myopic', 'no_dp') else forecast
        return pcur < continuation-cost

    rev = []
    for n in range(96):
        p0 = float(ev.uniform(.72, .85) if n % 2 else ev.uniform(.60, .74))
        cost = float(ev.uniform(.01, .08))
        uniforms = ev.random(5)
        forecasts = (rev_rng.random((4, 8)) < pinf).mean(axis=1)
        pcur, spent, count = p0, 0., 0
        while count < 4:
            if not revise(pcur, cost, float(forecasts[count])):
                break
            spent += cost
            count += 1
            pcur = pinf
        oracle_gain = max(0., pinf_true-cost-p0)
        actual_gain = (pinf_true-spent-p0) if count else 0.
        rev.append(max(0., oracle_gain-actual_gain))
        cases.append(dict(id=f'revision-{n:03d}', score=float(-rev[-1]),
                          stopping_regret=float(rev[-1]), revisions=count,
                          stationary=True, realized=float((uniforms[min(count, 4)] < (pinf_true if count else p0))-spent)))
    # Deliberate nonstationarity is reported separately from the stationary gate.
    for n in range(24):
        p0 = float(ev.uniform(.55, .85))
        actual_next = .92 if n % 2 else .42
        cost = .04
        take = revise(p0, cost, float((rev_rng.random(8) < pinf).mean()))
        regret = max(0., actual_next-cost-p0) - (actual_next-cost-p0 if take else 0.)
        cases.append(dict(id=f'nonstationary-{n:03d}', score=float(-regret),
                          stopping_regret=float(regret), stationary=False, refined=bool(take),
                          realized=float(ev.random() < (actual_next if take else p0)) - (cost if take else 0.)))
    utility = float(np.mean([c['score'] for c in cases if c['id'].startswith('sensor-')]))
    metrics = dict(primary=utility, paired_utility=utility,
                   paired_first_accuracy=float(np.mean([c['first_correct'] for c in cases[:96]])),
                   stationary_regret=float(np.mean(rev)),
                   nonstationary_regret=float(np.mean([c['stopping_regret'] for c in cases if c['id'].startswith('nonstationary-')])),
                   mean_purchases=float(np.mean([(c['low']['buys']+c['high']['buys'])/2 for c in cases[:96]])),
                   calibration_slope=slope, calibration_bias=bias)
    metrics.update(unit_invariance=invariant_hits/96, cost_swap_flip_accuracy=swap_hits/96,
                   cost_swap_pairs=96., route_off_action_change=route_changes/96,
                   shuffled_evidence_action_change=shuffled_changes/96)
    for lo, hi, label in [(0., .05, 'low'), (.05, .09, 'mid'), (.09, 1., 'high')]:
        rows = [r for c in cases[:96] for r in (c['low'], c['high']) if lo <= r['fee'] < hi]
        metrics['false_purchase_'+label] = float(np.mean([r['unnecessary'] for r in rows])) if rows else 0.
    state = {f'cal.{k}': v.detach().cpu() for k, v in cal.state_dict().items()}
    state.update({f'model.{k}': v.detach().cpu() for k, v in model.state_dict().items()})
    return metrics, cases, state
