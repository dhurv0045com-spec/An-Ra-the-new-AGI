# DIA-15 and DIA-16 | Which question helps after a rule change?

**Keep the new policies experimental.** The combined revision improved on the
original filter by 49 correct answers on 768 late-switch queries. It beat
last-only by eight. Neither late-switch block established a reliable advantage
over last-only. On rare returns, raising the switch odds cost 30 correct
answers at the same synthetic probe design.

[First plan](DIA16_PLAN.md) · [First scores](../../Experiment%20Result/BALAH/DIA16.json) ·
[Second plan](DIA16B_PLAN.md) · [Second scores](../../Experiment%20Result/BALAH/DIA16B.json) ·
[Exploratory diagnostics](../../Experiment%20Result/BALAH/DIA16_diagnostics.json)

## How the test works

Four old examples can fit several partitions into skills. Each learner gets
the same first two purchases. Each then spends its own final purchase, receiving
a binary response to the empty question and each of six eight-symbol guesses.
The teacher spends 21 replies and the learner submits 144 symbols in all.
The held-out judge scores eight first guesses per history before giving
feedback. Candidate questions and scoring queries are disjoint.

The DIA-15 filter continually reintroduces prior probability. DIA-15B instead
allows a single change to another group in each partition. It averages over
possible change times and groupings. DIA-16 uses that distribution to choose
a final input and six guesses. The detection strategy seeks information about
whether a late change occurred. The value strategy maximizes expected correct
first answers averaged over the ten available inputs, integrating over seven
possible reply patterns. A tie on the ranking falls back to the old examples.

## First screen · 576 histories, 5,184 jobs

| Policy | Late switches / 1,024 | No switch / 2,048 | All / 4,608 |
|---|---:|---:|---:|
| Old 20% filter | 225 | 1,171 | 1,721 |
| Last purchase alone | 333 | 734 | 1,333 |
| Faster 50% filter | 274 | 1,122 | 1,736 |
| Alternative groups by size | 293 | 1,153 | 1,798 |
| Equal groups | 294 | 1,154 | 1,794 |
| Equal groups, rerank guesses | 280 | 1,162 | 1,807 |
| Reply entropy | 287 | 1,195 | 1,847 |
| Switch information | 306 | 1,109 | 1,713 |
| Expected correct answers | 329 | 1,197 | 1,891 |

**DIA-15B held.** Equal groups beat the original filter on both late blocks,
but trailed last-only by 39 in total. **DIA-16 held.** The value selector
improved on the same learner with frozen purchases by 35. The two paired
95% intervals were 0.00 to +10.16 and −4.49 to +8.20 percentage points.
Both missed the strictly positive lower-bound requirement.

An exploratory check replayed the actual third guesses against the old rule.
Entropy gave a distinguishable reply in 127/128 late switches and value in
124/128. Yet value answered 42 more questions correctly. Distinguishing a
change and inferring the new rule measure different capabilities.

## Second screen · 336 fresh histories, 2,688 jobs

The second revision tripled the relative probability of a late switch.
It also tested scoring possible purchases on 24 synthetic words instead of
the candidate pool. Those words were drawn without seeing test inputs or
labels. The selector received no extra teacher replies.

| Policy | Late switches / 768 | Rare return / 384 | All / 2,688 |
|---|---:|---:|---:|
| Original filter | 206 | 111 | 1,199 |
| Last only | 247 | 51 | 871 |
| Equal groups | 227 | 110 | 1,229 |
| Entropy | 219 | 139 | 1,275 |
| Original value selector | 207 | 142 | 1,274 |
| Higher switch odds, original question | 254 | 106 | 1,253 |
| Synthetic probes, original odds | 228 | 143 | 1,300 |
| Higher odds and synthetic probes | 255 | 113 | 1,307 |

**DIA-15C held.** Higher odds beat equal groups in both late blocks, but
neither comparison against last-only cleared zero. **DIA-16B held.** The
combined policy tied last-only 123 to 123 in one block and won 132 to 124
in the other. Paired intervals were −5.73 to +5.73 and −4.43 to +8.59 points.
The rare-return loss versus the original value policy was 29/384, beyond
the two-point tolerance. The combined policy gained just one late-switch
answer over changing the odds alone. The first value selector's gain over
the filter shrank from 104 extra answers on 1,024 late queries to one on
768 fresh queries. Keep the rounds separate.

## Limits and next decision

Both studies replayed all 7,872 jobs in separate processes. The receipt
checker reconstructed labels from chronological purchase positions and
reproduced both decisions. Recorded acquisition, shared search and ranking
CPU times totaled 36.03 and 31.61 seconds, excluding setup and replay.

Gauntlet G01 passed both rounds. G02 flagged last-only against the filter
on the first query across the full mix of histories (−9.2 and −9.5 points).
The other two Stage 2 checks were unavailable. This was a performance
regression, with no adapter errors. The tables aggregate all eight queries.
The aggregate comparisons are descriptive. The original plans use bootstrap
intervals over whole histories with 10,000 paired resamples.

The hypotheses, mapping family and switch odds are supplied by the designer.
These are CPU symbolic studies. The neural Meridian notebook uses separate
tests. The next test should estimate change odds from earlier paid evidence
on distinct development histories, freeze that estimator and compare with
fixed odds under blinded shifts in switch frequency. Include stable and
rare-return controls before replacing a policy.

## Reproduction

Use the repository environment after platform checks. Each command starts a
fresh process. Use empty folders outside Git. The original source IDs are
f1ad6730 and 45b23b7e respectively. For new runs use the reporting checkout
for both commands. Original receipts stay bound to their source commits.

~~~powershell
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python -m experiments.dia16_campaign ../round1
python -m experiments.dia16_campaign ../round1 --replay
python -m tools.verify_dia16 ../round1
python -m experiments.dia16_campaign ../round2 --revised
python -m experiments.dia16_campaign ../round2 --revised --replay
python -m tools.verify_dia16 ../round2
python -m tools.dia16_tradeoffs ../round2
~~~
