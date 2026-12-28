# DIA-15C and DIA-16B | Prior odds and unfamiliar probes

The first round held both proposals. On 128 late switches, last-only scored
333 and expected value scored 329. G02 rejected last-only across the full
mix. Retain both as controls. No retraining or pooling with that evidence.

Use 48 histories per block starting at 81001 + 100 times the zero-based
index in rare, recurring, stable, switch, switch_repeat, early, to_rare.
Keep the same three purchases and the frozen first two. Compare the original
filter, last-only, equal-group, entropy and value with three interventions.

* Tilt the late-switch component by three before observing reply three,
  keeping the original question. This tests willingness to change.
* Keep the equal posterior but estimate expected accuracy on 24 synthetic
  probes sampled without replacement from the 127 nonconstant complement
  classes, excluding all public prior and pool classes. Fixed seed 1602.
* Combine the tilt and the probe selector. Compare against original value,
  last-only and both individual revisions. Synthetic probes receive no
  labels. They may coincide with unknown held-out words by chance.

Require the tilt to beat equal and last-only on both switch blocks with
strictly positive paired 95% lower bounds. Require the combination to beat
value and last-only under the same rule and beat both individual revisions
on pooled late switches. Require no loss over two percentage points on
each of rare, recurring and stable versus equal for tilt or value for
combination. Report early and common-to-rare separately. Use 10,000 paired
history resamples as in the first round. Hold on any missed requirement.
