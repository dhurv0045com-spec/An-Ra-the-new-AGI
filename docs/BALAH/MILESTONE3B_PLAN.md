# Milestone 3B | Let observations override experience

Retain the original experiment and move all main seeds ahead 50000.
Smoke uses 150000 offset. Fix the lifetime rule after 100 exposures as
before. On each new task use only the purchased labels and the four
old examples to compare two hypotheses. Either a common parent per output
explains both with 15% noise on new labels, or a new independent parent
explains the new labels with 0.5% noise. Assume uniform input parents.
Combine the evidence with 4 to 1 prior odds favoring the strategy chosen
by experience (recent means change). Use pooled or recent according to
the resulting decision. Compare with identical routing at 1 to 1 odds
and the original selector. Never update on test answers.

Require a positive paired 95% lower bound over original selection on
reversal, at most two points loss on matching fan-out, and a positive
lower bound over equal odds on matching fan-out for evidence the prior
adds value. Measure after three purchases. Retain one-purchase scores.
