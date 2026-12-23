# Xavier 9 local qualification plan

Test whether fitting signs and channel scales on prior blocks improves polarity reversal and gradual drift over Xavier 7 calibration on identical weights. Report regressions on all controls. Secondary endpoint is exact live and cold decoded-state parity. No claims about new dynamics or sealed confirmation.

Train one 20M-scale core for 256 steps with seed 9013 data. Compare frozen, Xavier 7 and Xavier 9 every 64 frames on 512 frames per condition, seeds 9101 through 9104. Include initial predictions before calibration. These exploratory seeds remain development data after inspection.
