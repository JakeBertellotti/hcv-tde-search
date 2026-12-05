# tdescore retrained with BTS + TNS labels (separate from the original model in /tmp/claude-0/train/results)

The labels come from BTS plus the public TNS table dated 2026-03-04 (5,488 TNS objects that have Fink alerts).
Of the 4,585 nuclear objects, 103 are TDEs. With all 38 features, 1,159 objects remain, 56 of them TDEs.
Training is the same as before: tdescore train_classifier, 10 iterations.

Cross-validated scores (threshold 0.5, probabilities averaged over the 10 iterations):

| | n | TDE | PR area | ROC | recall | precision |
|---|---|---|---|---|---|---|
| original model (BTS only) | 769 | 21 | 0.715 | 0.980 | 0.667 | 0.778 |
| new model, same 769 BTS objects | 769 | 21 | 0.880 | 0.992 | 0.810 | 0.850 |
| new model, TNS-only objects | 390 | 35 | 0.965 | 0.996 | 0.800 | 1.000 |
| new model, all | 1159 | 56 | 0.933 | 0.995 | 0.804 | 0.938 |

The fair comparison is the second row, on the same objects. The TNS-only subset is 9% TDEs against 2.7% in BTS, because TNS classifications favour TDEs. That inflates the "all" and TNS-only numbers.
