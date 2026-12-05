# Coverage check: CANDELS HCV sources with no CANDELS galaxy match (separate from the main results)

- runs/: unmodified tde_yield_transfer.py, leave-one-field-out per field (TR_FIELD_OUT), 100 MC, workdir /tmp/claude-0/yield.
  Unmatched = sources in runs/*_per_source.csv not in yield6_per_galaxy.csv: 15,162 (aegis 2065, cosmos 2309, goodsn 5436, goodss 4326, uds 1026).
- limits_with_unmatched.py: copy of marginal_bound.py (main folder read only). It adds:
  (a) the transfer yield of the unmatched sources, x1.05 window, x1.055 wavelength and x1/0.84 transfer, divided by the recall of each source's worst curve bin;
  (b) a worst-case allowance for the 267 unmatched sources with untestable curves (fewer than 30 peers): 267 x the largest per-source occurrence among unmatched sources x 1.05, with P_det = 1.
- limits_with_unmatched.json: the results.

95% (99.73%) limits, main -> with unmatched sources:

| | CANDELS | Whole HCV |
|---|---|---|
| falling | 1 (2) -> 1 (2) | 1 (2) -> 1 (3) |
| constant | 2 (3) -> 2 (4) | 3 (4) -> 3 (5) |
| realistic | 3 (5) -> 4 (7) | 5 (8) -> 6 (9) |
| extreme | 14 (20) -> 22 (29) | 23 (32) -> 30 (40) |

Allowance (b) is more than half of the added mu in every scenario: realistic 0.24 vs 0.21 simulated; extreme 2.75 vs 1.39.
