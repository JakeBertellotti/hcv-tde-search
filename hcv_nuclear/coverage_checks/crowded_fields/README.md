# Coverage check: crowded HCV fields beyond the 3x density cut (separate from the main results)

limits_crowded.py is a copy of marginal_bound.py; the main folder is read only. Everything is as in the main whole-HCV limit except the density cut.

The whole3 per-source simulations already cover all densities (43,321 of 43,357 sampled targets).

A. Transfer applied unchanged past the cut. Whole HCV, 95% (99.73%):

| cut | targets | falling | constant | realistic | extreme |
|---|---|---|---|---|---|
| 3x (main) | 2,468 | 1 (2) | 3 (4) | 5 (8) | 23 (32) |
| 10x | 6,747 | 2 (3) | 3 (6) | 8 (11) | 37 (49) |
| 30x | 16,707 | 3 (5) | 6 (9) | 14 (19) | 70 (92) |
| 100x | 34,883 | 5 (7) | 11 (16) | 28 (38) | 161 (211) |
| none | 43,357 | 6 (10) | 15 (21) | 36 (49) | 202 (265) |

This overcounts. The donors are matched only on magnitude and concentration, so the many stars in crowded fields are given CANDELS galaxy probabilities.

B. No cut, but every field beyond 3x is capped at area x rho_max galaxy nuclei, the galaxy_cap.py rule. Here rho_max = 188.5 per arcmin^2, the 99th percentile CANDELS density, and 70 fields are capped. Whole HCV, 95% (99.73%): falling 2 (4), constant 5 (8), realistic 12 (17), extreme 60 (79).

Caveat: both A and B assume the CANDELS detection efficiency holds in crowded fields. Blending lowers it, so B is an upper bound only under that assumption. It has not been tested.
