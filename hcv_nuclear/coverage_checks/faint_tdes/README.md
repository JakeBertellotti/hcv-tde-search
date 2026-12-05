# Coverage check: TDEs fainter than the Yao+2023 LF lower edge (separate from the main results)

- tde_yield.py and tde_yield_transfer.py here are copies of the main scripts. They add one option, TDE_LG_RANGE="lo,hi": peak luminosities are drawn uniformly in log L within that range, and the outputs are per 0.5-dex bin.
- runs/ holds the per-galaxy and per-source detection probabilities for log L = 39.3-42.3.
- faint_contribution.py weights each bin by the Yao+2023 eq. 16 LF, extended below 10^42.3 with its faint-end slope. It then subtracts the no-TDE floor (intrinsically variable flagged galaxies), measured in the faintest bin, 39.3. Output: faint_contribution.json.
- limits_with_faint.py is a copy of marginal_bound.py with the main mu scaled by (1 + faint excess). The CANDELS excess ratio is used for both CANDELS and the whole HCV. Output: limits_with_faint.json.

Excess over the main Z = 3.0 value (CANDELS): falling +33.4%, constant +22.8%, realistic +17.8%, extreme +10.8%.

95% limits, falling / constant / realistic / extreme:
- CANDELS: 1/2/3/14 -> 1/2/4/16
- whole HCV: 1/3/5/23 -> 1/3/6/25
