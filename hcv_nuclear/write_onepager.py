"""One-page brief of the CANDELS HCV TDE upper bound.
usage: python write_onepager.py proof_numbers.json worked_example.json OUT.tex whole_3x_final.json"""
import json, sys
N = json.load(open(sys.argv[1])); W = json.load(open(sys.argv[2])); out = sys.argv[3]
WH = json.load(open(sys.argv[4]))

import os as _os
MB = json.load(open(_os.path.join(_os.path.dirname(_os.path.abspath(sys.argv[1])), "marginal_bound.json")))
for _s in ["kochanek", "none", "karmen_full", "karmen_galaxy"]:
    N[f"q95_fixed_{_s}"] = N[f"q95_bound_{_s}"]
    N[f"q95_bound_{_s}"] = MB[f"candels_{_s}"]["adopted"]["q95"]
    N[f"q997_bound_{_s}"] = MB[f"candels_{_s}"]["adopted"]["q9973"]
    if "WH" in globals():
        WH[_s]["q95_fixed"] = WH[_s]["q95"]
        WH[_s]["q95"] = MB[f"whole_{_s}"]["adopted"]["q95"]
        WH[_s]["q9973"] = MB[f"whole_{_s}"]["adopted"]["q9973"]
if "WH" in globals():
    WH["sens_realistic_q95"] = MB["sens_realistic_q95"]
f = lambda x, d=3: f"{x:.{d}f}"
S = [("kochanek", "(i) Falling (Kochanek 2016)", f(W["K1"], 2)),
     ("none", "(ii) Constant rate", "1"),
     ("karmen_full", "(iii) Realistic (Karmen 2026)", f(W["D1_avg"] * W["M1_avg"] * W["K1"], 2)),
     ("karmen_galaxy", "(iv) Most extreme (Karmen 2026)", f(W["D1_avg"] * W["M1_avg"], 1))]
rows = "\n".join(f"{lab} & {k}$\\times$ & {f(N[f'occ_{s}'],2)} & {f(N[f'mu_{s}_p_hcv_z3.6'])} & {f(N[f'mu_bound_{s}'])} & \\textbf{{{N[f'q95_bound_{s}']}}} & {N[f'rateUL95_{s}']:.1f}$\\times$ \\\\" for s, lab, k in S)
tex = r"""\documentclass[10pt]{article}
\usepackage[margin=1.5cm,top=1.15cm,bottom=1.1cm]{geometry}
\usepackage{amsmath,booktabs,enumitem}
\setlength{\tabcolsep}{4pt}
\usepackage[hidelinks]{hyperref}
\setlist{nosep,leftmargin=1.2em}
\pagestyle{empty}
\setlength{\parskip}{3pt}\setlength{\parindent}{0pt}
\newcommand{\hd}[1]{\vspace{2pt}{\large\bfseries #1}\par\vspace{0pt}}
\begin{document}
{\LARGE\bfseries How many tidal disruption events can the Hubble Catalog of Variables contain?}\\[2pt]
{\large An upper limit from the five CANDELS fields}\hfill [Your name] · [Date]

\vspace{3pt}\hrule\vspace{4pt}
\textbf{Question.} Given the published TDE rate and the Hubble Catalog of Variables' (HCV; Bonanos et al.\ 2019) own
observations and selection rules, how many TDEs can the HCV have flagged as variable among the """ + f"{N['n_gal']:,}" + r"""
galaxy nuclei it monitored in CANDELS? (CANDELS because there every galaxy has a 3D-HST redshift and mass; Skelton et al.\ 2014.)

\textbf{Answer.} \emph{With 95\% confidence the HCV contains at most """ + str(N['q95_bound_karmen_full']) + r""" TDEs in these galaxies under realistic
assumptions, and at most """ + str(N['q95_bound_karmen_galaxy']) + r""" in the most extreme published scenario.} The expected number is
""" + f(N['mu_kochanek_p_hcv_z3.6'], 2) + r"""--""" + f(N['mu_karmen_full_p_hcv_z3.6'], 2) + r""" (realistic). Finding no secure TDE, as our search has not, is therefore expected.

\hd{Method}
For each galaxy $g$ (redshift $z_g$, mass $M_g$, observed over a window $W_g$ from 2 yr before its first epoch to its last):
\[
\mu=\sum_g c_g\,p_g,\qquad c_g=\frac{\Gamma_g W_g}{1+z_g},\qquad
\Gamma_g=3.2\times10^{-5}\,\mathrm{yr^{-1}}\Big(\frac{M_g}{10^{10}M_\odot}\Big)^{-0.41}P_\bullet(M_g)\,\epsilon(z_g)
\]
$\Gamma_g$ is the Yao et al.\ (2023) rate, $P_\bullet$ the chance the black hole is $10^5$--$10^8M_\odot$, $\epsilon(z)$ one of four
published redshift scenarios. $p_g$ is the fraction of 200 simulated TDEs (Yao luminosity function; temperature and timescales of
33 real TDEs) that, added to the galaxy's \emph{real} HST light curve, pass the HCV's own test: 3$\sigma$ robust-line cleaning, then
scatter well above same-field peers and $\chi^2_\nu>3$. TDEs occur independently, so the number flagged is exactly Poisson($\mu$);
the 95\% limit is the smallest $n$ with $P(N\le n)\ge0.95$.

\emph{Example} (HCV """ + str(W['MatchID']) + r""", $z=""" + f(W['z'], 2) + r"""$, $\log M=""" + f(W['lm'], 2) + r"""$):
$\Gamma=""" + f(W['Gam'] * 1e5, 2) + r"""\times10^{-5}$\,yr$^{-1}$, $W=""" + f(W['window_d'] / 365.25, 1) + r"""$\,yr $\Rightarrow c=""" + f(W['c'] * 1e4, 1) + r"""\times10^{-4}$.
A typical TDE would brighten the nucleus by """ + f(W['dm'], 2) + r""" mag ($""" + f(W['snr'], 0) + r"""\sigma$), yet $p=""" + f(W['p'], 3) + r"""$: """ + str(W['n_f814']) + r""" visits in
""" + f(W['window_d'] / 365.25, 0) + r""" yr usually miss the flare. Of """ + f(N['occ_none'], 2) + r""" TDEs occurring in all windows (constant rate), only """ + f(N['mu_none_p_hcv_z3.6'], 2) + r""" are flagged;
HCV's cleaning alone removes """ + f"{100*N['frac_flare_pts_removed']:.0f}" + r"""\% of flare points above 4$\sigma$.

\hd{Result}
\begin{center}\small
\begin{tabular}{lrrrrrr}
\toprule
Scenario & Rate at $z{=}1$ & Occurring & Flagged & $\mu^{\max}$ (rate fixed) & \textbf{95\% limit} & Rate limit$^\ast$ \\
\midrule
""" + rows + r"""
\bottomrule
\end{tabular}\\[1pt]
\footnotesize $^\ast$95\% upper limit on the TDE rate (multiple of Yao et al.) if no secure TDE is found: $2.996/\mu_{\rm recovered}$ (Gehrels 1986).
\end{center}

\vspace{-6pt}\hd{Why it is a valid upper bound}
\begin{enumerate}[label=\arabic*.]
\item \textbf{Exact statistics.} Poisson thinning is exact; Monte Carlo error is $\pm""" + f"{N['se_none_p_hcv_z3.6']:.4f}" + r"""$ on $\mu=""" + f(N['mu_none_p_hcv_z3.6'], 3) + r"""$ (""" + f"{100*N['se_none_p_hcv_z3.6']/N['mu_none_p_hcv_z3.6']:.1f}" + r"""\%).
\item \textbf{Our HCV test matches the real one.} Recomputed scatter and $\chi^2$ equal the catalogue values; run on the """ + str(MB['joint_recall_candels_all'][1]) + r"""
real HCV flags, our full rule recovers """ + f"{100*MB['joint_recall_candels_all'][0]/MB['joint_recall_candels_all'][1]:.0f}" + r"""\% (more false flags than HCV, so it is more permissive).
\item \textbf{Every uncertain choice raises $\mu$.} Looser threshold and $\div0.935$ (flag recall) $\div0.888$ (re-cleaning retention);
$\times1.05$ window (measured $+1.9\pm1.1\%$); $\times1.055$ reference wavelength; rate at its upper 68\% value
($\times1.25$); largest published evolution; for WFPC2 the largest tabulated aperture fraction (0.96); no-threshold light curves always flagged. Combined
$\times""" + f(W['cons_factor'], 3) + r"""$: e.g.\ constant rate $""" + f(W['mu_none_hcv3'], 3) + r"""\times""" + f(W['cons_factor'], 3) + r"""+""" + f(N['skip_allowance_none'], 3) + r"""=""" + f(N['mu_bound_none'], 3) + r"""$.
\item \textbf{Uncertainties integrated.} The 95\% limit averages over the rate's uncertainty ($3.2^{+0.8}_{-0.6}$) and over our rule's
recall per instrument and brightness (worst light curve per galaxy; effective """ + f(MB['r_eff_candels'], 2) + r""").
\item \textbf{Left out only things that lower $\mu$:} dust, HCV's image-shape and bad-visit rejection.
\end{enumerate}

\hd{Whole catalogue}
Outside CANDELS, each HCV source borrows redshift, mass and galaxy status from the 50 CANDELS sources closest in filter,
magnitude and concentration, then runs the same simulation on its own light curve (predicting each CANDELS field from the
other four recovers the truth to within 16\%, 0.97 overall). Over the """ + str(WH["n_fields"]) + r""" HCV fields with at most 3$\times$ the CANDELS
source density (excluding the Galactic bulge, M31, Magellanic Clouds and similar star fields), the expected number rises only
to """ + f(WH["none"]["central_total"], 2) + r""" (constant rate); the 95\% limits are """ + str(WH["kochanek"]["q95"]) + r""", """ + str(WH["none"]["q95"]) + r""", \textbf{""" + str(WH["karmen_full"]["q95"]) + r"""} (realistic) and """ + str(WH["karmen_galaxy"]["q95"]) + r""" for scenarios (i)--(iv).
All light curves, WFPC2 included, are simulated; the few without an HCV threshold count as always flagged.

\hd{Limits}
Covers TDEs above $10^{42.3}$\,erg\,s$^{-1}$ and black holes of $10^5$--$10^8M_\odot$. Assumes the real HCV pipeline is no more
sensitive than our corrected copy (checked on the real HCV flags; no known TDE to test on).

\vspace{3pt}\hrule\vspace{2pt}
{\scriptsize Bohlin 2016, AJ 152, 60 · Heyer et al.\ 2004, WFPC2 IHB v9.0 · Bonanos et al.\ 2019, A\&A 630, A92 · Gehrels 1986, ApJ 303, 336 · Karmen et al.\ 2026, arXiv:2602.04947 ·
Kochanek 2016, MNRAS 461, 371 · Skelton et al.\ 2014, ApJS 214, 24 · Whitmore et al.\ 2016, AJ 151, 134 · Yao et al.\ 2023, ApJL 955, L6}
\end{document}
"""
open(out, "w").write(tex)
