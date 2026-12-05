"""Generate the paper-style write-up of the CANDELS HCV TDE upper bound from proof_numbers.json.
usage: python write_paper.py proof_numbers.json OUT.tex worked_example.json whole_3x_final.json lofo.json"""
import json
import sys

N = json.load(open(sys.argv[1]))
out = sys.argv[2]
WX = json.load(open(sys.argv[3]))
WH = json.load(open(sys.argv[4]))
LO = json.load(open(sys.argv[5]))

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
S = {"kochanek": "(i) Falling rate",
     "none": "(ii) Constant rate",
     "karmen_full": "(iii) Realistic",
     "karmen_galaxy": "(iv) Most extreme"}
rows_main = "\n".join(
    f"{S[s]} & {f(N[f'occ_{s}'],2)} & {f(N[f'mu_{s}_p_hcv_z3.6'])} & {N[f'q95_central_{s}']} & "
    f"{f(N[f'mu_bound_{s}'],2)} & {N[f'q95_fixed_{s}']} & \\textbf{{{N[f'q95_bound_{s}']}}} & {N[f'q997_bound_{s}']} \\\\" for s in S)
rows_steps = "\n".join(
    f"{S[s]} & {f(N[f'occ_{s}'],2)} & {f(N[f'mu_{s}_p_any_2pt_4sig'])} & {f(N[f'mu_{s}_p_hcv_z3.6'])} & {f(N[f'mu_{s}_p_found_z3.6'])} \\\\" for s in S)
_unused_rows_bound = "\n".join(
    f"{S[s]} & {f(N[f'mu_cons_{s}'])} & {f(N[f'skip_allowance_{s}'])} & {f(N[f'mu_bound_{s}'])} \\\\" for s in S)
rows_rate = "\n".join(f"{S[s]} & {f(N[f'mu_{s}_p_found_z3.6'])} & {N[f'rateUL95_{s}']:.1f} \\\\" for s in S)
rows_Z = "\n".join(
    f"{S[s]} & {f(N[f'mu_{s}_p_hcv_z3.0'])} & {f(N[f'mu_{s}_p_hcv_z3.6'])} & {f(N[f'mu_{s}_p_hcv_z5.0'])} \\\\" for s in S)
q_ext, q_real, q_none = N['q95_bound_karmen_galaxy'], N['q95_bound_karmen_full'], N['q95_bound_none']
def e(x, d=2):
    m, k = f"{x:.{d}e}".split("e")
    return m + r"\times10^{" + str(int(k)) + "}"
W = WX
PO = W["pois"]
from math import exp, factorial
def pterms(mu, n):
    return " + ".join(f"{exp(-mu) * mu ** k / factorial(k):.3f}" for k in range(n + 1))
rows_whole = "\n".join(
    f"{S[k]} & {f(WH[k]['central_total'])} & {f(N[f'mu_{k}_p_hcv_z3.6'])} & {f(WH[k]["candels_bound"],2)} + {f(WH[k]["bound_sim"],2)} + {f(WH[k]["skip_allow"],2)} = {f(WH[k]['bound_total'],2)} & \\textbf{{{WH[k]['q95']}}} & {WH[k]['q9973']} \\\\" for k in S)
lofo_rows = " & ".join(f"{LO[k]['pred']/LO[k]['true']:.2f}" for k in ["aegis", "cosmos", "goodsn", "goodss", "uds", "all"])
def _pline(lab, key):
    mu, n = PO[key]["mu"], PO[key]["n"]
    lo = (r"P(N\le" + str(n - 1) + ")=" + f(PO[key]["P_le_nm1"], 3) + r",\ ") if n > 0 else ""
    mid = (pterms(mu, n) + "=") if 1 <= n <= 3 else ""
    return (r"\text{(" + lab + r")}\ \mu^{\max}=" + f(mu, 3) + r":&\quad " + lo + r"\\ &\quad P(N\le" + str(n) + ")=" + mid
            + f(PO[key]["P_le_n"], 3) + r"\ \Rightarrow\ N\le" + str(n))
pois_block = "\\\\\n".join(_pline(l, k) for l, k in [("i", "kochanek"), ("ii", "none"), ("iii", "karmen_full"), ("iv", "karmen_galaxy")])
pct = f"{100 * N['mu_none_p_hcv_z3.6'] / N['occ_none']:.0f}"
cut = f"{100 * N['frac_flare_pts_removed']:.0f}"

tex = r"""\documentclass[11pt]{article}
\usepackage[margin=2.3cm]{geometry}
\usepackage{amsmath,amssymb,booktabs,enumitem}
\usepackage[hidelinks]{hyperref}
\usepackage[font=small]{caption}
\setlength{\tabcolsep}{4pt}
\title{How many tidal disruption events can the Hubble Catalog of Variables contain?\\[2pt]
\large An upper limit from the five CANDELS fields}
\date{}
\begin{document}
\maketitle

\begin{abstract}
We calculate how many tidal disruption events (TDEs) the Hubble Catalog of Variables (HCV; Bonanos et al.\ 2019)
should have flagged as variable in the nuclei of the """ + f"{N['n_gal']:,}" + r""" galaxies it monitored in the five CANDELS
fields. For every galaxy we combine the published TDE rate (Yao et al.\ 2023) with the time Hubble observed it, inject
simulated TDEs into its real HCV light curve, and apply the HCV's own variability test. Depending on how the TDE rate
evolves with redshift, the expected number of TDEs flagged by the HCV is """ + f(N['mu_kochanek_p_hcv_z3.6'], 2) + r"""--""" + f(N['mu_karmen_galaxy_p_hcv_z3.6'], 2) + r""".
Using conservative choices throughout, we find that \textbf{with 95\% confidence the HCV contains at most """ + str(q_real) + r""" TDEs in
these galaxies under realistic assumptions, and at most """ + str(q_ext) + r""" even in the most extreme published scenario.} Only about
""" + pct + r"""\% of the TDEs that occur while Hubble is watching are flagged, partly because the HCV's outlier-rejection step
removes """ + cut + r"""\% of the bright flare measurements. A search that finds no secure TDE limits the TDE rate to below
""" + f"{N['rateUL95_karmen_full']:.0f}" + r"""$\times$ the local value (realistic case) and below """ + f"{N['rateUL95_karmen_galaxy']:.1f}" + r"""$\times$ in the most extreme case.
Extending the calculation to the whole extragalactic HCV (""" + str(WH["n_fields"]) + r""" fields with no more than three times the
CANDELS source density), by borrowing redshifts and masses from matched CANDELS sources, raises the expected number only to
""" + f(WH["none"]["central_total"], 2) + r""" (constant rate); the 95\% limits become """ + str(WH["karmen_full"]["q95"]) + r""" (realistic) and """ + str(WH["karmen_galaxy"]["q95"]) + r""" (most extreme).
\end{abstract}

\section{Introduction}
The HCV is a catalogue of variable sources built from repeated Hubble observations in the Hubble Source Catalog.
Because many Hubble deep fields were imaged repeatedly over years, the HCV in principle records nuclear transients in
distant galaxies, including TDEs. Before searching it for TDEs, one must know how many to expect: if the expected
number is far below one, a null result is unsurprising; if it is large, a null result constrains the TDE rate.

This paper answers one question: \emph{given the published TDE rate and the HCV's own observations and selection rules,
what is the largest number of TDEs the HCV can contain among the galaxies in the five CANDELS fields?} We restrict to
CANDELS because only there do all monitored galaxies have redshifts and stellar masses (3D-HST; Skelton et al.\ 2014).

\section{Data}
\paragraph{HCV light curves.} We downloaded every HCV-tested light curve (variable or not) from the MAST
\texttt{hsc/v3} \texttt{hcvsummary} and \texttt{hcv} services in the five CANDELS fields: 43,249 sources, 103,056
source--filter light curves and 1,081,598 measurements. Each measurement has a time, magnitude (\texttt{CorrMag}) and
error (\texttt{MagErr}). The magnitudes are measured in a small aperture (\texttt{MagAper2}, radius $0.15''$ for ACS and
WFC3/UVIS, $0.45''$ for WFC3/IR, $0.30''$ for WFPC2) and are not aperture-corrected (Whitmore et al.\ 2016).

\paragraph{Galaxies.} We matched HCV sources to the 3D-HST v4.1.5 catalogues (Skelton et al.\ 2014). After removing a
small systematic position offset in each field (largest in GOODS-S: $0.30''$), a source counts as a \emph{monitored
galaxy nucleus} if it lies within $0.3''$ of a 3D-HST galaxy with reliable photometry (\texttt{use\_phot}$=1$),
$0.05<z<4$, and at least one usable light curve (at least 5 measurements, in a filter with a published calibration).
This gives """ + f"{N['n_gal']:,}" + r""" galaxies, with a median of """ + f"{N['median_epochs']:.0f}" + r""" epochs over a median
""" + f"{N['median_window_d']/365.25:.1f}" + r""" years.

\paragraph{Filter calibration.} Pivot wavelengths and the fraction of a point source's light inside the HCV aperture
come from Bohlin (2016) for ACS, the WFC3 Instrument Handbook for WFC3, and the WFPC2 Instrument Handbook (v9.0,
Tables 6.1 and 6.7) for WFPC2. The WFPC2 table gives the enclosed fraction only at $0.2''$ and $0.5''$, not at the HCV
radius of $0.30''$, so we use its largest value at $0.5''$ over both chip types and all tabulated filters (0.96). The
fraction can only grow with radius, so this overstates the TDE light in the aperture. Because HCV cleaning clips the
brightest points, more light does not raise the detection probability for every galaxy, so we checked the total directly: on
all 2,136 sampled sources with WFPC2 light curves, 0.96 gives 2.2--5.4\% more flagged TDEs than 0.80
(a linear interpolation to $0.30''$) in every scenario.

\section{Method}

\subsection{Expected number of flagged TDEs}
For each galaxy $g$, TDEs occur at random at a rate $\Gamma_g$ per year in the galaxy's rest frame. Hubble watched
galaxy $g$ over an observer-frame window of $W_g$ days, from 2 years before its first epoch (so that TDEs which
peaked before the first observation but were still bright are included) to its last epoch. The number of TDEs that
peak in this window is, on average,
\begin{equation}
c_g=\frac{\Gamma_g\,W_g}{365.25\,(1+z_g)},\label{eq:cg}
\end{equation}
where the factor $1+z_g$ converts observed time into the galaxy's own time. Let $p_g$ be the probability that a TDE
peaking at a random time in the window is flagged by the HCV. The total expected number of flagged TDEs is then
\begin{equation}
\mu=\sum_{g} c_g\,p_g.\label{eq:mu}
\end{equation}
Because TDEs occur independently, the actual number $N$ follows a Poisson distribution with mean $\mu$. This is the
standard result that randomly selecting events from a Poisson process (here: keeping only the flagged ones) leaves a
Poisson process. An \textbf{upper limit} on $N$ at 95\% confidence is then the smallest $n$ with
\begin{equation}
P(N\le n)=\sum_{k=0}^{n}\frac{e^{-\mu}\mu^k}{k!}\ \ge\ 0.95.\label{eq:pois}
\end{equation}

\paragraph{Worked example: one galaxy.} Take HCV source """ + str(W["MatchID"]) + r""" in GOODS, a typical contributing galaxy at
$z_g=""" + f(W["z"], 3) + r"""$ with $\log_{10}(M_g/M_\odot)=""" + f(W["lm"], 2) + r"""$, observed at """ + str(W["n_epochs"]) + r""" epochs.
\begin{align*}
\text{Black hole mass (Yao eq.\ 5):}\quad &\log M_\bullet = 7.25+1.73\,(""" + f(W["lm"], 2) + r"""-\log_{10}3\times10^{10}) = """ + f(W["mu_bh"], 2) + r"""\\
\text{In the range }10^5\text{--}10^8M_\odot:\quad &P_\bullet = \Phi\!\left(\tfrac{8-""" + f(W["mu_bh"], 2) + r"""}{0.17}\right)-\Phi\!\left(\tfrac{5-""" + f(W["mu_bh"], 2) + r"""}{0.17}\right) = """ + f(W["Pb"], 3) + r"""\\
\text{Rate (eq.\ \ref{eq:rate}, }\epsilon=1):\quad &\Gamma_g = 3.2\times10^{-5}\times10^{-0.41\,(""" + f(W["lm"], 2) + r"""-10)}\times""" + f(W["Pb"], 3) + r""" = """ + e(W["Gam"]) + r"""\ \mathrm{yr^{-1}}\\
\text{Window:}\quad &W_g = """ + f(W["window_d"], 0) + r"""\ \mathrm{d} = """ + f(W["window_d"] / 365.25, 2) + r"""\ \mathrm{yr}\\
\text{Eq.\ (\ref{eq:cg}):}\quad &c_g = """ + e(W["Gam"]) + r"""\times\frac{""" + f(W["window_d"] / 365.25, 2) + r"""}{1+""" + f(W["z"], 3) + r"""} = """ + e(W["c"]) + r"""\ \text{TDEs}\\
\text{Simulations (Sec.\ 3.4):}\quad &p_g = """ + f(W["p"], 3) + r"""\quad(\text{flagged in } """ + str(round(W["p"] * 200)) + r""" \text{ of } 200)\\
\text{Contribution to }\mu:\quad &c_g\,p_g = """ + e(W["cp"]) + r"""
\end{align*}
Summing such contributions over all """ + f"{N['n_gal']:,}" + r""" galaxies gives $\mu$. The typical galaxy therefore contributes only
$\sim10^{-5}$ TDEs; the total is small because each galaxy has a rate of order $10^{-5}$ per year and was watched for
of order 10 years.

\subsection{TDE rate per galaxy}
We use the rate measured by Yao et al.\ (2023, their eq.\ 21),
\begin{equation}
\Gamma_g=3.2^{+0.8}_{-0.6}\times10^{-5}\,\mathrm{yr}^{-1}\left(\frac{M_g}{10^{10}M_\odot}\right)^{-0.41}P_\bullet(M_g)\,\epsilon(z_g).
\label{eq:rate}
\end{equation}
Here $P_\bullet$ is the probability that the galaxy's black hole lies between $10^5$ and $10^8\,M_\odot$, the mass
range in which stars are disrupted visibly (Karmen et al.\ 2026, eq.\ 6). We compute it from the black-hole--galaxy
mass relation of Yao et al.\ (eq.\ 5, scatter 0.17\,dex). The factor $\epsilon(z)$ describes how the rate per galaxy
changes with redshift, for which we take four published scenarios:
\begin{enumerate}[label=(\roman*)]
\item the rate falls as $(1+z)^{-2.32}$, a factor 5 by $z=1$, following the decline of the black hole mass function
(Kochanek 2016, \S3.4);
\item no evolution, $\epsilon=1$;
\item Karmen et al.'s galaxy-evolution factors (denser nuclei and more mergers at high $z$; their eqs.\ 13, 17, 20)
combined with the decline in (i): ``realistic'';
\item Karmen et al.'s galaxy factors alone, with no decline: ``most extreme''.
\end{enumerate}
Explicitly, the galaxy factors are $D(z)=(1+z)^{0.9\alpha}$ with $\alpha$ between 1 and 2 (denser nuclei) and
$M(z)=[1+(E-1)f_p(z)]/[1+(E-1)f_p(0)]$ with $E$ between 10 and 100 (merger enhancement), where
$f_p(z)=0.056\,(1+z)^{5.910}e^{-1.814(1+z)}$ is the close-pair fraction. At $z=1$:
\begin{align*}
f_p(0)&=0.056\,e^{-1.814}=""" + f(W["fp0"], 4) + r""",\qquad f_p(1)=0.056\times2^{5.910}\,e^{-3.628}=""" + f(W["fp1"], 4) + r""",\\
(1+z)^{-2.32}&=2^{-2.32}=""" + f(W["K1"], 3) + r"""\quad\text{(scenario i: 5 times fewer TDEs)},\\
\langle D\rangle\langle M\rangle&=""" + f(W["D1_avg"], 2) + r"""\times""" + f(W["M1_avg"], 2) + r"""=""" + f(W["D1_avg"] * W["M1_avg"], 2) + r"""\quad\text{(scenario iv, averaged over }\alpha, E),\\
D\,M\big|_{\alpha=2,E=100}&=2^{1.8}\times\frac{1+99\times""" + f(W["fp1"], 4) + r"""}{1+99\times""" + f(W["fp0"], 4) + r"""}=""" + f(W["D1_max"], 2) + r"""\times""" + f(W["M1_max"], 2) + r"""=""" + f(W["D1_max"] * W["M1_max"], 1) + r"""\quad\text{(largest)},\\
\text{scenario iii}&=""" + f(W["D1_avg"] * W["M1_avg"], 2) + r"""\times""" + f(W["K1"], 3) + r"""=""" + f(W["D1_avg"] * W["M1_avg"] * W["K1"], 2) + r""".
\end{align*}
So at $z=1$ the four scenarios multiply the local rate by """ + f(W["K1"], 2) + r""", 1, """ + f(W["D1_avg"] * W["M1_avg"] * W["K1"], 2) + r""" and """ + f(W["D1_avg"] * W["M1_avg"], 1) + r""".

\subsection{Simulated TDEs}
Each simulated TDE has a peak $g$-band luminosity drawn from the luminosity function of Yao et al.\ (eq.\ 16) between
$10^{42.3}$ and $10^{44.7}$\,erg\,s$^{-1}$. Its temperature and rise and decline times are taken together from one of
the 33 TDEs measured by Yao et al.\ (Table 4). The light curve rises as a Gaussian and declines exponentially (the form
used by Karmen et al., eq.\ 4), with a blackbody spectrum. We shift it to the galaxy's redshift, compute the flux in
each Hubble filter (zero below the Lyman limit), multiply by the fraction of light in the HCV aperture, and add it to
the galaxy's real measured magnitudes at the real observation times. The errors are scaled down in proportion as the
source brightens:
\begin{gather}
F_\nu=\eta_f\,\frac{(1+z)\,L_\nu(\lambda_f/(1+z))}{4\pi d_L^2},\qquad
L_\nu(\lambda)=\frac{L_g\,\lambda_g}{c}\,\frac{B_\nu(\lambda,T)}{B_\nu(\lambda_g,T)},\nonumber\\
m'=-2.5\log_{10}\!\left(10^{-0.4m}+\frac{F_\nu}{3631\,\mathrm{Jy}}\right),\label{eq:flux}
\end{gather}
with $\lambda_g=4770$\,\AA, $\eta_f$ the fraction of a point source's light in the aperture, and $d_L$ from the
Planck 2018 cosmology.

\paragraph{Worked example: TDE flux.} For the galaxy above in ACS/F814W (pivot """ + f(W["lam_rest"] * (1 + W["z"]), 0) + r"""\,\AA), a TDE at the
break of the luminosity function, $L_g=1.36\times10^{43}$\,erg\,s$^{-1}$, with the median Yao et al.\ temperature
$T=""" + f"{W['T']:,.0f}" + r"""$\,K:
\begin{align*}
\lambda_{\rm rest}&=""" + f(W["lam_rest"] * (1 + W["z"]), 0) + r"""/(1+""" + f(W["z"], 3) + r""")=""" + f(W["lam_rest"], 0) + r"""\,\text{\AA},\qquad
\frac{B_\nu(\lambda_{\rm rest},T)}{B_\nu(4770\,\text{\AA},T)}=""" + f(W["bb_ratio"], 3) + r""",\qquad d_L=""" + f"{W['dl_Mpc']:,.0f}" + r"""\ \mathrm{Mpc},\\
F_\nu&=\frac{1.36\times10^{43}\times4770\times10^{-8}}{c}\times""" + f(W["bb_ratio"], 3) + r"""\times\frac{1+""" + f(W["z"], 3) + r"""}{4\pi d_L^2}\\
&=""" + e(W["fnu"]) + r"""\ \mathrm{erg\,s^{-1}cm^{-2}Hz^{-1}}\ \Rightarrow\ m_{\rm AB}=""" + f(W["m_tde"], 2) + r""",\\
\text{in the aperture: }&""" + f(W["m_tde"], 2) + r"""-2.5\log_{10}""" + f(W["ee"], 2) + r"""=""" + f(W["m_ap"], 2) + r""";\quad\text{host in aperture }m=""" + f(W["host"], 2) + r"""\pm""" + f(W["err"], 3) + r""",\\
m'&=""" + f(W["host"], 2) + r"""-2.5\log_{10}(1+10^{-0.4(""" + f(W["m_ap"], 2) + r"""-""" + f(W["host"], 2) + r""")})=""" + f(W["m_tot"], 2) + r""",
\end{align*}
i.e.\ the nucleus brightens by """ + f(W["dm"], 2) + r""" mag, about """ + f(W["snr"], 0) + r"""$\sigma$ at peak. Such a TDE is easily detected \emph{if}
Hubble observes near the peak; the low $p_g=""" + f(W["p"], 3) + r"""$ above comes mainly from timing: """ + str(W["n_f814"]) + r""" F814W epochs spread
over """ + f(W["window_d"] / 365.25, 0) + r""" years usually miss a flare lasting a few months, or catch it in only one measurement,
which the cleaning step then removes.

\subsection{Applying the HCV's own selection}
The HCV flags a light curve in two steps (Bonanos et al.\ 2019, \S\S3.2 and 4), which we apply to each simulated light
curve.
\begin{enumerate}
\item \textbf{Cleaning.} Fit a robust straight line to the light curve and discard points more than $3\sigma$ from it.
For a short flare this step can remove the flare itself.
\item \textbf{Variability test.} Measure the scatter (median absolute deviation) of the remaining points. Flag the light
curve if its scatter is unusually large compared with non-variable sources of similar brightness in the same field and
filter, \emph{and} its reduced $\chi^2$ exceeds 3.
\end{enumerate}
For step 2 we measure ``unusually large'' as more than $Z$ robust standard deviations above the typical scatter. With
$Z=3.6$ our version reproduces 90.8\% of the 882 light curves the HCV actually flags in these fields, with few false
flags; $Z=3.0$ reproduces 93.5\%. We also checked that recomputing the scatter and $\chi^2$ from the downloaded light
curves gives the catalogue values exactly.

A TDE counts as \emph{flagged by the HCV} if any of its galaxy's light curves is flagged. We estimate $p_g$ from
200 simulated TDEs per galaxy, which makes the random error on $\mu$ below 0.3\%.

\section{Results}

\subsection{Expected numbers}
Table~\ref{tab:steps} follows the TDEs through each stage. About """ + f(N['occ_none'], 1) + r""" TDEs should have peaked in
these galaxies while Hubble was watching (no evolution); only """ + f(N['mu_none_p_any_2pt_4sig'], 2) + r""" were bright enough to
appear in at least two measurements at $4\sigma$, and """ + f(N['mu_none_p_hcv_z3.6'], 2) + r""" are expected to be flagged by the HCV.

\begin{table}[h]\centering\small
\begin{tabular}{lrrrr}
\toprule
Scenario & Occurring & Visible$^a$ & Flagged by HCV & Recovered$^b$ \\
\midrule
""" + rows_steps + r"""
\bottomrule
\end{tabular}
\caption{Expected numbers of TDEs at each stage (central assumptions). $^a$At least 2 measurements at $4\sigma$. $^b$Flagged, plus two
measurements at $4\sigma$ and includes the 80\% recovery of our image-level search, measured by injection.}\label{tab:steps}
\end{table}

\subsection{Conservative upper limit}\label{sec:bound}
To make the limit robust we choose, at every step where a choice is uncertain, the option that gives \emph{more}
TDEs:
\begin{itemize}
\item the looser variability threshold $Z=3.0$, then divide by its recovery of real HCV flags (0.935) and by the
fraction of real flags that survive our re-cleaning (0.888), so our version of the HCV cannot be less sensitive
than the real one (the final limits below replace these two averages by a recall measured per instrument and brightness);
\item the largest published galaxy-evolution factors (Karmen et al.\ $\alpha=2$, $E=100$), which give the most TDEs;
\item the upper end of the measured rate, $4.0\times10^{-5}$ instead of $3.2\times10^{-5}$ (the final limits below integrate over the rate instead);
\item $\times1.05$ for TDEs peaking more than 2 years before the first epoch (measured effect: $+1.9\pm1.1\%$);
\item $\times1.055$ for the uncertainty in the reference wavelength of the $g$-band luminosity (largest effect over
the 33 Yao et al.\ temperatures);
\item for WFPC2, the largest tabulated enclosed fraction (0.96 at $0.5''$) instead of the smaller value at the HCV radius;
\item for the """ + str(N["n_curves_skipped"]) + r""" light curves (""" + str(N["n_gal_skipped"]) + r""" galaxies) that have too few comparison sources at their
brightness (fewer than 30 in their field and filter) for an HCV threshold to be computed, we count every TDE in their
window as flagged.
\end{itemize}
The choices we kept are also conservative: no dust, no modelling of the HCV's extra rejection of points with unusual
image shapes, and errors that shrink as the source brightens. All of these would lower the numbers further.

Multiplying the correction factors together:
\begin{equation*}
\frac{1}{0.935}\times\frac{1}{0.888}\times1.05\times1.055\times\frac{4.0}{3.2}
=1.069\times1.126\times1.05\times1.055\times1.25=""" + f(W["cons_factor"], 3) + r""".
\end{equation*}
For example, with no evolution (scenario ii) the $Z=3.0$ expected number is """ + f(W["mu_none_hcv3"], 3) + r""", so
\begin{equation*}
\mu^{\max}=""" + f(W["mu_none_hcv3"], 3) + r"""\times""" + f(W["cons_factor"], 3) + r"""+\underbrace{""" + f(N["skip_allowance_none"], 3) + r"""}_{\rm no\ threshold}=""" + f(N["mu_bound_none"], 3) + r""".
\end{equation*}
(For scenarios iii and iv the $Z=3.0$ number is also recomputed with $\alpha=2$, $E=100$ before multiplying.)

\paragraph{From expected number to limit (rate fixed).} Applying eq.~(\ref{eq:pois}) to each $\mu^{\max}$:
\begin{align*}
""" + pois_block + r"""
\end{align*}

\paragraph{Final limits: rate and recall uncertainty.} The calculation above has two weaknesses. It fixes the rate at its
upper 68\% value and then quotes a 95\% Poisson limit, which mixes two confidence levels; and it corrects for our copy of
the HCV rule with one average recall, although the recall depends on brightness. The final limits remove both.

\emph{Recall per instrument and brightness.} We ran our complete detection step (re-cleaning, scatter test at $Z=3.0$,
$\chi^2>3$) on every light curve the HCV actually flagged, with nothing injected. In CANDELS it recovers
""" + f"{MB['joint_recall_candels_all'][0]}/{MB['joint_recall_candels_all'][1]}" + r""" real flags (""" + f"{MB['joint_recall_candels_nuclei'][0]}/{MB['joint_recall_candels_nuclei'][1]}" + r""" in galaxy nuclei),
consistent with $0.935\times0.888=0.830$, but only """ + f(MB['recall_bins']['candels']['ACS|25-26'][0]/MB['recall_bins']['candels']['ACS|25-26'][1], 2) + r""" for ACS light curves of magnitude 25--26, where most of the
expected TDEs are. Each galaxy is therefore divided by the recall of its worst simulated light curve (instrument and
magnitude bin: $<20$, 20--22, then 1\,mag wide to $>26$; bins with fewer than 20 flags take the instrument's lowest well-measured value; WFPC2 uses all
""" + str(MB['wfpc2_pool'][1]) + r""" WFPC2 flags in our data, """ + f(MB['wfpc2_pool'][0]/MB['wfpc2_pool'][1], 2) + r"""). The effective recall is """ + f(MB['r_eff_candels'], 2) + r""" in CANDELS and
""" + f(MB['r_eff_whole'], 2) + r""" in the rest of the catalogue, against 0.83 before. Each bin's recall is drawn from its binomial uncertainty
(Beta$(k+\tfrac12,n-k+\tfrac12)$).

\emph{Rate.} Instead of fixing $\Gamma_0=4.0\times10^{-5}$, we average the Poisson probability over Yao et al.'s
$3.2^{+0.8}_{-0.6}\times10^{-5}$, taken as a two-sided Gaussian (and, as a check, a log-normal; we keep the larger limit):
\begin{equation*}
P(N\le n)=\int \mathrm{Pois}\big(N\le n;\,\mu(\Gamma_0,r)\big)\,p(\Gamma_0)\,p(r)\,d\Gamma_0\,dr .
\end{equation*}
The 95\% limit is the smallest $n$ with this at least 0.95. Yao et al.\ quote no uncertainty on the mass slope $-0.41$, so it
is held fixed. All other conservative choices above are kept.

Table~\ref{tab:main} gives the result. The final 95\% column is the main result of this paper.

\begin{table}[h]\centering\small
\begin{tabular}{lrrrrrrr}
\toprule
& \multicolumn{3}{c}{Central assumptions} & \multicolumn{2}{c}{Rate fixed} & \multicolumn{2}{c}{Final} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}
Scenario & Occurring & Flagged & 95\% & $\mu^{\max}$ & 95\% & \textbf{95\%} & 99.73\% \\
\midrule
""" + rows_main + r"""
\bottomrule
\end{tabular}
\caption{\textbf{Main result.} Expected number of TDEs flagged by the HCV among the """ + f"{N['n_gal']:,}" + r""" CANDELS
galaxies (\emph{Flagged}), and the largest number consistent with it at 95\% and 99.73\% confidence (smallest $n$ with $P(N\le n)$ at least that value). \emph{Rate fixed}: conservative bound with $\Gamma_0=4.0\times10^{-5}$ and average recall. \emph{Final}: rate and per-bin recall integrated over (Section~\ref{sec:bound}). Scenarios as in Section 3.2.}\label{tab:main}
\end{table}

The sensitivity to the threshold $Z$ is in Table~\ref{tab:Z}.



\begin{table}[h]\centering\small
\begin{tabular}{lrrr}
\toprule
Scenario & $Z=3.0$ & $Z=3.6$ & $Z=5.0$ \\
\midrule
""" + rows_Z + r"""
\bottomrule
\end{tabular}
\caption{Expected number flagged by the HCV for three values of the variability threshold $Z$.}\label{tab:Z}
\end{table}

\subsection{Limit on the TDE rate}
If our search of the HCV finds no secure TDE, the 95\% Poisson upper limit on the number of events is 2.996
(Gehrels 1986). The rate normalisation must then be below $2.996/\mu_{\rm recovered}$ times the Yao et al.\ value
(Table~\ref{tab:rate}). For example, in the realistic scenario (iii)
$2.996/""" + f(N["mu_karmen_full_p_found_z3.6"], 3) + r"""=""" + f(N["rateUL95_karmen_full"], 1) + r"""$, and in the most extreme (iv)
$2.996/""" + f(N["mu_karmen_galaxy_p_found_z3.6"], 3) + r"""=""" + f(N["rateUL95_karmen_galaxy"], 2) + r"""$. If one secure TDE were found, the 90\% interval on the expected number would be 0.11--4.36
(Feldman \& Cousins 1998).

\begin{table}[h]\centering\small
\begin{tabular}{lrr}
\toprule
Scenario & Expected recovered & 95\% upper limit on rate ($\times$ Yao et al.) \\
\midrule
""" + rows_rate + r"""
\bottomrule
\end{tabular}
\caption{Rate limits from a null result.}\label{tab:rate}
\end{table}


\section{Extension to the whole catalogue}\label{sec:whole}
\paragraph{The problem.} Outside CANDELS, HCV sources have no redshift or stellar mass, and we do not know which of them are
galaxy nuclei. The HCV contains 3,679,859 sources and 6,317,101 source--filter light curves (MAST \texttt{hcvsummary}).

\paragraph{Method: borrowing from CANDELS.} Everything in Section 3 except $z_g$ and $M_g$ is available for every HCV light
curve: its epochs, magnitudes, errors and HCV group. For each source we take the light curve with the most points and find
the 50 CANDELS sources tested by the HCV in the nearest-wavelength filter that are closest in mean magnitude and
concentration index (\texttt{CI}, a measure of how point-like a source is). Each of the 200 simulated TDEs draws one of these
50 at random and takes its redshift, its mass, and whether it is a monitored galaxy at all (a star or an off-nuclear source
contributes zero). The TDE is then injected into the target's \emph{own} light curve and tested with the HCV rule for the
target's own field. The contribution of source $i$ is
\begin{equation}
c_ip_i=\frac{W_i}{365.25}\,\Big\langle \mathbb{1}_{\rm gal}\,\frac{\Gamma(M)\,\epsilon(z)}{1+z}\,\delta_i\Big\rangle_{\rm draws}.
\end{equation}

\paragraph{Test on CANDELS.} We predicted each CANDELS field using only the other four as donors and compared with the
direct calculation of Section 4 (expected number flagged, constant rate):
\begin{center}\small
\begin{tabular}{lcccccc}
\toprule
Field & AEGIS & COSMOS & GOODS-N & GOODS-S & UDS & All \\
\midrule
Predicted $\div$ true & """ + lofo_rows + r""" \\
\bottomrule
\end{tabular}
\end{center}
Every field is recovered to within 16\%; the bound below divides by the worst case, $0.84$.

\paragraph{Sampling.} Running every source is unnecessary. We drew 40,357 of the 3,517,922 non-CANDELS sources with
broad-band light curves, with probability proportional to a cheap estimate of their contribution, and 3,000 of the
118,688 sources seen only in other filters uniformly. Each sampled source is weighted by one over its probability of
being drawn (the Horvitz--Thompson estimator), which makes the sum unbiased; its sampling error is quoted below.

\paragraph{More filters.} Narrow and medium bands (ACS F502N, F550M, F658N, F660N; WFC3 F467M, F502N, F656N, F658N,
F139M, F153M) and WFC3/F225W were calibrated from Bohlin (2016, Tables 5 and 8) and the WFC3 Instrument Handbook
(Tables 6.2, 6.8, 7.2, 7.6) exactly as before, and simulated. WFPC2 (ten filters, F300W--F814W) uses the WFPC2
Instrument Handbook as in Section 2, so every light curve with a computable HCV threshold is now simulated.

\paragraph{Crowded stellar fields.} Most HCV sources lie in a few fields aimed at dense stellar populations: the Galactic
bulge, M31, the Magellanic Clouds, $\omega$\,Cen and nearby spiral galaxies. There the HCV finds 1,000--10,700 sources per
square arcminute, against 62--87 in the CANDELS fields (counting sources over occupied $10''\times10''$ cells). In such fields
almost every faint source is a star, but the borrowed CANDELS statistics would treat many of them as galaxies. We therefore
restrict the extension to fields with at most three times the highest CANDELS density (261 sources per square arcminute):
""" + str(WH["n_fields"]) + r""" fields with """ + f"{WH['n_sources_noncandels']:,}" + r""" sources besides CANDELS. The realistic 95\% limit is """ + ", ".join(f"{v} ({k}$\\times$)" for k, v in WH["sens_realistic_q95"].items()) + r""" for density cuts from 1.5 to 10 times CANDELS.

\paragraph{Result.} Table~\ref{tab:whole} adds the rest of the extragalactic HCV to CANDELS. The conservative bound
applies the same factors as Section 4.2 (""" + f(W["cons_factor"], 3) + r"""), times $1/0.84$ for the transfer. As in CANDELS, light curves with no computable HCV threshold
(""" + str(WH["n_skip_curves_sample"]) + r""" in the sample) are counted as always flagged, at the upper rate and with the transfer factor.

\begin{table}[h]\centering\small
\begin{tabular}{lrrrrr}
\toprule
Scenario & Flagged & CANDELS part & Rate fixed: CANDELS + other + no thr. & \textbf{95\%} & 99.73\% \\
\midrule
""" + rows_whole + r"""
\bottomrule
\end{tabular}
\caption{Whole extragalactic HCV (fields up to 3$\times$ the CANDELS source density). The 95\% and 99.73\% limits are final:
rate and per-bin recall integrated over as in Section~\ref{sec:bound}, and the sampled sum raised by two standard errors. Sampling error on the expected numbers:
$\pm""" + f(WH["none"]["se"], 3) + r"""$ (constant rate), $\pm""" + f(WH["karmen_galaxy"]["se"], 2) + r"""$ (most extreme).}\label{tab:whole}
\end{table}

Two conclusions follow. First, CANDELS carries most of the HCV's sensitivity: the rest of the extragalactic catalogue raises
the expected number by only about half, because other fields have fewer epochs. Second, the whole-catalogue bound is now a full simulation: every filter, WFPC2 included, has a cited calibration, and
the only worst-case term left is the small allowance for light curves without a computable threshold.

\section{Discussion}
\paragraph{Why so few?} Three effects compound. Most galaxies are at $z\approx0.5$--2, where a typical TDE is faint
compared with the host light in the HCV aperture. Sparse sampling (median """ + f"{N['median_epochs']:.0f}" + r""" epochs over several
years) often misses a flare lasting a few months. And the HCV's cleaning step removes """ + cut + r"""\% of the flare
measurements that are above $4\sigma$, because a short flare looks like an outlier from a straight line.

\paragraph{What the limit covers.} The limit applies to TDEs brighter than $10^{42.3}$\,erg\,s$^{-1}$ (the population
the Yao et al.\ rate describes), black holes of $10^5$--$10^8M_\odot$, and the galaxies in the 3D-HST footprint.
11,414 HCV sources in these fields lie more than $1''$ from any 3D-HST galaxy (median $49''$), outside the footprint,
and are not included. Redshift evolution stronger than the published ranges is not covered.

\paragraph{Main assumption.} The conservative limit assumes that our reconstruction of the HCV test, after the
corrections above, is at least as sensitive as the real one. This is checked against the 882 light curves the HCV
actually flags in these fields, but cannot be checked against flagged TDEs, since none are known.

\paragraph{Correction to earlier numbers.} Earlier versions of this calculation missed the $0.30''$ position offset in
GOODS-S, which halved the matched galaxies there. Correcting it raises the number of galaxies from 22,711 to
""" + f"{N['n_gal']:,}" + r""" and the expected numbers by about 25\%.

\section{Conclusions}
\begin{enumerate}
\item The HCV should contain about """ + f(N['mu_kochanek_p_hcv_z3.6'], 2) + r"""--""" + f(N['mu_karmen_full_p_hcv_z3.6'], 2) + r""" flagged TDEs in the CANDELS
galaxies under realistic assumptions, and """ + f(N['mu_karmen_galaxy_p_hcv_z3.6'], 1) + r""" in the most extreme published scenario.
\item With 95\% confidence it contains \textbf{at most """ + str(q_real) + r"""} such TDEs under realistic assumptions, at most
""" + str(q_none) + r""" if the rate does not evolve, and \textbf{at most """ + str(q_ext) + r"""} in the most extreme scenario.
\item Only about """ + pct + r"""\% of TDEs that happen during Hubble monitoring are flagged; the HCV's cleaning step alone
removes """ + cut + r"""\% of the bright flare points.
\item Over the whole extragalactic HCV (""" + str(WH["n_fields"]) + r""" fields) the expected number is only """ + f(WH["none"]["central_total"], 2) + r"""
(constant rate), and with 95\% confidence there are at most """ + str(WH["karmen_full"]["q95"]) + r""" flagged TDEs (realistic) or """ + str(WH["karmen_galaxy"]["q95"]) + r""" (most extreme).
\item Finding no convincing TDE in the HCV is therefore expected, and limits the TDE rate at $z\sim1$ to below
""" + f"{N['rateUL95_karmen_full']:.0f}" + r"""$\times$ the local rate (realistic case) or """ + f"{N['rateUL95_karmen_galaxy']:.1f}" + r"""$\times$ (most extreme case).
\end{enumerate}

\section*{References}
\small
\begin{itemize}[leftmargin=*,itemsep=0pt,label={}]
\item Bohlin R.\,C.\ 2016, AJ 152, 60
\item Bonanos A.\,Z.\ et al.\ 2019, A\&A 630, A92 (arXiv:1909.10757)
\item Dressel L.\ et al., WFC3 Instrument Handbook (STScI)
\item Feldman G.\,J., Cousins R.\,D.\ 1998, PRD 57, 3873 (arXiv:physics/9711021)
\item Gehrels N.\ 1986, ApJ 303, 336
\item Heyer I., Biretta J.\,A.\ et al.\ 2004, WFPC2 Instrument Handbook, Version 9.0 (STScI)
\item Karmen M.\ et al.\ 2026, arXiv:2602.04947
\item Kochanek C.\,S.\ 2016, MNRAS 461, 371
\item Skelton R.\,E.\ et al.\ 2014, ApJS 214, 24 (arXiv:1403.3689)
\item Whitmore B.\,C.\ et al.\ 2016, AJ 151, 134 (arXiv:1602.04861)
\item Yao Y.\ et al.\ 2023, ApJL 955, L6 (arXiv:2303.06523)
\end{itemize}
\end{document}
"""
open(out, "w").write(tex)
