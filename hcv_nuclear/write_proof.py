"""Generate the LaTeX derivation of the CANDELS HCV TDE bound from proof_numbers.json."""
import json
import sys

N = json.load(open(sys.argv[1]))
out = sys.argv[2]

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


def f(x, d=3):
    return f"{x:.{d}f}"


S = {"none": "No evolution, $\\epsilon=1$",
     "kochanek": "BHMF decline, $\\epsilon=(1+z)^{-2.32}$",
     "karmen_full": "Galaxy factors $\\times$ BHMF decline",
     "karmen_galaxy": "Galaxy factors only"}

rows_central = "\n".join(
    f"{S[s]} & {f(N[f'occ_{s}'],2)} & {f(N[f'mu_{s}_p_any_2pt_4sig'])} & {f(N[f'mu_{s}_p_hcv_z3.6'])} "
    f"& {f(N[f'mu_{s}_p_found_z3.6'])} & {N[f'q95_central_{s}']} \\\\" for s in S)
rows_bound = "\n".join(
    f"{S[s]} & {f(N[f'mu_cons_{s}'])} & {f(N[f'skip_allowance_{s}'])} & {f(N[f'mu_bound_{s}'])} "
    f"& {N[f'q95_fixed_{s}']} & {N[f'q95_bound_{s}']} & {N[f'q997_bound_{s}']} \\\\" for s in S)
rows_rate = "\n".join(f"{S[s]} & {f(N[f'mu_{s}_p_found_z3.6'])} & {N[f'rateUL95_{s}']:.1f} \\\\" for s in S)
rows_Z = "\n".join(
    f"{S[s]} & {f(N[f'mu_{s}_p_hcv_z3.0'])} & {f(N[f'mu_{s}_p_hcv_z3.6'])} & {f(N[f'mu_{s}_p_hcv_z5.0'])} \\\\" for s in S)

tex = r"""\documentclass[11pt]{article}
\usepackage[margin=2.3cm]{geometry}
\usepackage{amsmath,amssymb,amsthm,booktabs,enumitem}
\usepackage[hidelinks]{hyperref}
\newtheorem{theorem}{Theorem}
\newtheorem{lemma}{Lemma}
\newtheorem{corollary}{Corollary}
\theoremstyle{definition}
\newtheorem{definition}{Definition}
\newtheorem{assumption}{Assumption}
\theoremstyle{remark}
\newtheorem{remark}{Remark}
\newcommand{\E}{\mathbb{E}}
\newcommand{\Pois}{\mathrm{Poisson}}
\title{An upper bound on the number of tidal disruption events in the\\ Hubble Catalog of Variables: the five CANDELS fields}
\date{Derivation of the numbers in \texttt{results/tde\_yield} (run \texttt{yield5})}
\begin{document}
\maketitle

\begin{abstract}
We derive the expected number $\mu$ of tidal disruption events (TDEs) that the Hubble Catalog of Variables (HCV;
Bonanos et al.\ 2019) flags as variable among the galaxy nuclei of the five CANDELS fields, and an upper bound on
the actual number. Every physical input is taken from a cited source; every procedural choice that is not is
either proved not to matter or set to the value that maximises $\mu$. The count of flagged TDEs is Poisson with
mean $\mu$; across the four published redshift scenarios the central values are
$\mu=""" + f(N['mu_kochanek_p_hcv_z3.6']) + r"""$--$""" + f(N['mu_karmen_galaxy_p_hcv_z3.6']) + r"""$, and the conservative
bound is $\mu\le""" + f(N['mu_bound_karmen_galaxy'], 2) + r"""$ in the most extreme case, i.e.\ at most """ + str(N['q95_bound_karmen_galaxy']) + r""" TDEs at 95\%
confidence. Under the realistic scenarios the bound is at most """ + str(N['q95_bound_karmen_full']) + r""".
\end{abstract}

\section{Data and definitions}

\begin{definition}[Monitored set]\label{def:G}
Let $\mathcal{S}$ be the set of HCV-tested sources (variable or not) returned by the MAST \texttt{hsc/v3}
\texttt{hcvsummary} and \texttt{hcv} services in cones of radius $0.20^\circ$ (GOODS-N, GOODS-S),
$0.25^\circ$ (COSMOS, UDS) and $0.40^\circ$ (AEGIS): $|\mathcal{S}|=43{,}249$ sources, $103{,}056$ source--filter
light curves, $1{,}081{,}598$ measurements. For each field remove the median HSC$\to$3D-HST positional offset
of pairs closer than $1''$ (GOODS-S: $\Delta\alpha\cos\delta=-0.124''$, $\Delta\delta=+0.271''$; other fields
$\le0.21''$). The \emph{monitored set} $G$ consists of those $g\in\mathcal{S}$ whose corrected position lies within
$0.3''$ of a 3D-HST v4.1.5 galaxy (Skelton et al.\ 2014) with \texttt{use\_phot}$=1$ and $0.05<z_g<4$, and which have
at least one light curve satisfying Definition~\ref{def:lc}. Each $g$ inherits the 3D-HST redshift $z_g$ and stellar
mass $M_g$. Then $|G|=""" + f"{N['n_gal']:,}" + r"""$.
\end{definition}

\begin{definition}[Usable light curve]\label{def:lc}
For $g\in G$ and filter $f$, the light curve is $\ell_{g,f}=\{(t_i,m_i,\sigma_i)\}_{i=1}^{n}$ (MJD, \texttt{CorrMag},
\texttt{MagErr}). It is \emph{usable} if (i) $f$ has a cited pivot wavelength $\lambda_f$ and point-source encircled
energy $\eta_f$ in the HSC aperture \texttt{MagAper2} (Table~\ref{tab:filters}), (ii) $n\ge5$ (Bonanos et al.\
2019, \S3.2), and (iii) the threshold of Definition~\ref{def:hcv} is defined for it. Let $F_g$ be the set of usable
filters of $g$ and $W_g=[\,t^{\min}_g-730\,\mathrm{d},\;t^{\max}_g\,]$ the observer-frame window, with
$t^{\min}_g,t^{\max}_g$ the first and last epochs over $F_g$.
\end{definition}

\begin{table}[h]\centering\small
\begin{tabular}{lll}
\toprule
Instrument & $\lambda_f$ (pivot) & $\eta_f$ (EE in \texttt{MagAper2}) \\
\midrule
ACS/WFC & Bohlin (2016) Table 5 & Bohlin (2016) Table 8, 3 px ($0.15''$) \\
WFC3/UVIS & WFC3 Instrument Handbook Table 6.2 & IHB Table 6.8, interpolated to $0.15''$ \\
WFC3/IR & IHB Table 7.2 & IHB Table 7.6, interpolated to $0.45''$ \\
WFPC2 & WFPC2 IHB v9.0 Table 6.1 & IHB Table 6.7: $0.96\ge\eta_f(0.30'')$ (Lemma~\ref{lem:wfpc2}) \\
\bottomrule
\end{tabular}
\caption{Filter calibration (\texttt{data/hst\_filters.csv}). Aperture radii from Whitmore et al.\ (2016) Table 1;
\texttt{MagAper2} is not aperture-corrected (ibid.\ \S3).}\label{tab:filters}
\end{table}

\begin{definition}[HCV operator]\label{def:hcv}
For a light curve $\ell$ define, following Bonanos et al.\ (2019, \S\S3.2, 4):
\begin{enumerate}[label=(\alph*)]
\item \emph{Cleaning.} $b=\operatorname{median}_{i<j,\,|t_j-t_i|>0.5\,\mathrm d}\frac{m_j-m_i}{t_j-t_i}$,
$a=\operatorname{median}_i(m_i-bt_i)$, $r_i=m_i-a-bt_i$, $\sigma_0=1.4826\operatorname{median}_i|r_i-\operatorname{median}r|$,
$K=\{i:|r_i|\le3\sigma_0\}$.
\item \emph{Statistics on $K$.} $\mathrm{MAD}=\operatorname{median}_{i\in K}|m_i-\operatorname{median}_K m|$;
$\chi^2_\nu=\sum_{i\in K}(m_i-\bar m_w)^2/\sigma_i^2/(|K|-1)$ with $\bar m_w$ the inverse-variance mean.
\item \emph{Threshold.} For the HCV group $\gamma$ and filter $f$ of $\ell$, let $\mathcal{B}$ be the HCV light curves
with \texttt{FilterDetFlag}$\ne1$ in the same $(\gamma,f)$ whose 0.5-mag-rounded mean magnitude lies within $0.5$ mag
of that of $\ell$; require $|\mathcal{B}|\ge30$. Set $\zeta=(\mathrm{MAD}-\operatorname{median}_\mathcal{B}\mathrm{MAD})/
(1.4826\operatorname{MAD}_\mathcal{B}(\mathrm{MAD}))$.
\item \emph{Flag.} $\Phi_Z(\ell)=\mathbf 1\{|K|\ge5,\ \zeta>Z,\ \chi^2_\nu>3\}$.
\end{enumerate}
\end{definition}

\begin{remark}
Recomputing MAD and $\chi^2_\nu$ from the served light curves reproduces the catalogue values exactly
(correlation $1.000$, median ratio $1.000$, 3000 light curves), so the served light curves are the post-cleaning
light curves. Bonanos et al.\ use median$+5\sigma$ with a clipped $\sigma$ in 20 overlapping magnitude bins; with the
robust $\sigma$ of (c) the same flags are reproduced at $Z\approx3.6$ (Lemma~\ref{lem:calib}).
\end{remark}

\section{Assumptions}
Each assumption is a published result or a stated modelling choice.

\begin{assumption}[Poisson occurrence]\label{as:poisson}
In each $g\in G$, TDEs occur as a homogeneous Poisson process in rest-frame time with rate $\Gamma_g$ per year,
independently between galaxies. In observer time the rate is $\Gamma_g/(1+z_g)$.
\end{assumption}

\begin{assumption}[Rate]\label{as:rate}
$\Gamma_g=\Gamma_0\,(M_g/10^{10}M_\odot)^{-0.41}\,P_\bullet(M_g)\,\epsilon(z_g)$ with $\Gamma_0=3.2^{+0.8}_{-0.6}\times
10^{-5}\,\mathrm{yr}^{-1}$ (Yao et al.\ 2023, eq.\ 21 and \S6.5). $P_\bullet(M)=\Phi(\frac{8-\mu_\bullet}{0.17})-
\Phi(\frac{5-\mu_\bullet}{0.17})$, $\mu_\bullet=7.25+1.73\log_{10}(M/3\times10^{10}M_\odot)$ is the probability that the
black hole lies in $10^5$--$10^8M_\odot$ (Yao et al.\ eq.\ 5 with its 0.17\,dex scatter; mass range from Karmen et
al.\ 2026 eq.\ 6). $\epsilon(z)$ is one of four published scenarios:
(i) $\epsilon=1$;
(ii) $\epsilon=(1+z)^{-2.32}$, the black-hole-mass-function decline by a factor 5 at $z=1$ (Kochanek 2016 \S3.4,
reproduced by Karmen et al.\ with the Shankar et al.\ BHMF);
(iii) $\epsilon=D(z)M(z)(1+z)^{-2.32}$ and (iv) $\epsilon=D(z)M(z)$, with
$D(z)=(1+z)^{0.9\alpha}$, $\alpha\in[1,2]$ (Karmen et al.\ eq.\ 13) and
$M(z)=\frac{1+(E-1)f_p(z)}{1+(E-1)f_p(0)}$, $E\in[10,100]$, $f_p(z)=0.056(1+z)^{5.910}e^{-1.814(1+z)}$
(Karmen et al.\ eqs.\ 17, 20). Central values average over uniform $\alpha$ and $E$.
\end{assumption}

\begin{assumption}[Luminosity function and light curves]\label{as:lc}
The peak rest-frame $g$-band luminosity $L_g=\nu L_\nu$ has density $\propto[(L_g/L_{bk})^{0.26}+(L_g/L_{bk})^{2.58}]^{-1}$
in $\log L_g$, $L_{bk}=1.36\times10^{43}\,\mathrm{erg\,s^{-1}}$ (Yao et al.\ eq.\ 16), on
$[10^{42.3},10^{44.7}]$ (lowest Yao bin; $L_{\max}$ of Karmen et al.\ eq.\ 2). Independently, $(T,t_{1/2}^{\rm rise},
t_{1/2}^{\rm dec})$ is drawn uniformly from the 33 measured events of Yao et al.\ Table 4. The rest-frame light
curve has the form of Karmen et al.\ eq.\ 4 (van Velzen et al.\ 2021): $s(\tau)=e^{-\tau^2/2\sigma_r^2}$ for $\tau<0$,
$e^{-\tau/\tau_d}$ for $\tau\ge0$, with $\sigma_r=t^{\rm rise}_{1/2}/\sqrt{2\ln2}$ and $\tau_d=t^{\rm dec}_{1/2}/\ln 2$
(so that the half-maximum times equal the tabulated ones), and a blackbody spectrum of constant temperature $T$.
\end{assumption}

\begin{assumption}[Photometry]\label{as:phot}
A TDE peaking at observer time $t_0$ adds to the \texttt{MagAper2} flux of $g$ in filter $f$ at time $t$
\[
\Delta F_f(t)=\eta_f\,\frac{(1+z)\,L_\nu(\lambda_f/(1+z))}{4\pi d_L^2(z)}\;s\!\left(\frac{t-t_0}{1+z}\right),\qquad
L_\nu(\lambda)=\frac{L_g\lambda_g}{c}\,\frac{B_\nu(\lambda,T)}{B_\nu(\lambda_g,T)},
\]
with $\Delta F_f=0$ if $\lambda_f/(1+z)<1216$\,\AA, $\lambda_g=4770$\,\AA, and $d_L$ from the Planck 2018 cosmology
(as in Karmen et al.). Magnitudes become $m_i'=-2.5\log_{10}(10^{-0.4m_i}+\Delta F_f(t_i)/3631\,\mathrm{Jy})$ and
errors $\sigma_i'=\sigma_i F_{h,i}/(F_{h,i}+\Delta F_f(t_i))$ (background-limited).
\end{assumption}

\begin{assumption}[Detection]\label{as:det}
A TDE is \emph{in the HCV} if $\Phi_Z(\ell'_{g,f})=1$ for some $f\in F_g$, with $Z=3.6$ (central). It is \emph{found by
our search} if, in addition, at least two measurements have $\Delta F/(F_h\sigma/1.0857)\ge4$, multiplied by the
measured image-level recovery $0.8$ (injection test into real HLA images: 80\% at 5--10$\sigma$, 100\% above).
\end{assumption}

\section{Lemmas}

\begin{lemma}[Thinning]\label{lem:thin}
Under Assumption~\ref{as:poisson}, with independent marks $\theta=(L_g,T,t_{1/2}^{\rm rise},t_{1/2}^{\rm dec})$ and a
detection indicator $\delta_g(t_0,\theta)\in\{0,1\}$, the number $N$ of detected TDEs in $G$ with peak in $W_g$ is
$\Pois(\mu)$ with
\[\mu=\sum_{g\in G}c_g\,p_g,\qquad c_g=\frac{\Gamma_g\,|W_g|}{365.25\,(1+z_g)},\qquad
p_g=\E_{t_0\sim U(W_g),\,\theta}\,[\delta_g(t_0,\theta)].\]
\end{lemma}
\begin{proof}
For fixed $g$ the peak times form a Poisson process on $W_g$ with intensity $\Gamma_g/(365.25(1+z_g))$ per day.
Attaching i.i.d.\ marks $\theta$ gives a marked Poisson process; by the marking (colouring) theorem the points with
$\delta_g=1$ form a Poisson process with mean $\int_{W_g}\frac{\Gamma_g}{365.25(1+z_g)}\E_\theta[\delta_g(t_0,\theta)]
\,dt_0=c_gp_g$. Independent Poisson variables sum to a Poisson variable with the summed mean.
\end{proof}

\begin{lemma}[Monte Carlo estimator]\label{lem:mc}
With $K=200$ i.i.d.\ draws $(t_0,\theta)$ per galaxy, $\hat\mu=\sum_g c_g\hat p_g$ is unbiased and
$\operatorname{Var}\hat\mu=\sum_g c_g^2p_g(1-p_g)/K$. For the central scenario
$\hat\mu=""" + f(N['mu_none_p_hcv_z3.6'], 4) + r"""\pm""" + f(N['se_none_p_hcv_z3.6'], 4) + r"""$; Monte Carlo error is
below $0.3\%$ in every entry of Tables~\ref{tab:central}--\ref{tab:bound}.
\end{lemma}
\begin{proof}
$\E\hat p_g=p_g$ and $K\hat p_g\sim\mathrm{Bin}(K,p_g)$, independent across $g$.
\end{proof}

\begin{lemma}[Window]\label{lem:window}
$c_gp_g=\frac{\Gamma_g}{365.25(1+z_g)}\int_{W_g}\E_\theta\delta_g\,dt_0$ is non-decreasing in $|W_g|$ and independent of
any extension of $W_g$ on which $\delta_g\equiv0$. Extending the lead-in from $730$ to $2000$\,d on a random subsample
of 2943 galaxies changed $\hat\mu$ by $+1.9\pm1.1\%$; we therefore bound the effect of truncation by a factor $1.05$.
\end{lemma}
\begin{proof}
The integrand is non-negative. The numerical statement is a direct evaluation.
\end{proof}

\begin{lemma}[Monotonicity]\label{lem:mono}
$\mu$ is (a) linear in $\Gamma_0$; (b) non-increasing in $Z$; (c) non-decreasing in $\alpha$ and $E$ for $0<z<4$.
\end{lemma}
\begin{proof}
(a) $c_g\propto\Gamma_0$. (b) $\{\zeta>Z'\}\subseteq\{\zeta>Z\}$ for $Z'\ge Z$, so $\delta_g$ can only decrease.
(c) $\partial_\alpha D=0.9\ln(1+z)D>0$. $\partial_E M=\frac{f_p(z)-f_p(0)}{[1+(E-1)f_p(0)]^2}$, and
$f_p(z)>f_p(0)$ iff $5.910\ln(1+z)>1.814z$, which holds on $(0,z_\ast)$ with $z_\ast\approx6.6>4$.
\end{proof}

\begin{lemma}[Reconstruction of the HCV flag]\label{lem:calib}
On all $103{,}056$ HCV light curves in the five fields, the rule $\{\zeta>Z,\chi^2_\nu>3\}$ evaluated on catalogue
statistics recovers a fraction $r_Z$ of the $882$ light curves HCV flagged (\texttt{FilterDetFlag}$=1$):
$r_{3.0}=0.935$, $r_{3.6}=0.908$, $r_{5.0}=0.778$, with $557$, $303$, $86$ false flags among $102{,}174$. Re-applying
the cleaning (a) to the already-cleaned light curves removes $8.1\%$ of points and retains $\chi^2_\nu>3$ for a
fraction $\rho=0.888$ of HCV-flagged light curves.
\end{lemma}
\begin{proof}Direct evaluation on the catalogue.\end{proof}

\begin{lemma}[WFPC2 aperture fraction]\label{lem:wfpc2}
For every WFPC2 filter, $\eta_f(0.30'')\le0.96$. Using $0.96$ instead of a smaller value raises $\mu$.
\end{lemma}
\begin{proof}WFPC2 IHB Table 6.7 tabulates $\eta$ at $0.1,0.2,0.5,1.0''$ for PC1 and WF3 in F218W, F555W, F814W; the largest
value at $0.5''$ is $0.96$, and $\eta$ is non-decreasing in radius. The effect on $\mu$ is not monotone galaxy by galaxy, because
HCV cleaning clips the brightest flare points, so it was checked numerically: on all 2,136 sampled sources with WFPC2
light curves, $\eta_f=0.96$ gives 2.2--5.4\% more flagged TDEs than $\eta_f=0.80$ (a linear interpolation to $0.30''$),
in every scenario and at $Z=3.0,3.6,5.0$.\end{proof}

\begin{lemma}[Light curves without a threshold]\label{lem:thr}
""" + str(N['n_curves_skipped']) + r""" light curves of """ + str(N['n_gal_skipped']) + r""" galaxies have $\ge5$ points in a calibrated filter but fewer than
30 comparison sources within $0.5$\,mag in their field and filter, so no HCV threshold can be formed and they are not simulated.
Setting $\delta\equiv1$ on their windows adds at most $\Delta_{\rm thr}=\sum c_g^{\rm thr}$ (at the upper $\Gamma_0$ and the maximal evolution).
\end{lemma}
\begin{proof}$\delta\le1$ and the union of detection events is bounded by the sum of their probabilities.\end{proof}

\section{Results}

\begin{theorem}[Expected number]\label{thm:central}
Under Assumptions~\ref{as:poisson}--\ref{as:det}, the number of TDEs flagged by the HCV among $G$ is
$\Pois(\mu)$ with $\mu$ given in Table~\ref{tab:central}.
\end{theorem}
\begin{proof}
Lemma~\ref{lem:thin} with $\delta_g=\max_{f\in F_g}\Phi_{3.6}(\ell'_{g,f})$, evaluated with Lemma~\ref{lem:mc}.
\end{proof}

\begin{table}[h]\centering\small
\begin{tabular}{lrrrrr}
\toprule
Scenario & Occurring & $\ge$2 pts $\ge4\sigma$ & In HCV ($\mu$) & Found & 95\% bound on $N$ \\
\midrule
""" + rows_central + r"""
\bottomrule
\end{tabular}
\caption{Central values ($Z=3.6$, $\Gamma_0=3.2\times10^{-5}$, $\alpha,E$ averaged). \emph{Occurring}: TDEs peaking in
the windows; \emph{$\ge$2 pts}: reachable by any search of these light curves; \emph{Found}: Assumption~\ref{as:det}.
Last column: smallest $n$ with $P(N\le n)\ge0.95$. HCV cleaning removes """ + f"{100*N['frac_flare_pts_removed']:.0f}" + r"""\% of
the flare points above $4\sigma$.}\label{tab:central}
\end{table}

\begin{theorem}[Conservative bound]\label{thm:bound}
Let $\mu^{\max}=\mu(Z{=}3.0;\alpha{=}2,E{=}100)\cdot\frac{1}{r_{3.0}\,\rho}\cdot1.05\cdot1.055\cdot\frac{4.0}{3.2}+\Delta_{\rm thr}$, with WFPC2 simulated at $\eta_f=0.96$. If the true HCV procedure detects an injected TDE with probability at most $1/(r_{3.0}\rho)$ times
that of $\Phi_{3.0}$ (the reconstruction misses at most the measured fractions of true flags), then
$\mu\le\mu^{\max}$ for every parameter choice within the published ranges and $\Gamma_0$ within its 68\% interval;
values in Table~\ref{tab:bound}.
\end{theorem}
\begin{proof}
By Lemma~\ref{lem:mono}(b,c) the choices $Z=3.0$, $\alpha=2$, $E=100$ maximise $\mu$ within the ranges; the factor
$1/(r_{3.0}\rho)$ is the hypothesis; $1.05$ bounds the window (Lemma~\ref{lem:window}); $1.055$ bounds the reference wavelength $\lambda_g$: evaluating the factor $\lambda B_\nu(\lambda_g',T)/(\lambda_g' B_\nu(4770\,\mathrm{\AA},T))$ over all $\lambda_g'\in[4675,4870]$\,\AA{} and all 33 temperatures of Yao et al.\ Table~4 gives values in $[0.950,1.0545]$; $4.0/3.2$ is the upper 68\%
value of $\Gamma_0$ with Lemma~\ref{lem:mono}(a); the WFPC2 choice is Lemma~\ref{lem:wfpc2}; $\Delta_{\rm thr}$ is Lemma~\ref{lem:thr}.
\end{proof}

\begin{table}[h]\centering\small
\begin{tabular}{lrrrrrr}
\toprule
Scenario & simulated & $\Delta_{\rm thr}$ & $\mu^{\max}$ & 95\% (fixed $\Gamma_0$) & 95\% & 99.73\% \\
\midrule
""" + rows_bound + r"""
\bottomrule
\end{tabular}
\caption{Conservative bound (Theorem~\ref{thm:bound}) and limits. \emph{Fixed $\Gamma_0$}: smallest $n$ with $P(N\le n)\ge0.95$ for
$N\sim\Pois(\mu^{\max})$. Last two columns: Corollary~\ref{cor:marg}.}\label{tab:bound}
\end{table}

\begin{corollary}[Rate and recall integrated]\label{cor:marg}
Let $\Gamma_0$ follow Yao et al.'s $3.2^{+0.8}_{-0.6}\times10^{-5}$ (two-sided Gaussian; a log-normal is also evaluated and the
larger limit kept), and replace $1/(r_{3.0}\rho)$ by $1/r_b$, the recall of our full detection step on the real HCV flags in the
instrument--magnitude bin $b$ of each galaxy's worst simulated light curve, with $r_b\sim{\rm Beta}(k_b+\tfrac12,n_b-k_b+\tfrac12)$.
Then $P(N\le n)=\mathbb{E}_{\Gamma_0,r}[\Pois(N\le n;\mu)]$, and the 95\% and 99.73\% limits are the last two columns of
Table~\ref{tab:bound}. The effective recall is """ + f(MB['r_eff_candels'], 3) + r""" (against $r_{3.0}\rho=0.830$); overall the rule recovers
""" + f"{MB['joint_recall_candels_all'][0]}/{MB['joint_recall_candels_all'][1]}" + r""" real flags.
\end{corollary}
\begin{proof}Mixing a Poisson over its mean; the hypothesis of Theorem~\ref{thm:bound} applied bin by bin.\end{proof}

\begin{corollary}[Count]
With probability at least $0.95$ the HCV contains no more than """ + str(N['q95_bound_karmen_galaxy']) + r""" TDEs among $G$ under any
scenario considered, no more than """ + str(N['q95_bound_karmen_full']) + r""" under scenarios (i)--(iii), and no more than """ + str(N['q95_bound_none']) + r""" if the per-galaxy
rate does not evolve.
\end{corollary}

\begin{corollary}[Rate]
If our search finds no secure TDE, the Poisson 95\% upper limit on the count is $2.996$ (Gehrels 1986, Table 1), so
$\Gamma_0<2.996/\hat\mu_{\rm found}(\Gamma_0{=}1)$, i.e.\ the rate normalisation is below the multiples of the Yao et al.\
value in Table~\ref{tab:rate}. For one event, the Feldman \& Cousins (1998) 90\% interval on the count is $[0.11,4.36]$.
\end{corollary}

\begin{table}[h]\centering\small
\begin{tabular}{lrr}
\toprule
Scenario & Found ($\hat\mu$) & 95\% upper limit on $\Gamma_0$ (multiple of $3.2\times10^{-5}$) \\
\midrule
""" + rows_rate + r"""
\bottomrule
\end{tabular}
\caption{Rate limits from a null result.}\label{tab:rate}
\end{table}

\begin{table}[h]\centering\small
\begin{tabular}{lrrr}
\toprule
Scenario & $Z=3.0$ & $Z=3.6$ & $Z=5.0$ \\
\midrule
""" + rows_Z + r"""
\bottomrule
\end{tabular}
\caption{Sensitivity of $\mu$ (in HCV) to the threshold $Z$.}
\end{table}

\section{Scope: what is and is not proved}
\begin{enumerate}[label=(\roman*)]
\item The bounds concern TDEs with $L_g\ge10^{42.3}\,\mathrm{erg\,s^{-1}}$ (the population to which $\Gamma_0$ refers),
host black holes of $10^5$--$10^8M_\odot$, light curves in the family of Assumption~\ref{as:lc}, and the galaxies in
$G$ (3D-HST footprint, \texttt{use\_phot}$=1$, $0.05<z<4$). The $11{,}414$ HCV sources more than $1''$ from any 3D-HST
galaxy (median $49''$) lie outside the footprint and are not covered.
\item Choices that can only \emph{increase} $\mu$, kept deliberately: no host or intergalactic dust (only the Lyman
limit), background-limited errors, no modelling of HCV's ``potential outlier'' rejection through image-shape changes
or of bad-visit rejection, hot-star encircled energies, Gaussian rise extending indefinitely before peak.
\item Theorem~\ref{thm:bound} rests on its stated hypothesis about the reconstruction of the HCV flag, which is
supported by Lemma~\ref{lem:calib} but is not a theorem.
\item Redshift evolution outside the published ranges (e.g.\ larger $E$ or $\alpha$, or overmassive high-$z$ black holes)
is not covered.
\end{enumerate}

\section*{Revision note}
Earlier versions of these numbers omitted the GOODS-S astrometric offset (Definition~\ref{def:G}), which halved the
matched GOODS-S galaxies; correcting it raises $|G|$ from $22{,}711$ to $""" + f"{N['n_gal']:,}" + r"""$ and the central $\mu$ by about 25\%.

\section*{References}
\small
\sloppy
Bohlin R.\,C.\ 2016, AJ 152, 60.\quad
Bonanos A.\,Z.\ et al.\ 2019, A\&A 630, A92 (arXiv:1909.10757).\quad
Dressel L.\ et al., WFC3 Instrument Handbook (STScI).\quad
Feldman G.\,J., Cousins R.\,D.\ 1998, PRD 57, 3873 (arXiv:physics/9711021).\quad
Gehrels N.\ 1986, ApJ 303, 336.\quad
Heyer I., Biretta J.\,A.\ et al.\ 2004, WFPC2 Instrument Handbook, Version 9.0 (STScI).\quad
Karmen M.\ et al.\ 2026, arXiv:2602.04947.\quad
Kochanek C.\,S.\ 2016, MNRAS 461, 371.\quad
Skelton R.\,E.\ et al.\ 2014, ApJS 214, 24 (arXiv:1403.3689).\quad
van Velzen S.\ et al.\ 2021, ApJ 908, 4.\quad
Whitmore B.\,C.\ et al.\ 2016, AJ 151, 134 (arXiv:1602.04861).\quad
Yao Y.\ et al.\ 2023, ApJL 955, L6 (arXiv:2303.06523).
\end{document}
"""
open(out, "w").write(tex)
