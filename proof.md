# Formal Proofs & Quantitative Verification — PC-411

**Problem:** `PC-411` (`PC-000411`) — *Efficient waveform synthesis for keV high harmonics in gases*  
**Question:** *What multicolor laser waveform and gas geometry maximize phase-matched high-harmonic X-ray yield near one kiloelectronvolt for fixed pulse energy?*  
**Scope:** Strictly a **partial result** on `PC-411`. We establish five rigorous analytical/high-precision numerical theorems covering (T1) energy-constrained cutoff bounds (both zero-mean $4\pi^2/9$ and DC-offset-allowed $\pi^2$, clarifying the relation to Chipperfield et al. 2009) and band-limited waveform synthesis, (T2, **Revision 2**) sub-cycle ADK ionization gating, the crest-factor trade-off, caustic diagnosis withdrawing Revision-1's singular pointwise ranking, and caustic-free finite-band / uniform-Airy optimization of $\omega+2\omega$, $\omega+3\omega$, and $\omega+2\omega+3\omega$, (T3) macroscopic phase matching, Constant-1999 absorption saturation, and Marcatili capillary geometry, (T4) multicolor Forward Maxwell Equation scale invariance and yield leverage, and (T5) multicolor co-propagation dephasing no-go ratios plus dual-phase-matched $\mathrm{EH}_{11}(\omega) + \mathrm{EH}_{1n}(m\omega)$ modal-dispersion phase locking with capillary attenuation and radius trade-offs included. Global unconstrained 3D-TDSE + Maxwell optimization over arbitrary non-periodic pulses, all gas mixtures, and full experimental beamline losses remains open (`arXiv:2604.15085`, Sec. 4, pp. 25–27).

All symbolic identities are certified to exact `0` in `SymPy 1.14.0`; numerical proofs use `python-flint 0.9.0` Arb ball arithmetic (`ctx.dps = 120` in T1, `80` in T2, `100` in T3–T4, `150` in T5 to certify $\ge 80$-dps results where applicable); independent cross-checks compile cleanly under `g++ -std=c++17 -O2 -Wall -Wextra -Wpedantic -Werror`.

---

## Theorem 1 — Fixed-Energy Multicolor Cutoff Hierarchy and Exact $L^2$ Euler–Lagrange Bound

**Code & data:** `scripts/prove_theorem_1.py` $\to$ `data/results_t1.json`.

### Statement

Let $E(\theta) = E_{\mathrm{rms}} f(\theta)$ ($\theta = \omega t$) be a $2\pi$-periodic, linearly polarized, zero-mean field satisfying

$$\langle f \rangle = \frac{1}{2\pi}\int_0^{2\pi} f(\theta)\,d\theta = 0, \qquad \langle f^2 \rangle = \frac{1}{2\pi}\int_0^{2\pi} f(\theta)^2\,d\theta = 1.$$

Define the energy-referenced ponderomotive scale $U_{\mathrm{rms}} = \frac{e^2 E_{\mathrm{rms}}^2}{2 m_e \omega^2}$ (which coincides with $U_p = \frac{e^2 E_0^2}{4 m_e \omega^2}$ for the monochromatic wave $f(\theta) = \sqrt{2}\cos\theta$). For a classical electron born at rest at $\theta_i$ and returning to the origin at $\theta_r = \theta_i + \tau$ ($\tau > 0$):

1. **Monochromatic exact cutoff.** The return condition $\cos\theta_r - \cos\theta_i + (\theta_r - \theta_i)\sin\theta_i = 0$ and stationarity condition $\sin\theta_r - \sin\theta_i - (\theta_r - \theta_i)\cos\theta_r = 0$ uniquely determine (residual `0e-114` in Arb):
   - $\theta_i^* = 0.31340754745393395\ldots\,\mathrm{rad}$ ($17.95693^\circ$),
   - $\theta_r^* = 4.3989814329307559\ldots\,\mathrm{rad}$ ($252.04307^\circ$),
   - $\tau^* = 4.0855738854768220\ldots\,\mathrm{rad}$ ($0.65023928\,T$),
   - $K_{\mathrm{mono}} / U_{\mathrm{rms}} = 2(\sin\theta_r^* - \sin\theta_i^*)^2 = 3.1731365666786666\ldots$

2. **Exact single-cycle global $L^2$ Euler–Lagrange upper bound.** Writing $s = \tau/(2\pi) \in (0,1)$ and taking $\theta_i = 0$ by shift invariance, the return velocity and displacement are linear functionals $v(\tau) = 2\pi\langle f, g_1\rangle$ and $x(\tau) = 2\pi\langle f, g_2\rangle$ with $g_1(\theta) = -\mathbf{1}_{[0,\tau]}(\theta)$ and $g_2(\theta) = -(\tau - \theta)\mathbf{1}_{[0,\tau]}(\theta)$. Projecting $g_1, g_2$ orthogonal to $g_0 = 1$ in $L^2([0,2\pi], d\theta/2\pi)$ and applying Cauchy–Schwarz yields the sharp bound

   $$\frac{K(s)}{U_{\mathrm{rms}}} = v(\tau)^2 \le h_0(s) = \frac{4\pi^2 s(1-s)}{4 - 3s}.$$

   Its derivative $h_0'(s) = \frac{4\pi^2 (s - 2)(3s - 2)}{(3s - 4)^2}$ vanishes uniquely on $(0,1)$ at $s^* = \frac{2}{3}$ ($\tau^* = \frac{4\pi}{3}$), with $h_0''(2/3) < 0$, yielding the global single-cycle fixed-energy supremum:

   $$\sup_{\substack{f \in L^2_0(\mathbb{T}),\,\|f\|_2 = 1 \\ 0 < \tau < 2\pi}} \frac{K}{U_{\mathrm{rms}}} = \frac{4\pi^2}{9} = 4.3864908449286038\ldots = 1.38238325\times \frac{K_{\mathrm{mono}}}{U_{\mathrm{rms}}}.$$

   This $4\pi^2/9$ supremum holds strictly for the **zero-mean class** ($\langle f\rangle = 0$, i.e., periodic optical pulses with no DC or sub-fundamental offset component). Equality holds uniquely (up to shift and sign flip) for the piecewise-linear ramp-plus-DC waveform $f^*(\theta) = \frac{1}{2}\big(1 + 6(\theta/\tau^* - 1/2)\big)$ on $[0, 4\pi/3]$ and $f^*(\theta) = -1$ on $(4\pi/3, 2\pi)$, which is continuous at $\theta = 0 \equiv 2\pi$ ($f^*(0^+) = f^*(2\pi^-) = -1$), has a single jump at recollision $\theta = 4\pi/3$, and carries peak crest factor $\|f^*\|_\infty = 2$ (vs $\sqrt{2}$ for monochromatic).

3. **Unconstrained-mean (DC-offset allowed) fixed-energy $L^2$ bound and relation to Chipperfield et al. (2009).** The open PubMed abstract of Chipperfield et al., *Phys. Rev. Lett.* **102**, 063003 (2009) (`PMID 19257585`; full text not accessed) already reports an ideal waveform of the form *"a linear ramp with a dc offset"* yielding *"over 3 times"* the recollision energy of a pure sinusoidal wave (with a longer-wavelength field providing the effective offset). Dropping the zero-mean constraint $\langle f\rangle = 0$ while keeping the **exact same $L^2$ norm** $\langle f^2\rangle = 1$ (no change of norm!) gives $\langle g_1^2\rangle = s$, $\langle g_1 g_2\rangle = \pi s^2$, $\langle g_2^2\rangle = \frac{4\pi^2}{3} s^3$, and the exact single-cycle bound

   $$\frac{K(s)}{U_{\mathrm{rms}}} \le h_{\mathrm{DC}}(s) = 4\pi^2\!\left(s - \frac{\langle g_1 g_2\rangle^2}{\langle g_2^2\rangle}\right) = \pi^2 s \xrightarrow{s\to 1^-} \pi^2 = 9.8696044010893586\ldots = 3.11036232\times \frac{K_{\mathrm{mono}}}{U_{\mathrm{rms}}}.$$

   In the $s \to 1^-$ limit this is achieved uniquely (up to shift and sign flip) by the linear ramp with DC offset $f^*_{\mathrm{DC}}(u) = 3u - 1$ ($u = \theta/(2\pi) \in [0,1]$), which satisfies $\langle f^*_{\mathrm{DC}}\rangle = +\frac{1}{2}$, $\langle (f^*_{\mathrm{DC}})^2\rangle = 1$, exact return $x(2\pi) = 0$, $K/U_{\mathrm{rms}} = \pi^2$, and the **exact same crest factor** $\|f^*_{\mathrm{DC}}\|_\infty = 2$ as the zero-mean optimizer (certified symbolically in SymPy and to `< 2e-15` in ISO C++17 Simpson quadrature). Thus, relaxing the zero-mean constraint $\langle f\rangle = 0$ to allow a DC offset (e.g., supplied over a short sub-period by a longer-wavelength component, as in the Chipperfield et al. abstract) accounts for the exact factor $\pi^2/(4\pi^2/9) = 9/4 = 2.25\times$ lifting `1.38238x` to `3.11036x` (`> 3x` mono), whereas strictly zero-mean $2\pi$-periodic fields are bounded by $4\pi^2/9$. We withdraw our Revision-0 wording describing Chipperfield et al. (2009) as a "different-norm bound" and make no claim about its paywalled internal normalization beyond the open abstract.

4. **Multi-cycle folded $L^2$ hierarchy (zero-mean class).** For $\tau = 2\pi(n + s)$ with integer $n \ge 0$ and $s \in (0,1)$, SymPy derives the exact closed form

   $$h_n(s) = \frac{4\pi^2 s(s-1)\big(3n^2 s^2 - 3n^2 s + n^2 + 2ns^3 + s^3\big)}{-n^2 + 4ns^3 - 6ns^2 + 3s^4 - 4s^3},$$

   which reduces to $h_0(s)$ at $n=0$ and approaches the zero-drift limit $\lim_{n\to\infty} h_n(s) = 4\pi^2 s(1-s)\big(1 - 3s(1-s)\big)$ with maximum $\frac{\pi^2}{3} = 3.2898681337\ldots$ at $s(1-s) = 1/6$. Scanning $n = 0, \dots, 6$ confirms strictly decreasing maxima: `4.38649` ($n=0$), `3.68015` ($n=1$), `3.53052` ($n=2$), `3.46406` ($n=3$), `3.42641` ($n=4$), `3.40216` ($n=5$), `3.38523` ($n=6$).

5. **Mathematical contrast with fixed peak field ($L^\infty$ norm).** Purely as a separate norm comparison (not attributed to Chipperfield et al. 2009), for zero-mean $\|f\|_\infty \le 1$ and single return $\tau \in (0,2\pi)$, the bang-bang waveform $f = -1$ on $[0, a]$, $+1$ on $[a, \tau]$, $-1$ on $[\tau, 2\pi]$ satisfies $a = (\sqrt{2}-1)\pi$ and $\tau = \sqrt{2}\pi$, giving $K/U_{\mathrm{rms}}^{\mathrm{own}} = \pi^2(2-\sqrt{2})^2 = 3.38671281 < 4\pi^2/9$, and $K/U_p^{\mathrm{(mono,\ same\ peak)}} = 2\pi^2(2-\sqrt{2})^2 = 6.77342562 = 2.13461522\times K_{\mathrm{mono}}/U_p$.

6. **Band-limited multicolor Gram-projected optima ($f = \sum_{m \in S} \sqrt{2} a_m \cos(m\theta + \phi_m)$, $\sum a_m^2 = 1$).**

| Harmonic subset $S$ | Optimal $K/U_{\mathrm{rms}}$ | Gain $\kappa_S$ vs mono | $\lambda_S/\lambda_1 = \kappa_S^{-1/2}$ | Crest $\|f\|_\infty$ | $\tau/T$ | $U_p/U_{\mathrm{rms}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| $\{1\}$ (mono) | `3.1731365667` | `1.000000` | `1.000000` | `1.41421` | `0.650239` | `1.00000` |
| $\{1,3\}$ (odd-sym.) | `3.4134695715` | `1.075740` | `0.964154` | `1.50319` | `0.630560` | `0.93582` |
| $\{1,3,5\}$ (odd-sym.) | `3.4872800009` | `1.099000` | `0.953894` | `1.51118` | `0.626540` | `0.91615` |
| $\{1,2\}$ | `3.5930636430` | `1.132338` | `0.939749` | `1.66156` | `0.691033` | `0.90705` |
| $\{1,2,3\}$ | `3.8101644455` | `1.200757` | `0.912583` | `1.85355` | `0.655625` | `0.86614` |
| $\{1,2,3,4\}$ | `3.9484524565` | `1.244337` | `0.896460` | `1.92718` | `0.665320` | `0.83761` |
| $\{1,\dots,10\}$ | `4.1965579319` | `1.322526` | `0.869554` | `2.11316` | `0.666534` | — |
| $\{1,\dots,50\}$ | `4.3468855676` | `1.369901` | `0.854389` | `2.23485` | `0.666727` | — |
| Global $L^2$ ($4\pi^2/9$) | `4.3864908449` | `1.382383` | `0.850522` | `2.00000` | `0.666667` | — |

Exact optimal energy fractions and phases:
- $\{1,2\}$: $a_1^2 = 0.876063$, $\phi_1 = +0.117763\,\mathrm{rad}$; $a_2^2 = 0.123936$, $\phi_2 = +2.098128\,\mathrm{rad}$.
- $\{1,3\}$: $a_1^2 = 0.927799$, $\phi_1 = +0.406345\,\mathrm{rad}$; $a_3^2 = 0.072200$, $\phi_3 = -0.907999\,\mathrm{rad}$.
- $\{1,2,3\}$: $a_1^2 = 0.832689$, $\phi_1 = +0.287815\,\mathrm{rad}$; $a_2^2 = 0.107020$, $\phi_2 = +2.570812\,\mathrm{rad}$; $a_3^2 = 0.060290$, $\phi_3 = -1.364388\,\mathrm{rad}$.

Every band-limited optimum satisfies return error `0e-89` and energy-normalization error `0e-90` in Arb.

---

## Theorem 2 — Sub-Cycle ADK Ionization Gating and Caustic-Free Finite-Band / Uniform-Airy Optimization (Revision 2)

**Code & data:** `scripts/prove_theorem_2.py` $\to$ `data/results_t2.json` (`revision: 2`).  
**Scope note:** Semiclassical three-step + static ADK single-atom model (not a full 3D-TDSE recombination-dipole calculation). Revision 2 addresses `pc-intake:revision-2` (comment `8205211789`) by **explicitly withdrawing** Revision-1's singular pointwise $|dK/d\theta_i|^{-1}$ proxy maxima (`81.16x` vs `27.06x`) and replacing them with strictly **finite, caustic-free** measures:
1. **Finite-band integrated short-trajectory return flux:** $\mathcal{B}_{[E_1,E_2]} = \frac{1}{E_2-E_1}\int_{E_1}^{E_2}\mathcal{P}(E)\,dE = \frac{U_{\mathrm{rms}}}{E_2-E_1}\int_{\mathrm{short},\,E(\theta_i)\in[E_1,E_2]} \frac{w_{\mathrm{ADK}}(|E(\theta_i)|)}{\omega_{\mathrm{au}}}(\tau/2\pi)^{-3}\,d\theta_i$, where the integrable fold-caustic Jacobian $|dK/d\theta_i|^{-1}$ cancels **analytically** against $dK = |dK/d\theta_i|\,d\theta_i$.
2. **He $1s$ dipole-weighted finite-band flux** $\mathcal{B}^{\mathrm{dip}}_{[E_1,E_2]}$, weighting by $|d_{\mathrm{rec}}(k)|^2 \propto k^2/(k^2 + 2I_p)^6$.
3. **Short+long finite-band flux** $\mathcal{B}^{\mathrm{s+l}}_{[E_1,E_2]}$.
4. **Uniform Airy (Chester–Friedman–Ursell fold-catastrophe) band-averaged yield** $\mathcal{A}_{[E_1,E_2]}$, matching $\mathcal{B}^{\mathrm{s+l}}$ far below cutoff (`0.142%` agreement for `mono_1w` on `[950, 1050] eV`), staying strictly finite at $E = E_c$, and including the evanescent Airy tail for $E > E_c$.
5. **Strict per-half-cycle plateau-restricted flux** enforcing $\min(E_{c,+}, E_{c,-}) \ge 1100\,\mathrm{eV}$ on **both** half-cycles (not only the global maximum).

### Proof & Key Mechanism

Using exact NIST ASD ionization energy $I_p(\mathrm{He\ I}) = 24.587389011\,\mathrm{eV}$, SymPy verifies that the $l=0, m=0, Z_c=1$ ADK rate reduces identically to the Landau–Lifshitz hydrogen formula $w_{\mathrm{H}}(F) = \frac{4}{F}\exp\!\left(-\frac{2}{3F}\right)$. For neutral He ($1s^2$), two equivalent electrons multiply the single-orbital prefactor by $2$.

Imposing the **macroscopic phase-matching ionization ceiling** $\eta_{\mathrm{cycle}} = 0.5\,\eta_{\mathrm{crit}}(\lambda, 1\,\mathrm{keV})$ (from Theorem 3) reveals a fundamental **crest-factor trade-off**: waveforms with high crest factor chosen purely to maximize $K/U_{\mathrm{rms}}$ under $L^2$ norm *trigger premature tunneling ionization*, forcing $I_{\mathrm{avg}}$ sharply down and **lowering** the phase-matched cutoff relative to a pure sine wave.

### A. Initial 8-Waveform Diagnostic Set (Cutoff-Optimal vs Hand-Picked Gating)

| Waveform ($\lambda = 3.9\,\mu\mathrm{m}$, $\eta = 0.5\,\eta_{\mathrm{crit}} = 9.469\times 10^{-5}$) | Crest $\|f\|_\infty$ | $I_{\mathrm{avg}}/I_0$ | Phase-matched cutoff (eV) | $\eta_{\mathrm{fix}}/\eta_0$ | Short paths $n_S$ | $\mathcal{B}_{[950,1050]}/\mathcal{B}_0$ | Pointwise $\mathcal{P}/\mathcal{P}_0$ (diag.) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `mono_1w` | `1.4142` | `1.00000` | `1363.45` | `1.0000` | `2` | `1.0000` | `1.0000` |
| `t1_opt_1w_2w` (cutoff-opt $\{1,2\}$) | `1.6615` | `0.79897` | `1235.91` | `6.0934` | `1` | `2.8985e-6` | `2.4310e-6` |
| `t1_opt_1w_2w_timerev` ($q_m \to -q_m$) | `1.6615` | `0.79897` | `1204.46` | `6.0934` | `1` | `0.02952` | `0.02855` |
| `t1_opt_1w_3w` (cutoff-opt $\{1,3\}$) | `1.5030` | `0.93416` | `1370.01` | `1.7753` | `2` | `17.1129` | `17.2559` |
| `t1_opt_1w_2w_3w` (cutoff-opt $\{1,2,3\}$) | `1.8532` | `0.67261` | `1105.87` | `19.0744` | `1` | `3.4520e-6` | `3.4562e-6` |
| `gating_1w_2w_inphase` | `1.8020` | `0.69047` | `993.64` | `16.5845` | `0` | `1.1972e-5` | `0` |
| `gating_1w_3w_antiphase` ($\cos\theta - 0.35\cos 3\theta$) | `1.2742` | `1.21124` | `1687.61` | `0.1675` | `2` | `10.2427` | `10.2631` |
| `gating_1w_2w_3w_saw` | `2.0441` | `0.55195` | `830.88` | `67.3288` | `0` | `0` | `0` |

### B1. Diagnosis & Withdrawal of Revision-1's Fold-Caustic Pointwise Ranking

Revision-1's filter `cutoff >= 1050 eV` inspected only the **global** maximum across both half-cycles. For the Revision-1 point $(r_2, \phi_2) = (0.0518, 1.7437\,\mathrm{rad})$, the low-emission half-cycle had cutoff `1361.59 eV`, while the **dominating emitting half-cycle** had cutoff **`1003.28 eV`** — sitting on a fold caustic where $|dK/d\theta_i|^{-1} \propto (E_{c,-} - E)^{-1/2}$ diverges as $r_2 \to 0.05261$. Meanwhile, odd symmetry kept **both** half-cycles of $\omega+3\omega$ above `1050 eV`, excluding $\omega+3\omega$'s own matching caustic regime near $r_3 \approx 0.15\text{–}0.18$. Accordingly, **we withdraw Revision-1's pointwise `81.16x` vs `27.06x` ranking.** Evaluating `r2` along $\phi_2 = 1.7436960207\,\mathrm{rad}$ in 80-dps Arb (with cusp-resolved short-trajectory root finding) confirms the divergence directly — while every finite-band and uniform-Airy measure stays completely smooth across $E_{c,-} = 1000\,\mathrm{eV}$:

| $r_2$ ($\phi_2 = 1.7437$) | $E_{c,+}$ (eV) | $E_{c,-}$ (eV) | $\min|dK/d\theta_i|$ | Singular $\mathcal{P}_{\mathrm{pt}}/\mathcal{P}_0$ | $\mathcal{B}_{[990,1010]}/\mathcal{B}_0$ | $\mathcal{B}_{[950,1050]}/\mathcal{B}_0$ | $\mathcal{B}_{[900,1100]}/\mathcal{B}_0$ | $\mathcal{A}_{[990,1010]}/\mathcal{A}_0$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.0500` | `1364.24` | `1010.43` | `1.1549` | `45.07` | `55.82` | `22.12` | `14.25` | `30.35` |
| `0.0510` | `1362.75` | `1006.40` | `0.9109` | `57.91` | `58.93` | `21.59` | `14.14` | `30.59` |
| `0.0518` (Rev-1) | `1361.59` | **`1003.28`** | `0.6556` | **`81.16` (withdrawn)** | `53.35` | `21.15` | `14.05` | `27.77` |
| `0.0522` | `1360.97` | `1001.64` | `0.4655` | `114.65` | `50.10` | `20.91` | `13.99` | `26.96` |
| `0.0525` | `1360.53` | `1000.45` | `0.2461` | `216.83` | `47.59` | `20.74` | `13.96` | `26.40` |
| `0.0526` | `1360.38` | `1000.06` | `0.0889` | **`599.31`** | `46.72` | `20.68` | `13.94` | `25.70` |
| `0.0527` | `1360.23` | `999.67` | `5.8430` | `0.00078` | `45.83` | `20.62` | `13.93` | `24.94` |
| `0.0600` | `1349.34` | `972.14` | `5.8457` | `0.00048` | `0.00048` | `14.71` | `12.72` | `0.0259` |

*(For the reviewer's exact `3.9 um` test cases, certified in 80-dps Arb with exact $\phi_2 \leftrightarrow \phi_2 + \pi$ half-cycle symmetry: $f=\sqrt{2}(\sqrt{0.94}\cos\theta-\sqrt{0.06}\sin 2\theta)$ has per-half-cycle cutoffs `(1355.29, 1007.08) eV`, $\mathcal{B}_{[990,1010]}/\mathcal{B}_0 = 47.65$, $\mathcal{B}_{[950,1050]}/\mathcal{B}_0 = 17.21$, $\mathcal{B}_{[900,1100]}/\mathcal{B}_0 = 11.25$, $\mathcal{A}_{[990,1010]}/\mathcal{A}_0 = 24.83$ [pointwise diagnostic `43.65x`]; $r_2 = 0.02, \phi_2 = \pi/2$ has cutoffs `(1405.13, 1177.42) eV` and $\mathcal{B}_{[950,1050]}/\mathcal{B}_0 = 4.47$; amplitude $a_2 = 0.02$ gives `1380.19 eV` and `1.10x`.)*

### B2. Caustic-Free Finite-Band and Uniform-Airy Optimization (`3.9 um`, $\eta = 0.5\,\eta_{\mathrm{crit}}$, 80-dps Arb Certified)

Parameterizing unit-energy waveforms as $f(\theta) = \sqrt{2}\big(\sqrt{1-\sum_{m>1}r_m}\cos\theta + \sum_{m>1}\sqrt{r_m}\cos(m\theta+\phi_m)\big)$, we optimize $\omega+2\omega$, $\omega+3\omega$, and $\omega+2\omega+3\omega$ independently under every caustic-free measure (`mono_1w` reference: $\mathcal{B}_{[990,1010]}=1.0201\times 10^{-5}$, $\mathcal{B}_{[950,1050]}=1.0288\times 10^{-5}$, $\mathcal{B}_{[900,1100]}=1.0567\times 10^{-5}$; quadrature convergence `160` vs `320` cells: `3.67e-13` for `mono`, `9.41e-7` for `rev_ex1`; uniform Airy vs short+long `[950,1050]` for `mono`: `0.142%`):

| Measure at `3.9 um` ($\eta = 0.5\,\eta_{\mathrm{crit}}$) | Best $\omega+2\omega$ (ratio / params / $E_{c,\pm}$) | Best $\omega+3\omega$ (ratio / params / $E_{c,\pm}$) | Best $\omega+2\omega+3\omega$ (ratio / params / $E_{c,\pm}$) | `1w+3w` vs `1w+2w` |
| :--- | :---: | :---: | :---: | :---: |
| Max cutoff (eV, caustic-free) | `1410.33` `(0.0132, 1.657)` `(1410, 1214)` | **`1815.86`** `(0.0477, 3.183)` `(1816, 1816)` | **`1827.53`** `(0.001, 0.049)` `(1828, 1765)` | `1w+3w` (`+405.5 eV`) |
| $\mathcal{B}_{[990,1010]}/\mathcal{B}_0$ (20 eV, short) | `64.70` `(0.0414, 1.943)` `(1348, 1010)` | `61.62` `(0.1800, 4.712)` `(1008, 1008)` | **`79.92`** `(0.061, 0.079)` `(1212, 1010)` | Near-tie (`1w+2w +5.0%`) |
| $\mathcal{A}_{[990,1010]}/\mathcal{A}_0$ (20 eV, Airy) | `31.37` `(0.0414, 1.943)` `(1348, 1010)` | **`31.59`** `(0.1800, 4.712)` `(1008, 1008)` | **`39.02`** `(0.061, 0.079)` `(1212, 1010)` | Near-tie (`1w+3w +0.7%`) |
| $\mathcal{B}_{[950,1000]}/\mathcal{B}_0$ (50 eV $<1$ keV) | `46.24` `(0.0463, 1.873)` `(1352, 1000)` | `44.94` `(0.2407, 4.441)` `(1000, 1000)` | **`60.70`** `(0.060, 0.080)` `(1173, 1001)` | Near-tie (`1w+2w +2.9%`) |
| $\mathcal{B}_{[950,1050]}/\mathcal{B}_0$ (100 eV, short) | `26.05` `(0.0386, 1.816)` `(1373, 1047)` | **`31.25`** `(0.1500, 4.712)` `(1049, 1049)` | **`54.15`** `(0.080, 0.040)` `(1302, 1047)` | **`1w+3w` (`1.20x`)** |
| $\mathcal{B}^{\mathrm{dip}}_{[950,1050]}/\mathcal{B}_0$ (He $1s$ dip.) | `24.84` `(0.0406, 1.829)` `(1368, 1035)` | **`30.17`** `(0.1800, 4.581)` `(1041, 1041)` | **`52.68`** `(0.080, 0.040)` `(1302, 1047)` | **`1w+3w` (`1.21x`)** |
| $\mathcal{B}^{\mathrm{s+l}}_{[950,1050]}/\mathcal{B}_0$ (short+long) | `13.30` `(0.0364, 1.868)` `(1369, 1049)` | **`15.14`** `(0.1500, 4.712)` `(1049, 1049)` | **`22.81`** `(0.080, 0.040)` `(1315, 1049)` | **`1w+3w` (`1.14x`)** |
| $\mathcal{A}_{[950,1050]}/\mathcal{A}_0$ (100 eV, Airy) | `13.24` `(0.0386, 1.816)` `(1373, 1047)` | **`14.70`** `(0.1544, 4.686)` `(1049, 1049)` | **`22.79`** `(0.080, 0.040)` `(1302, 1047)` | **`1w+3w` (`1.11x`)** |
| $\mathcal{B}_{[1000,1050]}/\mathcal{B}_0$ (50 eV $\ge 1$ keV) | `33.52` `(0.0351, 1.903)` `(1366, 1050)` | **`38.67`** `(0.1544, 4.686)` `(1049, 1049)` | **`57.70`** `(0.077, 0.040)` `(1287, 1051)` | **`1w+3w` (`1.15x`)** |
| $\mathcal{B}_{[1000,1100]}/\mathcal{B}_0$ (100 eV $\ge 1$ keV) | `17.46` `(0.0266, 1.963)` `(1372, 1089)` | **`26.13`** `(0.1400, 4.581)` `(1100, 1100)` | **`37.38`** `(0.060, 0.040)` `(1327, 1101)` | **`1w+3w` (`1.50x`)** |
| $\mathcal{B}_{[1000,1200]}/\mathcal{B}_0$ (200 eV $\ge 1$ keV) | `7.00` `(0.0175, 1.990)` `(1385, 1149)` | **`15.74`** `(0.1062, 4.441)` `(1200, 1200)` | **`23.69`** `(0.094, 0.056)` `(1372, 1199)` | **`1w+3w` (`2.25x`)** |
| $\mathcal{B}_{[900,1100]}/\mathcal{B}_0$ (200 eV, short) | `15.35` `(0.0342, 1.883)` `(1371, 1058)` | **`26.27`** `(0.0631, 3.403)` `(1744, 1744)` | **`43.67`** `(0.117, 0.080)` `(1267, 1100)` | **`1w+3w` (`1.71x`)** |
| $\mathcal{B}_{[950,1050]}/\mathcal{B}_0$ (both $E_c \ge 1100$ eV) | `10.96` `(0.0286, 1.808)` `(1389, 1101)` | **`26.87`** `(0.0624, 3.400)` `(1747, 1747)` | **`39.58`** `(0.114, 0.080)` `(1288, 1102)` | **`1w+3w` (`2.45x`)** |
| $\mathcal{P}_{\mathrm{pt}}/\mathcal{P}_0$ (both $E_c \ge 1100$ eV) | `10.64` `(0.0286, 1.808)` `(1389, 1101)` | **`27.06`** `(0.0611, 3.403)` `(1748, 1748)` | **`38.63`** `(0.086, 0.036)` `(1391, 1106)` | **`1w+3w` (`2.54x`)** |

Three revised findings replace our withdrawn Revision-1 ranking:
1. **Two-color ranking is bandwidth-sensitive only near the cutoff, and flips to $\omega+3\omega$ across all broadband, higher-energy, dipole, Airy, and plateau measures:** In narrow cutoff-hugging bands touching `1 keV` (`[990, 1010]` eV short-only: `64.70x` vs `61.62x`; Airy `[990, 1010]`: `31.37x` vs `31.59x`; `[950, 1000]`: `46.24x` vs `44.94x`), $\omega+2\omega$ and $\omega+3\omega$ sit within `0.7–5.0%` (near-ties — we claim no universal ordering there). Across **all 11 remaining finite measures** (`[950,1050]`, `[900,1100]`, `[1000,1050]`, `[1000,1100]`, `[1000,1200]`, He $1s$ dipole-weighted, short+long, uniform Airy `[950,1050]` and `[990,1010]`, and both `>=1100 eV` plateau metrics), odd-symmetric $\omega+3\omega$ outperforms $\omega+2\omega$ by **`1.01x`–`2.54x`**, because both half-cycles contribute symmetrically (and in the plateau, flat-top shaping raises $I_{\mathrm{avg}}/I_0$ to `1.22x`).
2. **Three-color $\omega+2\omega+3\omega$ outperforms both two-color families on every tested measure:** Combining $2\omega$ (single-half-cycle ionization gating) with $3\omega$ (crest-factor suppression maintaining $I_{\mathrm{avg}}$ and cutoff) raises certified lower bounds to **`79.92x`** (`[990,1010]`), **`54.15x`** (`[950,1050]`), **`52.68x`** (dipole), **`43.67x`** (`[900,1100]`), **`39.58x`** (plateau $\ge 1100\,\mathrm{eV}$), and **`22.79x`** (Airy `[950,1050]`), as well as cutoff **`1827.53 eV`** at `3.9 um`.
3. **Cutoff dominance & wavelength threshold (caustic-free):** Odd-symmetric flat-top $\omega+3\omega$ (`crest = 1.2249`, `r3 = 0.0477, phi3 = 3.183 rad`) reaches **`1815.86 eV`** at `3.9 um` (vs `1410.33 eV` for `1w+2w`) and breaks `1 keV` at **`3.0 um`** (**`1182.90 eV`**, `1w+2w+3w`: `1191.26 eV`, vs `923.48 eV` max `1w+2w` and `892.82 eV` mono). At `2.0 um`, optimized `1w+2w` (`489.17 eV`) and `1w+3w` (`620.05 eV`) remain below `1 keV`.
4. **Honest scope caveat:** Reported optimization winners are Arb-certified lower bounds from finite 2D/4D grid + multi-start coordinate-descent searches (not rigorous global optimality certificates over continuous $(r_2, \phi_2, r_3, \phi_3)$; e.g., `1w+3w` at `r3=0.1544` from the Airy search gives `B[950,1050] = 31.67x`, slightly above the `r3=0.1500` grid-refined point `31.25x`). Multicolor yield gains also require preserving sub-cycle phases across the gas medium (constrained by Theorem 5) and reflect a semiclassical single-atom model rather than full 3D-TDSE propagation.

---

## Theorem 3 — Macroscopic Phase Matching, Constant-1999 Saturation, and Capillary Geometry

**Code & data:** `scripts/prove_theorem_3.py` $\to$ `data/results_t3.json`.

### Exact Symbolic & Numerical Results

1. **Exact critical ionization (including neutral depletion $1 - \eta_{\mathrm{fe}}$).** Setting $\Delta k_{\mathrm{at}} + \Delta k_{\mathrm{fe}} = 0$ gives $(1-\eta)A - \eta = 0$ where $A = \frac{m_e\omega^2}{e^2}(\alpha_0 - \alpha_q)$, so

   $$\eta_{\mathrm{crit}}^{\mathrm{exact}} = \frac{A}{1 + A}.$$

   This matches Popmintchev et al. (2009, `arXiv:2404.01325`, p. 8) identically, while Weissenbilder et al. (2022, `arXiv:2202.08202`, Eq. (20)) omits the $(1-\eta)$ factor (`5.76%` shift for Ar $q=23$ at $810\,\mathrm{nm}$, `< 0.11%` for He at $1\,\mathrm{keV}$).

2. **Exact Constant (1999) absorption-limited build-up.** SymPy certifies that

   $$Y(\ell, \kappa) = \frac{1}{L_{\mathrm{abs}}^2}\left|\int_0^L e^{-(L-z)/(2L_{\mathrm{abs}}) + i\Delta k\, z}\,dz\right|^2 = \frac{2e^{-\ell/2}\big(\cosh(\ell/2) - \cos(\kappa\ell)\big)}{\kappa^2 + \tfrac{1}{4}}$$

   with $\ell = L/L_{\mathrm{abs}}$ and $\kappa = \Delta k\,L_{\mathrm{abs}} = \pi L_{\mathrm{abs}}/L_c$. At $\kappa = 0$, $\lim_{\kappa\to 0} Y(\ell, \kappa) = 4(1 - e^{-\ell/2})^2$ (`0.6035` of saturation at $L = 3 L_{\mathrm{abs}}$, `0.8426` at $5 L_{\mathrm{abs}}$, `0.9029` at $6 L_{\mathrm{abs}}$). For finite $L_c$, $\partial Y/\partial \ell = 0$ yields the exact transcendental condition

   $$e^{-\ell/2} = \cos(\kappa\ell) + 2\kappa\sin(\kappa\ell),$$

   giving `L_opt/L_abs = 0.9181` ($L_c=L_{\mathrm{abs}}$), `1.7220` ($2L_{\mathrm{abs}}$), **`3.1353`** ($4L_{\mathrm{abs}}$, reproducing Weissenbilder 2022 Fig. 6 $\varsigma \approx 3$), `3.7803` ($5L_{\mathrm{abs}}$), `5.5718` ($8L_{\mathrm{abs}}$), `6.6906` ($10L_{\mathrm{abs}}$), and `11.9222` ($20L_{\mathrm{abs}}$).

3. **Gas selection at `1.0 keV` (NIST X-ray Mass Attenuation).** Helium achieves $\mu/\rho = 60.84\,\mathrm{cm^2/g}$ ($\sigma_{\mathrm{abs}} = 4.0437\times 10^{-22}\,\mathrm{cm^2}$), compared to Ne `7409 cm^2/g` (**`613.96x` higher cross section**, above the Ne K-edge) and Ar `3184 cm^2/g` (**`522.32x` higher cross section**). Combined with the highest ionization potential (`24.587 eV`), He is unambiguously optimal for phase-matched `1.0 keV` HHG.

4. **Waveguide phase-matching pressure and Marcatili–Schmeltzer (1964) loss.** Balancing $\Delta k_{\mathrm{wg}} = -q u_{11}^2\lambda/(4\pi a^2)$ against $\Delta k_{\mathrm{at}} + \Delta k_{\mathrm{fe}}$ yields the exact Popmintchev scaling

   $$p_{\mathrm{wg}}\,a^2 = \frac{u_{11}^2\lambda^2\epsilon_0 k_B T}{4\pi^2(\alpha_0 - \alpha_q)(1 - \eta/\eta_{\mathrm{crit}})} \propto \lambda^2.$$

   For fused-silica capillaries (Malitson 1965 / Tan 1998 refractive index $\nu(\lambda)$), the power $1/e$ attenuation length is $L_{\mathrm{loss}} = \frac{4\pi^2 a^3}{u_{11}^2 \lambda^2 \operatorname{Re}[(\nu^2+1)/\sqrt{\nu^2-1}]}$. At reference $a = 75\,\mu\mathrm{m}$, $\eta = 0.85\,\eta_{\mathrm{crit}}$, `1.0 keV` in He:

| $\lambda$ ($\mu\mathrm{m}$) | $\eta_{\mathrm{crit}}^{\mathrm{exact}}$ (%) | $p_{\mathrm{wg}}$ (bar) | $L_{\mathrm{abs}}$ (mm) | $L_{\mathrm{loss}}^{\mathrm{EH11}}$ (mm) | $L_{\mathrm{loss}}/L_{\mathrm{abs}}$ | $L_D/L_{\mathrm{abs}}$ | $a_{\max}$ (`5 mJ, 30 fs`, $\mu\mathrm{m}$) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1.6` | `0.11249` | `7.118` | `143.89` | `379.75` | `2.639` | `0.0147` | `136.81` |
| `2.0` | `0.07200` | `11.126` | `92.06` | `242.52` | `2.634` | `0.0184` | `171.02` |
| `3.0` | `0.03200` | `25.041` | `40.90` | `106.91` | `2.614` | `0.0276` | `256.53` |
| `3.9` | `0.01894` | `42.325` | `24.20` | `62.44` | `2.580` | `0.0359` | `333.48` |

   Because $L_D/L_{\mathrm{abs}} = 0.015\text{–}0.036 \ll 1$, plasma defocusing strongly reshapes free-space focused beams at `1 keV`, motivating guided geometries (`arXiv:2403.19535`). Furthermore, at $a = 75\,\mu\mathrm{m}$, unstructured fused-silica loss $L_{\mathrm{loss}} = 2.58 L_{\mathrm{abs}}$ is marginal relative to $3 L_{\mathrm{abs}}$; expanding the capillary radius toward $a_{\max}$ (Theorem 4) or adopting low-loss anti-resonant hollow-core fiber (`arXiv:2504.01112`) directly alleviates mid-IR attenuation.

5. **Phase-matching cutoff wavelength scaling.** Solving $\eta_{\mathrm{fe}}(I_{\mathrm{mac}}(\lambda), 30\,\mathrm{fs}) = \eta_{\mathrm{crit}}(\lambda)$ across $\lambda \in [0.8, 4.5]\,\mu\mathrm{m}$ in He gives log-log slope **`p_eff = 1.6286660`**, recovering Popmintchev et al. (2009) $h\nu_{\mathrm{PM}} \propto \lambda^{1.6\text{–}1.7}$ from first principles.

---

## Theorem 4 — Multicolor Forward Maxwell Scale Invariance and Yield Leverage

**Code & data:** `scripts/prove_theorem_4.py` $\to$ `data/results_t4.json`.

### Proof

For the coupled moving-frame Forward Maxwell Equation governing any multicolor driver superposition $\hat{\mathcal{E}} = \sum_{m=1}^M \hat{\mathcal{E}}_m$ and generated harmonic $\hat{\mathcal{E}}_q$, SymPy certifies exact invariance under $(r, z, \rho, a_{\mathrm{wg}}, \varepsilon_{\mathrm{in}}, \varepsilon_q, \Gamma_q) \mapsto (\eta r, \eta^2 z, \rho/\eta^2, \eta a_{\mathrm{wg}}, \eta^2 \varepsilon_{\mathrm{in}}, \eta^2 \varepsilon_q, \Gamma_q)$:
- $\partial_z \to \eta^{-2}\partial_z$, $\nabla_\perp^2 \to \eta^{-2}\nabla_\perp^2$, $\rho \to \eta^{-2}\rho$, $\rho d_{\mathrm{NL}}[E] \to \eta^{-2}\rho d_{\mathrm{NL}}[E]$, and $\Delta k_{\mathrm{wg}} \propto a^{-2} \to \eta^{-2}\Delta k_{\mathrm{wg}}$ (relative exponents all `0`).
- **Symmetry-breaking terms** relative to $\partial_z$:
  - Marcatili capillary loss $\alpha_{\mathrm{wg}} \propto \lambda^2/a^3 \to \eta^{-3}$ (relative exponent **`-1`**): **up-scaling improves transmission!** Doubling $\eta$ (`5 mJ` $\to$ `20 mJ`, $a = 75 \to 150\,\mu\mathrm{m}$, $p = 42.33 \to 10.58\,\mathrm{bar}$) halves $L_{\mathrm{med}}/L_{\mathrm{loss}}$ identically (`1.1628 -> 0.5814`, verified in C++17 to machine precision).
  - Three-body/avalanche ionization $\propto \rho^2 \to \eta^{-4}$ (relative exponent **`-2`**): suppressed quadratically on up-scaling.
- **Saturated absorption-limited yield:** $\rho^2 |d_q|^2 L_{\mathrm{abs}}^2 = |d_q|^2 / \sigma_{\mathrm{abs}}^2$ (gas density $\rho$ cancels identically once $L \ge 3 L_{\mathrm{abs}}$).
- **Wavelength-reduction yield leverage bound from Theorem 1:** Using $\lambda_S/\lambda_1 = \kappa_S^{-1/2}$ and single-atom scaling $\lambda^{-x}$ ($x = 5.5$, Tate et al. 2007), pure cutoff-extension wavelength reduction contributes only `1.222x` ($\{1,3\}$), `1.407x` ($\{1,2\}$), `1.654x` ($\{1,2,3\}$), `1.824x` ($\{1,2,3,4\}$), and at most **`2.436x`** at the global $L^2$ bound $4\pi^2/9$. Thus, large (`10x–100x`) multicolor enhancements near `1 keV` arise predominantly from **sub-cycle ionization selectivity and trajectory control (Theorem 2)**, not from cutoff-shift wavelength reduction.

---

## Theorem 5 — Multicolor Co-Propagation Dephasing No-Go Ratio and Dual-Phase-Matched Modal Locking

**Code & data:** `scripts/prove_theorem_5.py` $\to$ `data/results_t5.json`.

### Part A — Collinear Fundamental-Mode Dephasing No-Go Ratio

For any commensurate color $m\omega$ ($m > 1$) co-propagating with $\omega$ in the same fundamental mode $\mathrm{EH}_{11}$ (or a matched Gaussian focus), SymPy proves that **all three dispersion slips carry the same strictly positive sign**:

$$\Delta k_{\mathrm{fe}}^{(1,m)} = \frac{m^2-1}{m}\frac{\omega_p^2}{2c\omega} > 0, \qquad \Delta k_{\mathrm{wg}}^{(1,m)} = \frac{m^2-1}{m}\frac{u_{11}^2\lambda}{4\pi a^2} > 0, \qquad \frac{d}{dz}\big[(m-1)\arctan(z/z_R)\big] = \frac{(m-1)z_R}{z^2+z_R^2} > 0,$$

and normal neutral gas dispersion $\Delta k_{\mathrm{at}}^{(1,m)} > 0$ also adds constructively. Evaluating $L_{\mathrm{deph}}^{(1,m)} = \pi / \Delta k^{(1,m)}$ at the keV phase-matching condition ($\Delta k_{\mathrm{at}} + \Delta k_{\mathrm{fe}} + \Delta k_{\mathrm{wg}} = 0$) cancels density $\rho$, pressure $p$, and capillary radius $a$, giving a **universal pressure- and radius-invariant no-go ratio** (up to $< 0.8\%$ neutral dispersion correction):

$$\mathcal{R}_m \equiv \frac{L_{\mathrm{deph}}^{(1,m)}}{L_{\mathrm{abs}}(\hbar\omega_q)} \approx \frac{m}{m^2 - 1}\,\frac{\epsilon_0 \lambda\,\sigma_{\mathrm{abs}}(\hbar\omega_q)}{\alpha_0 - \alpha_q}.$$

At `1.0 keV` in He ($a = 75\,\mu\mathrm{m}$, $\eta = 0.85\,\eta_{\mathrm{crit}}$):

| $\lambda$ ($\mu\mathrm{m}$) | $m$ | $\mathcal{R}_m$ exact | $\mathcal{R}_m$ analytic | Neutral shift (%) | Noncollinear $L_{\mathrm{ov}}/L_{\mathrm{abs}}$ | GVM (30 fs) $L_{\mathrm{GVM}}/L_{\mathrm{abs}}$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1.6` | `2` | `0.01663` | `0.01668` | `-0.27%` | `0.01834` | `0.3796` |
| `1.6` | `3` | `0.00931` | `0.00938` | `-0.73%` | `0.01681` | `0.3249` |
| `2.0` | `2` | `0.02082` | `0.02085` | `-0.17%` | `0.02295` | `0.3780` |
| `2.0` | `3` | `0.01168` | `0.01173` | `-0.47%` | `0.02105` | `0.3219` |
| `3.0` | `2` | `0.03127` | `0.03129` | `-0.08%` | `0.03445` | `0.3765` |
| `3.0` | `3` | `0.01757` | `0.01760` | `-0.21%` | `0.03162` | `0.3190` |
| `3.9` | `2` | **`0.04067`** | `0.04068` | `-0.05%` | `0.04480` | `0.3760` |
| `3.9` | `3` | **`0.02286`** | `0.02288` | `-0.12%` | `0.04113` | `0.3180` |

Applied to Chang (2019, `arXiv:1904.10233`, $8\,\mu\mathrm{m} + 800\,\mathrm{nm}$, $m=10$, `4.0 keV` NIST He $\mu/\rho = 0.9329\,\mathrm{cm^2/g}$), $\mathcal{R}_{10} = \mathbf{0.0001941}$ ($< 0.02\%$ of one absorption length). Even canceling $\Delta k^{(1,m)}$ with a noncollinear angle $\theta_m$ leaves transverse overlap $L_{\mathrm{ov}}/L_{\mathrm{abs}} = 0.017\text{–}0.045 \ll 1$. Thus **collinear fundamental-mode $\omega + 2\omega$ or $\omega + 3\omega$ synthesis cannot preserve its optimal waveform phase across a single $1\,\mathrm{keV}$ absorption length in He**.

### Part B — Dual-Phase-Matched Modal-Dispersion Locking ($\mathrm{EH}_{11}(\omega) + \mathrm{EH}_{1n}(m\omega)$)

If instead the $m\omega$ harmonic propagates in a higher-order hybrid mode $\mathrm{EH}_{1n}$ with $u_{1n} > m u_{11}$ (Bessel roots computed to 150 dps: $u_{11} = 2.40482556$, $u_{12} = 5.52007811$, $u_{13} = 8.65372791$, $u_{14} = 11.79153444$), the mixed waveguide dispersion slip $\frac{\lambda}{4\pi a^2}(m u_{11}^2 - u_{1n}^2/m)$ turns **strictly negative** and cancels the positive plasma slip at the exact ionization fraction $f = \eta/\eta_{\mathrm{crit}}$:

$$f_{\mathrm{lock}}(m, n) = \frac{u_{1n}^2 - m^2 u_{11}^2}{u_{1n}^2 - u_{11}^2}.$$

| $m$ | Mode | $f_{\mathrm{lock}}$ analytic | $f_{\mathrm{lock}}$ exact (`3.9 um`) | Loss ratio (const. $\nu$ / exact $\nu$) | $L_{\mathrm{loss}}^{\mathrm{EH1n}}$ (`a=75`, mm) | $p_{\mathrm{wg}}$ (`75 um`, bar) | $L_{\mathrm{abs}}$ (mm) | $a_{\min}(L_{\mathrm{loss}}=L_{\mathrm{abs}})$ ($\mu\mathrm{m}$) | Core frac. $u_{11}/u_{1n}$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `2` | $\mathrm{EH}_{12}$ | `0.297250` | `0.296853` | `1.317x / 1.289x` | `48.43` | `9.029` | `113.44` | `175.67` | `0.4357` |
| `2` | $\mathrm{EH}_{13}$ | `0.748935` | `0.748815` | `3.237x / 3.168x` | `19.71` | `25.275` | `40.53` | `154.23` | `0.2779` |
| `3` | $\mathrm{EH}_{13}$ | `0.330493` | `0.329600` | `1.439x / 1.404x` | `44.49` | `9.470` | `108.16` | `182.35` | `0.2779` |
| `3` | $\mathrm{EH}_{14}$ | `0.652810` | `0.652369` | `2.671x / 2.606x` | `23.96` | `18.263` | `56.09` | `175.56` | `0.2039` |

Remarkably, $f_{\mathrm{lock}}(2,2)$ and $f_{\mathrm{lock}}(3,3)$ lie within `3.3%` of $\eta_{\mathrm{crit}}$. At their midpoint **`f_mid = 0.313227`** ($p_{\mathrm{wg}} = 9.244\,\mathrm{bar}$, $L_{\mathrm{abs}} = 110.80\,\mathrm{mm}$ at $a = 75\,\mu\mathrm{m}$), the **lossless** 3-color phase-locked dephasing lengths are `L_deph(1,2) = 193.50 mm` (`1.746 L_abs`) and `L_deph(1,3) = 103.70 mm` (`0.936 L_abs`), a `40.945x` dephasing-length ratio over collinear $\mathrm{EH}_{11}$ $m=3$ (`0.0229 L_abs`).

**Capillary attenuation at $a = 75\,\mu\mathrm{m}$ and radius scaling.** As noted in Theorem 3, at `3.9 um` and $a = 75\,\mu\mathrm{m}$ the fused-silica Marcatili–Schmeltzer power $1/e$ attenuation lengths (using exact Sellmeier $\nu(\lambda/m)$: `1.3924` at `3.9 um`, `1.4388` at `1.95 um`, `1.4469` at `1.30 um`) are:
- $L_{\mathrm{loss}}^{\mathrm{EH11}}(\omega) = \mathbf{62.44\,\mathrm{mm}}$ (`0.5635 L_abs`),
- $L_{\mathrm{loss}}^{\mathrm{EH12}}(2\omega) = \mathbf{48.43\,\mathrm{mm}}$ (`0.4371 L_abs`),
- $L_{\mathrm{loss}}^{\mathrm{EH13}}(3\omega) = \mathbf{44.49\,\mathrm{mm}}$ (`0.4015 L_abs`).

All three are **shorter** than $L_{\mathrm{abs}} = 110.80\,\mathrm{mm}$ and the lossless locked lengths (`193.50 mm`, `103.70 mm`), so capillary attenuation — not dephasing — limits the usable interaction length at $a = 75\,\mu\mathrm{m}$:
- Truncated at $L_{\min} = \min(L_{\mathrm{deph}}, L_{\mathrm{loss}}) = 44.49\,\mathrm{mm}$ (`0.4015 L_abs`), the usable-length gain over collinear $\mathrm{EH}_{11}$ $m=3$ (`0.0229 L_abs`) is **`17.57x`** (not `40.95x`), and the harmonic-mean effective length $L_{\mathrm{eff}} = (L_{\mathrm{deph}}^{-1} + L_{\mathrm{loss}}^{-1})^{-1}$ gives `38.74 mm` (`0.350 L_abs`, $2\omega$) and `31.13 mm` (`0.281 L_abs`, $3\omega$), a **`12.40x`** gain.
- Using the exact attenuated build-up integral $Y_{\mathrm{att}}(L)/4 = \frac{1}{4L_{\mathrm{abs}}^2}\left|\int_0^L e^{-(L-z)/(2L_{\mathrm{abs}}) - p_{\mathrm{nl}} z/(2L_{\mathrm{loss}})}\,dz\right|^2$ at $L = L_{\mathrm{loss}}^{\mathrm{EH13}} = 44.49\,\mathrm{mm}$ yields `Y/4 = 0.02015` for $p_{\mathrm{nl}} = 1$ (**`156.0x`** vs collinear `0.0001291`) and `0.00580` for $p_{\mathrm{nl}} = 4$ (**`44.94x`**). Because keV cutoff harmonics drop even faster than $I^2$ once driver intensity falls, restricting driver loss to $\le 10\%$ ($L_{10\%} = -\ln(0.9)\,L_{\mathrm{loss}}^{\mathrm{EH13}} = 4.69\,\mathrm{mm} = 0.0423\,L_{\mathrm{abs}}$) leaves only a **`1.85x`** length gain (`2.76x` in $Y_{\mathrm{att}, p_{\mathrm{nl}}=4}$) at $a = 75\,\mu\mathrm{m}$.

Because $p_{\mathrm{wg}} \propto a^{-2}$, $L_{\mathrm{abs}} \propto a^2$, and $L_{\mathrm{deph}} \propto a^2$, while $L_{\mathrm{loss}} \propto a^3$, the loss-to-absorption ratio scales **linearly** with capillary radius ($L_{\mathrm{loss}}/L_{\mathrm{abs}} \propto a$) at a pulse-energy cost $E_{\mathrm{req}} \propto a^2$ (evaluated at `30 fs` FWHM and `w0 = 0.6435 a` for the mono `1 keV` intensity baseline from Theorem 3):

| Regime (`3.9 um`, $f_{\mathrm{mid}} = 0.3132$) | Radius $a$ ($\mu\mathrm{m}$) | $p_{\mathrm{wg}}$ (bar) | $L_{\mathrm{abs}}$ (mm) | $L_{\mathrm{deph}}^{(1,2)}$ / $L_{\mathrm{deph}}^{(1,3)}$ (mm) | $L_{\mathrm{loss}}^{\mathrm{EH11}}$ / $L_{\mathrm{loss}}^{\mathrm{EH13}}$ (mm) | $L_{\min}/L_{\mathrm{abs}}$ | $Y_{\mathrm{att}, p=4}(L_{\min})/4$ | $E_{\mathrm{req}}$ (`30 fs`, mJ) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Reference | `75.00` | `9.244` | `110.80` | `193.50 / 103.70` | `62.44 / 44.49` | `0.4015` | `0.00580` | `0.253` |
| $L_{\mathrm{loss}}^{\mathrm{EH11}} = L_{\mathrm{abs}}$ | `133.10` | `2.935` | `348.95` | `609.41 / 326.58` | `348.95 / 248.62` | `0.7125` | `0.01499` | `0.796` |
| $L_{\mathrm{loss}}^{\mathrm{EH13}} = L_{\mathrm{deph}}^{(1,3)}$ | `174.83` | `1.701` | `602.07` | `1051.5 / 563.47` | `790.84 / 563.47` | **`0.9359`** | `0.02249` | `1.374` |
| $L_{\mathrm{loss}}^{\mathrm{EH13}} = L_{\mathrm{abs}}$ | `186.81` | `1.490` | `687.40` | `1200.5 / 643.33` | `964.79 / 687.40` | **`0.9359`** | `0.02480` | `1.569` |
| $L_{\mathrm{loss}}^{\mathrm{EH12}} = L_{\mathrm{deph}}^{(1,2)}$ | `299.64` | `0.579` | `1768.6` | `3088.7 / 1655.2` | `3981.7 / 2836.9` | **`0.9359`** | `0.04446` | `4.037` |
| $a_{\max}$ (`5 mJ, 30 fs`) | `333.48` | `0.468` | `2190.7` | `3825.8 / 2050.2` | `5488.8 / 3910.7` | **`0.9359`** | `0.04943` | `5.000` |
| $L_{\mathrm{loss}}^{\mathrm{EH13}} = 3 L_{\mathrm{abs}}$ | `560.42` | `0.166` | `6186.6` | `10804 / 5789.9` | `26049 / 18560` | **`0.9359`** | `0.07363` | `14.12` |

Thus, the full `0.9359 L_abs` locked length becomes shorter than $L_{\mathrm{loss}}^{\mathrm{EH13}}$ at $a \ge 174.83\,\mu\mathrm{m}$ (`p_wg = 1.70 bar`, `E_req = 1.37 mJ` at `30 fs`, well within `a_max = 333.5 um` at `5 mJ`), and $L_{\mathrm{loss}}^{\mathrm{EH13}} = L_{\mathrm{abs}}$ at $a = 186.81\,\mu\mathrm{m}$ (`p_wg = 1.49 bar`, `L_abs = 68.7 cm`, `E_req = 1.57 mJ`), at the practical trade-off of sub-meter to multi-meter waveguide lengths and lower pressure (motivating low-loss anti-resonant hollow-core fibers, `arXiv:2504.01112`).

**Caveat:** On-axis modal locking also introduces radial Bessel amplitude variation $J_0(u_{1n} r/a)$ (with first node at $r/a = u_{11}/u_{1n}$); full 3D Maxwell–TDSE propagation is required to quantify radial yield integration.

---

## References (Primary Sources Directly Verified)

1. `arXiv:2604.15085` — *Roadmap on Attosecond Science* (16 Apr 2026); Sec. 1 (pp. 11–14), Sec. 4 (pp. 25–29), Sec. 10 (pp. 55–57).
2. `arXiv:2403.19535` — Popmintchev et al., *Science* 336(6086), 1287–1291 (2012).
3. `arXiv:2404.01325` — Popmintchev et al., *PNAS* 106(26), 10516–10521 (2009).
4. `arXiv:2202.08202` — Weissenbilder et al., *Nat. Rev. Phys.* 4, 713–722 (2022).
5. `arXiv:1509.01369` — Heyl et al., *Optica* 3(1), 75–81 (2016).
6. `arXiv:1308.5510` — Haessler et al., *Phys. Rev. X* 4, 021028 (2014).
7. `arXiv:1904.10233` — Chang, *Enhancing keV high harmonic signals generated by long-wave infrared lasers* (2019).
8. `arXiv:2504.01112` — Morrill et al., *Soft X-ray HHG in an anti-resonant hollow core fiber driven by a 3 µm ultrafast laser* (2025).
9. `arXiv:2504.16928` — Troß et al., *Enhancing HHG in two-color laser fields* (2025).
10. NIST X-ray Mass Attenuation (`z02.html`, `z10.html`, `z18.html`); NIST ASD (`He I`, `Ne I`, `Ar I`); Mansfield & Peck (1969), *JOSA* 59, 199; Börzsönyi et al. (2008), *Appl. Opt.* 47, 4856; Peck & Fisher (1964), *JOSA* 54, 1362; Malitson (1965), *JOSA* 55, 1205 / Tan (1998); Jin et al. (2014), *Nat. Commun.* 5, 4003 (`PMID 24873949`); Shim & Chang (2025), *Opt. Express* 33, 31465 (`PMID 40733922`); Chipperfield et al. (2009), *Phys. Rev. Lett.* 102, 063003 (`DOI 10.1103/PhysRevLett.102.063003`, `PMID 19257585`, open PubMed abstract verified via NCBI E-utilities; full text not accessed).
