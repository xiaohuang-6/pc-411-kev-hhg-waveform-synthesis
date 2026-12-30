# PC-411 Research & Verification Log

Chronological log of sources, Slurm jobs, caught bugs, and verification checks.

## Sources & Primary Data

- Problem card `PC-411` (`PC-000411`) read from `gradeA_new100/queue_100.json` and `problems_index_live.json`.
- Live collision check on `OpenRSI-Foundation/physics-commons` (`--state all`) returned zero prior `PC-411` / `PC-000411` submissions.
- Downloaded primary open-access PDFs/HTMLs to private `0700` scratch (never redistributed or committed): `arXiv:2604.15085`, `2403.19535`, `2404.01325`, `2202.08202`, `1509.01369`, `1308.5510`, `1904.10233`, `2504.01112`, `2504.16928`, `2507.01537`, `2507.04550`. Dropped `ncomms5003.html` immediately upon HTTP `503` (zero bypass attempts); verified `Jin et al. 2014` (`PMID 24873949`) and `Shim & Chang 2025` (`PMID 40733922`) via NCBI E-utilities instead.
- `henke.lbl.gov` timed out (`HTTP 522`); switched to `physics.nist.gov` X-ray Mass Attenuation (`z02`, `z10`, `z18`) and NIST ASD ionization energies (`He I`, `Ne I`, `Ar I`), plus CC0 `polyanskiy/refractiveindex.info-database` Sellmeier YAMLs (`Mansfield & Peck 1969`, `Borzsonyi et al. 2008`, `Peck & Fisher 1964`, `Malitson 1965 / Tan 1998`).

## Slurm Job Ledger (`-A m5446 -C cpu -q shared -c 2 --mem=1905M`, zero GPU)

- `64115135` (`pc411_gs`): Ghostscript `txtwrite` extraction of `2604.15085.pdf` (`731 KB`).
- `64115205` (`pc411_gs2`, packed onto `-q debug` `64116092`): Ghostscript extraction of 8 remaining PDFs (`RC=0`, `12s`).
- `64116211` (`pc411_t1t5`, packed onto `64116985`): Caught T1 `solve_mono_arb()` ball-radius `[+/- 9.42e-73]` vs `< 1e-75`.
- `64117058` (`pc411_t1t5`, packed onto `64117172`): T1 Newton passed; caught `gram_optimize` ball-radius `[+/- 5.04e-71]` vs `< 1e-72`.
- `64117262` (`pc411_t1t5`, packed onto `64117293`): `T1 PASS`; caught 4-site tuple-unpack typo `_, fm, am, xm = eval_field_and_vec(...)` in T2.
- `64117466` (`pc411_t1t5`, packed onto `64117601`): `T1 PASS`; T2 produced full physical table; caught `ionization_penalty_ok` pre-run threshold (`6.09x` vs `> 10` for `two_1_2`).
- `64117739` (`pc411_t1t5`): `T1 PASS`, `T2 PASS` (including `t1_opt_1w_2w_timerev`); caught `sp.rewrite` -> `.rewrite(sp.exp)` in T3.
- `64118149` (`pc411_t1t5`, packed onto `64118804`): `T1 PASS`, `T2 PASS`; T3 computed `p_eff = 1.6287`, `L_opt(4 L_abs) = 3.1353 L_abs`, `L_D/L_abs = 0.0359`; caught `lloss_ok > 5` pre-run threshold (`2.580` at `a=75 um`).
- `64118980` (`pc411_t3t5`, packed onto `64119051`): `T3 PASS`, `T4 PASS`; caught `u_14` Bessel series ball-radius `0e-67` vs `< 1e-70` in T5.
- `64119122` (`pc411_t5aud`): T5 produced full table (`40.945x` 3-color modal lock gain); caught `R_neutral_shift_pct < 0.5%` pre-run threshold (`-0.73%` at `1.6 um m=3`).
- `64119312` (`pc411_t5aud`, packed onto `64119345`): `T5 PASS`, zero-warning ISO C++17 crosscheck passed, `AUDIT PASS` (`13` calculated, `3` flagged, `19` manual) (`RC=0`, `6s`).

## Caught & Documented Bugs (Honest Audit)

1. Preliminary Python scratch probe: sign error in `b = -(-tau/(ik) + (e^{ik tau}-1)/k^2)` (fixed to `-`) and `sin`/`cos` mismatch in `mono_tr`; unit bug `60.84 * 1e-4 * m_he` missing `1000 g/kg` (fixed to `6.084 * m_he`).
2. `python-flint 0.9.0` API catches: `(-qk).atan2(pk)` -> `arb.atan2(-qk, pk)`; `arb % arb` -> `arb_mod`; `max(arb_gen)` -> explicit loop; `min(arb, arb)` -> ternary.
3. GNU `<cmath>` `M_E` macro collision in `scripts/crosscheck.cpp` -> renamed to `MASS_E`.
4. Pre-run physics self-audit catches: `I_avg_eta` in `prove_theorem_2.py` needed factor `2` (`I_avg = 2 * E_rms^2 * I_au`); Marcatili–Schmeltzer power $1/e$ length in T3, T4, and `crosscheck.cpp` needed `4*pi^2` (not `2*pi^2`).
5. SymPy T3 checks: `Y_pm_limit` needed `.rewrite(sp.exp)`, and `dY` prefactor is `1*exp(-ell/2)` (not `2`).
6. Cross-check alignment: `prove_theorem_4.py` omitted the `0.107%` X-ray `alpha_q` dispersion term included in T3, T5, and `crosscheck.cpp` (`1.16157` vs `1.16281`); fixed so T4 matches C++17 to machine/rounding precision. Upgraded `crosscheck.cpp` `gl64_l2_check()` from midpoint rule (`1.25e-5`) to composite Simpson rule (exact for cubic polynomials).
7. Print-truncation catch: `P/P0 = 2.431023e-6` looked like `2.431` when sliced to `[:8]`; switched T2 summary line to print full scientific strings.
8. Literature audit catch: Constant (1999) `L=3 L_abs, L_c=5 L_abs` gives exact `Y(3,5)/4 = 0.4605` (vs `Y(3,inf)/4 = 0.6035` and heuristic `>0.5`, which requires `L_c >= 5.25 L_abs`).

## Final Verification Gate

- Slurm job `64119498` (`pc411_gate`, packed onto `-q debug` `64119997`, `RC=0`, `82s`, empty stderr):
  - `DOUBLE_RUN_BYTE_IDENTICAL=PASS` across `results_t1..t5.json`, `audit_report.json`, and `crosscheck_out.txt`.
  - `CPP17_WERROR_CROSSCHECK: PASS (byte-identical)` (`g++ -std=c++17 -O2 -Wall -Wextra -Wpedantic -Werror`).
  - `TAMPER_TESTS: 28/28 rejected`.
  - `MANIFEST: PASS` (`24` files, `pc-manifest/1`, SHA-256).
  - `CHECK_OUTPUT_EXACT=PASS`.
  - `OPTIMIZE_REFUSAL=PASS` (`python3 -O` rc=`1`, `PYTHONOPTIMIZE=1` rc=`2`).
  - `PYC_COUNT: 0`, `PDF_TEX_COUNT: 0`.
- `README.md` / `proof.md` / `log.md` updated cleanly (re-hashed `manifest.json` + fresh remote `clean-clone` `./verify.sh` check before issue POST).

## Revision 1 (`pc-intake:revision-1`, Comment `8199988532`)

Addressed all three reviewer points against primary sources (including open NCBI E-utilities PubMed abstract `PMID 19257585` for Chipperfield et al., *PRL* 102, 063003, 2009; full text not accessed):

1. **Theorem 2 — Ionization-constrained `(r_m, phi_m)` optimization:** Retained the 8 initial waveforms explicitly as a diagnostic set, certified both reviewer `3.9 um` test cases in 80-dps Arb (`sqrt(0.94) cos t - sqrt(0.06) sin 2t`: cutoff `1355.29 eV`, `nS=2`, `min|dK/dti|=0.977`, `P/P0 = 43.65x`; `r2=0.02, phi2=pi/2`: `1405.13 eV`; amplitude `a2=0.02`: `1380.19 eV`), and ran deterministic 2D/4D grid + multi-start coordinate-descent searches for `1w+2w`, `1w+3w`, and `1w+2w+3w` at `3.9`, `3.0`, and `2.0 um` (`n_quad = 240` vs `720` relative diff `0e-79`). Revised rankings honestly: `1w+2w` beats `1w+3w` on the `3.9 um` `1 keV` proxy (`81.16x` vs `27.06x` non-caustic / `32.93x` raw) just before a sharp `r2 = 0.06 -> 0.08` cliff (`43.65x -> 0.001x`), while flat-top anti-phase `1w+3w` dominates cutoff (`1815.86 eV` vs `1410.36 eV` at `3.9 um`; `1182.91 eV` vs `923.46 eV` at `3.0 um`).
2. **Theorem 5 Part B — Capillary attenuation & radius trade-offs:** Added exact fused-silica Marcatili–Schmeltzer loss lengths with dispersion-aware $\nu(\lambda/m)$ (`EH11`: `62.44 mm`, `EH12`: `48.43 mm`, `EH13`: `44.49 mm` at `a=75 um`, `3.9 um`), all shorter than `L_abs = 110.80 mm` and lossless `193.50/103.70 mm`. Reported usable lengths and attenuated Constant-1999 build-up at `a=75 um` (`L_min = 44.49 mm = 0.4015 L_abs`, `17.57x` gain; `L_eff`, `12.40x`; cutoff-preserving `L_10% = 4.69 mm`, `1.85x`; `Y_att,p4` gain `44.94x`) plus ascending radius table (`L_loss(3w)=L_deph(1,3)` at `174.83 um`, `1.70 bar`, `1.37 mJ`; `L_loss(3w)=L_abs` at `186.81 um`, `1.49 bar`, `68.7 cm`, `1.57 mJ`; `3 L_abs` at `560.42 um`, `0.166 bar`, `14.1 mJ`).
3. **Theorem 1 — Zero-mean vs DC-offset & Chipperfield (2009):** Withdrew Revision-0's unsupported "different-norm bound" description; added exact SymPy + C++17 Simpson proof of the unconstrained-mean fixed-$L^2$ bound $h_{\mathrm{DC}}(s) = \pi^2 s \to \pi^2 = 9.86960$ (`3.11036x` mono, `2.25x` zero-mean), achieved by $f^*_{\mathrm{DC}}(u) = 3u - 1$ ($\langle f\rangle = 1/2$, crest `2`), directly matching Chipperfield et al.'s open abstract; updated `audit_literature.py` (`14` calculated, `3` flagged, `20` manual).

### Revision 1 Slurm Jobs & Caught Bugs

- `64168179` (`pc411_probe`, packed onto `-q debug` `64168420`): Full 2D `(r2, phi2)` / `(r3, phi3)` exploration confirming reviewer examples and steep `r2 = 0.06 -> 0.08` cliff.
- `64168830` (`pc411_rev1_run`, packed onto `-q debug` `64169013`, `RC=0`): Certified T1, T3, T4, T5, C++17 (`-Werror`), and `AUDIT`; caught two bugs in our first T2 optimizer draft (single-point `_fast_eval` stepped off the `r2=0.06` cliff into `nS=1`, and `1w_3w` raw peak landed at `1001.5 eV` where `nS=0`) plus minor caveat rounding (`48.2/44.3` -> `48.43/44.49 mm`).
- `64169340` (`pc411_t2t5_fix`, `4m25s`): Found `81.16169x` for `1w_2w` non-caustic proxy; caught 8-digit string-rounding mismatch (`81.16169` vs `81.16148`) when forwarding winning `r2` into `1w_2w_3w`.
- `64169596` (`pc411_t2_fin`, `2m31s`): Caught `python-flint` overlapping Arb ball `>=` quirk (`arb("71.34539362") >= arb("71.34539362")` evaluated to `False`); fixed to `float(...) >= float(...)`, restored `k=6`, added `n_birth=120` seed ranking + `240` winner re-certification.
- `64169716` (`pc411_rev1_run`, `2m45s`, `RC=0`, empty stderr): `T1`–`T5 PASS`, `AUDIT PASS` (`14/3/20`), zero-warning ISO C++17 cross-check matched including `T1_L2_DC_EXACT`, `T2_EX1_ERMS`, `T2_EX1_CUT_EV`, `T5_LL1/2/3_MM`, `T5_LABS_MID_MM`, `T5_AMIN_LL3_UM`.
- `64169930` (`pc411_gate_r1`, `5m17s`): **`DOUBLE_RUN_BYTE_IDENTICAL=PASS`** across all `results_t1..t5.json`, `audit_report.json`, and `crosscheck_out.txt` (`T1`–`T5 PASS`, `AUDIT PASS 14/3/20`); caught shell-redirection order quirk (`./verify.sh > check_output.txt` truncated `check_output.txt` before `manifest.json` check — fixed to redirect to temp file first, copy, re-hash, and re-verify).

## Revision 2 (`pc-intake:revision-2`, Comment `8205211789`)

Addressed reviewer's exact fold-caustic catch in Theorem 2:

1. **Withdrew Revision-1's singular pointwise `81.16x` vs `27.06x` ranking:** Diagnosed `phi2 = 1.7436960207` across `r2 = 0.02..0.07` in 80-dps Arb with cusp-resolved short-trajectory root finding: the emitting half-cycle reaches `1000 eV` at `r2 = 0.0526` (`cut_neg = 1000.06 eV`, `min|dK/dti| = 0.0889`, `P_pt/P0 = 599.31x`, then `0.00078x` at `r2 = 0.0527`), while Revision-1's `cutoff >= 1050 eV` filter checked only the global maximum across both half-cycles (`1361.59 eV`).
2. **Redid `1w+2w`, `1w+3w`, and `1w+2w+3w` optimizations using finite, caustic-free measures:** finite-band integrated flux (`20–200 eV`, analytic cancellation of `|dK/dti|^-1`), He $1s$ dipole-weighted flux, short+long flux, Chester–Friedman–Ursell uniform Airy band-averaged yield (`0.142%` agreement with short+long for `mono` on `[950,1050] eV`), and strict per-half-cycle plateau-restricted flux (`both hc >= 1100 eV`).
3. **Findings:** Narrow cutoff-hugging bands touching `1 keV` are near-ties between `1w+2w` and `1w+3w` (`[990,1010]`: `64.70x` vs `61.62x`, Airy `31.37x` vs `31.59x`; `[950,1000]`: `46.24x` vs `44.94x`); across all broadband, `>=1 keV`, dipole, short+long, Airy, and plateau measures, `1w+3w` beats `1w+2w` (`1.01x–2.54x`); and three-color `1w+2w+3w` outperforms both on every tested measure (`79.92x` `[990,1010]`, `54.15x` `[950,1050]`, `43.67x` `[900,1100]`, `52.68x` dipole, `22.79x` Airy `[950,1050]`, `39.58x` plateau).
4. **Upgraded cross-checks & tamper tests:** Added independent ISO C++17 GL4 finite-band `B[950,1050]` cross-checks (`mono`, `rev_ex1`, `r2=0.0525`, `opt_1w3w r3=0.15`) and expanded adversarial tamper suite from `32` to `36` tests.

### Revision 2 Slurm Jobs & Caught Bugs

- `64184331` (`pc411_r2_prb`, `21s`, `RC=0`): Initial finite-band probe confirming fold-caustic blow-up at `r2 = 0.0525` (`298.85x`) and smooth finite-band behavior across `r2 = 0.0526`.
- `64185949` (packed in `dbgPackG = 64186634`, `rc=1`): Caught `mpmath` `airyaiprime` import bug (`airyai(z, derivative=1)`).
- `64188820` (`TIMEOUT 8:13`): Caught NumPy `inv_den` `RuntimeWarning` and `_arb_band_integrals(480, 4)` runtime (`5.27s`/waveform); switched to `np.divide(..., where=...)` and `n_scan=160, n_panels=1` (`rel_diff = 2.8e-14` `mono`, `1.8e-7` `ex1`).
- `64189390` (`TIMEOUT 8:00`): Caught missing `_CERT_CACHE` and redundant `n_birth=240, n_scan_band=240` calls on 3-color winners (`4.94s`/cert).
- `64189866` (`3m04s`, `rc=1`): First complete T2 Revision-2 output (`quad_conv_ok=True`, zero warnings); caught `n_birth=120` missing ultra-narrow `r2=0.0525` cusp crossing (`min_dK` vs `0.246`) and float64/Arb forwarding tie in `1w+2w+3w` `best_band_990_1010`. Fixed with `_exact_cusp_short_path_arb` (moving `best_k <= k_req` check after golden-section refinement, verified `114.65x -> 216.83x -> 599.31x` across `r2 = 0.0522..0.0526`) and `guaranteed_certs` forwarding of cached 2-color Arb certs into 3-color selection.
- `64190337` (packed in `dbgPackH = 64190799`, `rc=0`, `4m29.5s`, empty stderr): **`T2 PASS` (`all_pass: True`)**, `14/14` internal checks passing, exact `caustic_diagnosis_ok=True`, `three_color_dom_ok=True`, `quad_conv_ok=True` (`mono_airy_vs_short_long = 0.142%`).
- Zero-warning ISO C++17 (`g++ -std=c++17 -O2 -Wall -Wextra -Wpedantic -Werror`) finite-band catch & verification: initial `Ns=720` without peak-cell splitting differed by `3.3%` on `rev_ex1` (`16.64` vs `17.21`); adding golden-section peak splitting + exact `bisect_e` matched 80-dps Arb across all 4 finite-band checks to `3e-10`–`2.3e-7` (`T2_MONO_B100=1.0288003517e-5`, `T2_EX1_B100_RAT=17.20817737`, `T2_D0525_B100_RAT=20.73644091`, `T2_OPT13_B100_RAT=31.24565564`). `TAMPER_TESTS: 36/36 rejected`, `MANIFEST: PASS` (`24` files).
- `64191783` (`pc411_det_r2`, packed in `dbgPackJ = 64191849`, `rc=0`, empty stderr): `T2_DOUBLE_RUN_BYTE_IDENTICAL=PASS`, `CPP17_BYTE_IDENTICAL=PASS`, `TAMPER_TESTS: 36/36 rejected`, `MANIFEST: PASS`, `PYC_COUNT: 0`, `PDF_TEX_COUNT: 0`, `DET_OPTIMIZE_REFUSAL=PASS` (`RC_O=1`, `RC_ENV=2`).
