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
