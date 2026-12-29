# PC-411 — Efficient waveform synthesis for keV high harmonics in gases

**OpenRSI Physics Commons:** [`PC-411`](https://openrsi.foundation/openrsi-physics/#commons/p/PC-411) (`PC-000411`)  
**Status:** **Partial result** (five certified theorems, independent zero-warning ISO C++17 cross-check, dynamic primary-source literature audit, 28 adversarial tamper tests, double-run byte-identical determinism). Full unconstrained 3D-TDSE + Maxwell global optimization over arbitrary non-periodic waveforms, gas mixtures, and experimental beamline losses remains open (`arXiv:2604.15085`, Sec. 4, pp. 25–27).

## Main Findings

1. **Exact fixed-energy cutoff ceiling (Theorem 1):** Under fixed pulse energy ($L^2$ norm $\langle f^2\rangle = 1$), the global single-cycle supremum over all zero-mean $2\pi$-periodic fields is $K_{\max}/U_{\mathrm{rms}} = 4\pi^2/9 = 4.3864908449\ldots$ (`1.38238x` monochromatic `3.1731365667`), strictly separating $L^2$ fixed-energy bounds from $L^\infty$ fixed-peak bang-bang bounds (`2.13462x` same-peak mono). Band-limited optimal cutoffs satisfy $\{1\} < \{1,3\} < \{1,2\} < \{1,2,3\} < \{1,2,3,4\} < 4\pi^2/9$.
2. **Crest-factor inversion under critical ionization (Theorem 2):** Under matched phase-matching ionization $\eta = 0.5\,\eta_{\mathrm{crit}}$ in He, high-crest cutoff-optimal $\omega+2\omega$ drops the cutoff below mono (`1235.91` vs `1363.45 eV`) and collapses the semiclassical return-flux proxy (`2.43e-6`; time-reversed `0.02855`). By contrast, half-cycle-symmetric **$\omega+3\omega$ (`t1_opt_1w_3w`)** raises both cutoff (`1370.01 eV`) and proxy (**`17.26x`**) at `3.9 um`, while flat-top **anti-phase $\omega - 3\omega$ (`crest = 1.2742 < sqrt(2)`)** allows `+21.1%` more intensity, breaks `1 keV` at **`3.0 um`** (`1101.96` vs mono `892.76 eV`), and hits `1687.61 eV` (**`10.26x`**) at `3.9 um`.
3. **Phase matching, Constant-1999 saturation, and He capillary geometry (Theorem 3):** Derives exact $\eta_{\mathrm{crit}} = A/(1+A)$, Constant-1999 stationary equation (`L_opt(4 L_abs) = 3.1353 L_abs`), NIST He advantage over Ne/Ar, phase-matching cutoff slope **`p_eff = 1.6287`** (`0.8–4.5 um`, matching Popmintchev 2009 `1.6–1.7`), and Marcatili–Schmeltzer loss ($L_{\mathrm{loss}} = 62.44\,\mathrm{mm} = 2.58 L_{\mathrm{abs}}$ at $a=75\,\mu\mathrm{m}$, `3.9 um`, $\eta = 0.85\eta_{\mathrm{crit}}$, $p=42.33\,\mathrm{bar}$).
4. **Scale invariance & yield leverage (Theorem 4):** Proves exact Heyl (2016) invariance for coupled multicolor Forward Maxwell Equations, Marcatili $\eta^{-1}$ up-scaling loss suppression (`L_med/L_loss = 1.163 -> 0.581` at $5\to 20\,\mathrm{mJ}$), and shows pure cutoff wavelength reduction contributes at most `2.436x` at $\lambda^{-5.5}$ — isolating sub-cycle ionization gating as the dominant enhancement lever.
5. **Collinear dephasing no-go & dual-phase-matched modal locking (Theorem 5):** Proves pressure- and radius-invariant collinear dephasing ratio $\mathcal{R}_m = L_{\mathrm{deph}}^{(1,m)}/L_{\mathrm{abs}} \approx \frac{m}{m^2-1}\frac{\epsilon_0\lambda\sigma_{\mathrm{abs}}}{\alpha_0-\alpha_q} \in [0.0093, 0.0407]$ across `1.6–3.9 um` He (`0.000194` for `8 um + 800 nm` at `4 keV`). Introduces exact modal-dispersion locking $\mathrm{EH}_{11}(\omega) + \mathrm{EH}_{1n}(m\omega)$ at $f_{\mathrm{lock}}(m,n) = (u_{1n}^2 - m^2 u_{11}^2)/(u_{1n}^2 - u_{11}^2)$, raising simultaneous 3-color phase-locked propagation at `3.9 um` ($f_{\mathrm{mid}} = 0.3132$, $p = 9.24\,\mathrm{bar}$) to **`1.746 L_abs`** ($2\omega$) and **`0.936 L_abs`** ($3\omega$) — a **`40.95x`** gain over collinear $\mathrm{EH}_{11}$ $m=3$.

## Reproducibility

```bash
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 LC_ALL=C
./verify.sh
```

`verify.sh` refuses `PYTHONOPTIMIZE` / `python3 -O`, validates `manifest.json` (SHA-256), re-checks all invariants in `data/results_t1.json`–`results_t5.json` and `data/audit_report.json`, compiles and runs `scripts/crosscheck.cpp` (`g++ -std=c++17 -O2 -Wall -Wextra -Wpedantic -Werror`) confirming byte-identical agreement with `data/crosscheck_out.txt`, verifies `trace/events.jsonl` (`pc-trace/1`), rejects `28/28` adversarial tamper tests, and checks `PYC_COUNT=0` and zero redistributed PDFs/`.tex`.

## Files

- `proof.md` — full theorem statements, derivations, tables, and references.
- `log.md` — chronological research log, Slurm job ledger, and caught bugs.
- `scripts/prove_theorem_{1..5}.py` — SymPy + `python-flint` Arb proof scripts.
- `scripts/crosscheck.cpp` — zero-dependency ISO C++17 independent numerical cross-check.
- `scripts/audit_literature.py` — dynamic primary-source literature & data audit (`13` calculated, `3` flagged, `19` manual).
- `scripts/check_all.py`, `scripts/build_manifest.py`, `verify.sh` — integrity & 28-test tamper suite.
- `data/` — deterministic JSON outputs (`results_t1..t5.json`, `audit_report.json`, `crosscheck_out.txt`).
- `check_output.txt` — captured output of `./verify.sh`.
- `trace/events.jsonl` — redacted `pc-trace/1` provenance log.
- `manifest.json` — SHA-256 file inventory (`pc-manifest/1`).

## License

Apache-2.0 for code (`scripts/`, `verify.sh`); CC BY 4.0 for text, proofs, and data. No third-party PDFs, LaTeX sources, or restricted datasets are redistributed.
