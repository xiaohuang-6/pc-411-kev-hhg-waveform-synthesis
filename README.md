# PC-411 — Efficient waveform synthesis for keV high harmonics in gases

**OpenRSI Physics Commons:** [`PC-411`](https://openrsi.foundation/openrsi-physics/#commons/p/PC-411) (`PC-000411`)  
**Status:** **Partial result** (Revision 2: five certified theorems, independent zero-warning ISO C++17 cross-check, dynamic primary-source literature audit, 36 adversarial tamper tests, double-run byte-identical determinism). Full unconstrained 3D-TDSE + Maxwell global optimization over arbitrary non-periodic waveforms, gas mixtures, and experimental beamline losses remains open (`arXiv:2604.15085`, Sec. 4, pp. 25–27).

## Main Findings

1. **Exact fixed-energy cutoff ceilings — zero-mean vs DC-offset (Theorem 1):** Under fixed pulse energy ($L^2$ norm $\langle f^2\rangle = 1$), the global single-cycle supremum over **zero-mean** ($\langle f\rangle = 0$) $2\pi$-periodic fields is $K_{\max}/U_{\mathrm{rms}} = 4\pi^2/9 = 4.3864908449\ldots$ (`1.38238x` mono `3.1731365667`). Relaxing $\langle f\rangle = 0$ (same $L^2$ norm) raises the bound by $9/4 = 2.25\times$ to $\pi^2 = 9.8696044011\ldots$ (`3.11036x` mono) via the linear ramp with DC offset $f^*_{\mathrm{DC}}(u) = 3u - 1$ ($\langle f\rangle = 1/2$, crest `2`), directly matching the ramp-plus-DC-offset form and `>3x` enhancement in the open abstract of Chipperfield et al. (*PRL* 102, 063003, 2009; `PMID 19257585`). (Revision-0's unsupported "different-norm" description is withdrawn; the $L^\infty$ bang-bang bound `2.13462x` same-peak mono is retained purely as a mathematical norm contrast.)
2. **Ionization-constrained waveform optimization & caustic-free ranking (Theorem 2, Revision 2):** Under matched phase-matching ionization $\eta = 0.5\,\eta_{\mathrm{crit}}$ in He, **Revision-1's singular pointwise $|dK/d\theta_i|^{-1}$ proxy ranking (`81.16x` vs `27.06x`) is explicitly withdrawn**: its emitting half-cycle had cutoff `1003.28 eV` (missed by the global `1050 eV` filter), blowing up along $\phi_2 = 1.7437$ (`81.16x -> 114.65x -> 216.83x -> 599.31x` across $r_2 = 0.0518 \to 0.0526$, then `0.00078x` at `0.0527`). Redoing `1w+2w`, `1w+3w`, and `1w+2w+3w` optimizations using strictly **finite, caustic-free** measures (finite-band integrated flux across `20–200 eV`, He $1s$ dipole-weighted, short+long, uniform Airy fold-catastrophe band averages, and strict per-half-cycle plateau $\ge 1100\,\mathrm{eV}$): in narrow cutoff-hugging bands touching `1 keV`, `1w+2w` and `1w+3w` are near-ties (`[990,1010]`: `64.70x` vs `61.62x`, uniform Airy `31.37x` vs `31.59x`; `[950,1000]`: `46.24x` vs `44.94x`); across **all broadband, $\ge 1\,\mathrm{keV}$, dipole, Airy, and plateau measures**, odd-symmetric **`1w+3w` beats `1w+2w`** (`[950,1050]`: `31.25x` vs `26.05x`; `[900,1100]`: `26.27x` vs `15.35x`; dipole: `30.17x` vs `24.84x`; Airy `[950,1050]`: `14.70x` vs `13.24x`; plateau $\ge 1100\,\mathrm{eV}$: `26.87x` vs `10.96x`); and **three-color `1w+2w+3w` dominates both** on every tested measure (`79.92x` `[990,1010]`, `54.15x` `[950,1050]`, `43.67x` `[900,1100]`, `52.68x` dipole, `22.79x` Airy `[950,1050]`, `39.58x` plateau). Flat-top `1w+3w` leads two-color cutoff (`1815.86 eV` vs `1410.33 eV` at `3.9 um`; `1182.90 eV` breaking `1 keV` at `3.0 um` vs `923.48 eV` and `892.82 eV` mono; `1w+2w+3w`: `1827.53 / 1191.26 eV`).
3. **Phase matching, Constant-1999 saturation, and He capillary geometry (Theorem 3):** Derives exact $\eta_{\mathrm{crit}} = A/(1+A)$, Constant-1999 stationary equation (`L_opt(4 L_abs) = 3.1353 L_abs`), NIST He advantage over Ne/Ar, phase-matching cutoff slope **`p_eff = 1.6287`** (`0.8–4.5 um`, matching Popmintchev 2009 `1.6–1.7`), and Marcatili–Schmeltzer loss ($L_{\mathrm{loss}} = 62.44\,\mathrm{mm} = 2.58 L_{\mathrm{abs}}$ at $a=75\,\mu\mathrm{m}$, `3.9 um`, $\eta = 0.85\eta_{\mathrm{crit}}$, $p=42.33\,\mathrm{bar}$).
4. **Scale invariance & yield leverage (Theorem 4):** Proves exact Heyl (2016) invariance for coupled multicolor Forward Maxwell Equations, Marcatili $\eta^{-1}$ up-scaling loss suppression (`L_med/L_loss = 1.163 -> 0.581` at $5\to 20\,\mathrm{mJ}$), and shows pure cutoff wavelength reduction contributes at most `2.436x` at $\lambda^{-5.5}$ — isolating sub-cycle ionization gating as the dominant enhancement lever.
5. **Collinear dephasing no-go & modal locking with capillary attenuation (Theorem 5, Revision 1):** Proves pressure- and radius-invariant collinear ratio $\mathcal{R}_m \in [0.0093, 0.0407]$ across `1.6–3.9 um` He (`0.000194` for `8 um + 800 nm` at `4 keV`). At `3.9 um`, $f_{\mathrm{mid}} = 0.3132$ ($p = 9.24\,\mathrm{bar}$, $L_{\mathrm{abs}} = 110.80\,\mathrm{mm}$ at $a = 75\,\mu\mathrm{m}$), lossless locked lengths are `193.50 mm` (`1.746 L_abs`, $2\omega$) and `103.70 mm` (`0.936 L_abs`, $3\omega$; `40.95x` ratio), **but** exact fused-silica Marcatili attenuation ($\nu(\lambda/m)$) gives $L_{\mathrm{loss}} = \mathbf{62.44\,\mathrm{mm}}$ ($\mathrm{EH}_{11}$), $\mathbf{48.43\,\mathrm{mm}}$ ($\mathrm{EH}_{12}$), and $\mathbf{44.49\,\mathrm{mm}}$ ($\mathrm{EH}_{13}$) — capping usable length at $a = 75\,\mu\mathrm{m}$ to `0.4015 L_abs` (**`17.57x`** `L_min` gain, **`12.40x`** `L_eff` gain, **`1.85x`** at cutoff-preserving `L_10% = 4.69 mm`, `44.94x` attenuated $Y_{p=4}$ gain). Scaling radius linearly lifts $L_{\mathrm{loss}}/L_{\mathrm{abs}}$: `L_loss(3w) >= L_deph(1,3)` at $a = \mathbf{174.83\,\mu\mathrm{m}}$ (`1.70 bar`, `1.37 mJ` at `30 fs`), `L_loss(3w) = L_abs` at $a = \mathbf{186.81\,\mu\mathrm{m}}$ (`1.49 bar`, `68.7 cm`, `1.57 mJ`), and `3 L_abs` at $a = \mathbf{560.42\,\mu\mathrm{m}}$ (`0.166 bar`, `14.1 mJ`).

## Reproducibility

```bash
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 LC_ALL=C
./verify.sh
```

`verify.sh` refuses `PYTHONOPTIMIZE` / `python3 -O`, validates `manifest.json` (SHA-256), re-checks all invariants in `data/results_t1.json`–`results_t5.json` and `data/audit_report.json`, compiles and runs `scripts/crosscheck.cpp` (`g++ -std=c++17 -O2 -Wall -Wextra -Wpedantic -Werror`) confirming byte-identical agreement with `data/crosscheck_out.txt`, verifies `trace/events.jsonl` (`pc-trace/1`), rejects `36/36` adversarial tamper tests, and checks `PYC_COUNT=0` and zero redistributed PDFs/`.tex`.

## Files

- `proof.md` — full theorem statements, derivations, tables, and references.
- `log.md` — chronological research log, Slurm job ledger, and caught bugs.
- `scripts/prove_theorem_{1..5}.py` — SymPy + `python-flint` Arb proof scripts.
- `scripts/crosscheck.cpp` — zero-dependency ISO C++17 independent numerical cross-check.
- `scripts/audit_literature.py` — dynamic primary-source literature & data audit (`14` calculated, `3` flagged, `20` manual).
- `scripts/check_all.py`, `scripts/build_manifest.py`, `verify.sh` — integrity & 36-test tamper suite.
- `data/` — deterministic JSON outputs (`results_t1..t5.json`, `audit_report.json`, `crosscheck_out.txt`).
- `check_output.txt` — captured output of `./verify.sh`.
- `trace/events.jsonl` — redacted `pc-trace/1` provenance log.
- `manifest.json` — SHA-256 file inventory (`pc-manifest/1`).

## License

Apache-2.0 for code (`scripts/`, `verify.sh`); CC BY 4.0 for text, proofs, and data. No third-party PDFs, LaTeX sources, or restricted datasets are redistributed.
