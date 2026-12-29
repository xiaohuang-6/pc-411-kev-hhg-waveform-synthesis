# PC-411 — Efficient waveform synthesis for keV high harmonics in gases

**OpenRSI Physics Commons:** [`PC-411`](https://openrsi.foundation/openrsi-physics/#commons/p/PC-411) (`PC-000411`)  
**Status:** **Partial result** (Revision 1: five certified theorems, independent zero-warning ISO C++17 cross-check, dynamic primary-source literature audit, 32 adversarial tamper tests, double-run byte-identical determinism). Full unconstrained 3D-TDSE + Maxwell global optimization over arbitrary non-periodic waveforms, gas mixtures, and experimental beamline losses remains open (`arXiv:2604.15085`, Sec. 4, pp. 25–27).

## Main Findings

1. **Exact fixed-energy cutoff ceilings — zero-mean vs DC-offset (Theorem 1):** Under fixed pulse energy ($L^2$ norm $\langle f^2\rangle = 1$), the global single-cycle supremum over **zero-mean** ($\langle f\rangle = 0$) $2\pi$-periodic fields is $K_{\max}/U_{\mathrm{rms}} = 4\pi^2/9 = 4.3864908449\ldots$ (`1.38238x` mono `3.1731365667`). Relaxing $\langle f\rangle = 0$ (same $L^2$ norm) raises the bound by $9/4 = 2.25\times$ to $\pi^2 = 9.8696044011\ldots$ (`3.11036x` mono) via the linear ramp with DC offset $f^*_{\mathrm{DC}}(u) = 3u - 1$ ($\langle f\rangle = 1/2$, crest `2`), directly matching the ramp-plus-DC-offset form and `>3x` enhancement in the open abstract of Chipperfield et al. (*PRL* 102, 063003, 2009; `PMID 19257585`). (Revision-0's unsupported "different-norm" description is withdrawn; the $L^\infty$ bang-bang bound `2.13462x` same-peak mono is retained purely as a mathematical norm contrast.)
2. **Ionization-constrained waveform optimization & crest-factor trade-off (Theorem 2, Revision 1):** Under matched phase-matching ionization $\eta = 0.5\,\eta_{\mathrm{crit}}$ in He, high-crest cutoff-optimal $\omega+2\omega$ (`r2=0.1239`) collapses (`2.43e-6`; time-reversed `0.02855`), **but** optimizing $(r_2, \phi_2)$ reverses that proxy ranking: $f=\sqrt{2}(\sqrt{0.94}\cos\theta-\sqrt{0.06}\sin 2\theta)$ gives `1355.29 eV` and **`43.65x`** mono (`2.53x` above `t1_opt_1w_3w`'s `17.26x`); $r_2=0.02$ reaches `1405.13 eV`; and optimized `1w+2w` achieves **`1410.36 eV`** (max cutoff, $r_2=0.0129$) and **`81.16x`** non-caustic proxy ($r_2=0.0518, \phi_2=1.744\,\mathrm{rad}$, `1361.59 eV`, `min|dK/dti|=0.656`, just before a sharp `43.65x -> 0.001x` cliff past `r2=0.063`). Conversely, odd-symmetric flat-top **$\omega+3\omega$** (`crest = 1.2250`) dominates phase-matched cutoff (**`1815.86 eV`** at `3.9 um`, `27.06x` non-caustic proxy; `1w+2w+3w`: `1827.53 eV`) and breaks `1 keV` at **`3.0 um`** (**`1182.91 eV`** vs `923.46 eV` max `1w+2w` and `892.76 eV` mono).
3. **Phase matching, Constant-1999 saturation, and He capillary geometry (Theorem 3):** Derives exact $\eta_{\mathrm{crit}} = A/(1+A)$, Constant-1999 stationary equation (`L_opt(4 L_abs) = 3.1353 L_abs`), NIST He advantage over Ne/Ar, phase-matching cutoff slope **`p_eff = 1.6287`** (`0.8–4.5 um`, matching Popmintchev 2009 `1.6–1.7`), and Marcatili–Schmeltzer loss ($L_{\mathrm{loss}} = 62.44\,\mathrm{mm} = 2.58 L_{\mathrm{abs}}$ at $a=75\,\mu\mathrm{m}$, `3.9 um`, $\eta = 0.85\eta_{\mathrm{crit}}$, $p=42.33\,\mathrm{bar}$).
4. **Scale invariance & yield leverage (Theorem 4):** Proves exact Heyl (2016) invariance for coupled multicolor Forward Maxwell Equations, Marcatili $\eta^{-1}$ up-scaling loss suppression (`L_med/L_loss = 1.163 -> 0.581` at $5\to 20\,\mathrm{mJ}$), and shows pure cutoff wavelength reduction contributes at most `2.436x` at $\lambda^{-5.5}$ — isolating sub-cycle ionization gating as the dominant enhancement lever.
5. **Collinear dephasing no-go & modal locking with capillary attenuation (Theorem 5, Revision 1):** Proves pressure- and radius-invariant collinear ratio $\mathcal{R}_m \in [0.0093, 0.0407]$ across `1.6–3.9 um` He (`0.000194` for `8 um + 800 nm` at `4 keV`). At `3.9 um`, $f_{\mathrm{mid}} = 0.3132$ ($p = 9.24\,\mathrm{bar}$, $L_{\mathrm{abs}} = 110.80\,\mathrm{mm}$ at $a = 75\,\mu\mathrm{m}$), lossless locked lengths are `193.50 mm` (`1.746 L_abs`, $2\omega$) and `103.70 mm` (`0.936 L_abs`, $3\omega$; `40.95x` ratio), **but** exact fused-silica Marcatili attenuation ($\nu(\lambda/m)$) gives $L_{\mathrm{loss}} = \mathbf{62.44\,\mathrm{mm}}$ ($\mathrm{EH}_{11}$), $\mathbf{48.43\,\mathrm{mm}}$ ($\mathrm{EH}_{12}$), and $\mathbf{44.49\,\mathrm{mm}}$ ($\mathrm{EH}_{13}$) — capping usable length at $a = 75\,\mu\mathrm{m}$ to `0.4015 L_abs` (**`17.57x`** `L_min` gain, **`12.40x`** `L_eff` gain, **`1.85x`** at cutoff-preserving `L_10% = 4.69 mm`, `44.94x` attenuated $Y_{p=4}$ gain). Scaling radius linearly lifts $L_{\mathrm{loss}}/L_{\mathrm{abs}}$: `L_loss(3w) >= L_deph(1,3)` at $a = \mathbf{174.83\,\mu\mathrm{m}}$ (`1.70 bar`, `1.37 mJ` at `30 fs`), `L_loss(3w) = L_abs` at $a = \mathbf{186.81\,\mu\mathrm{m}}$ (`1.49 bar`, `68.7 cm`, `1.57 mJ`), and `3 L_abs` at $a = \mathbf{560.42\,\mu\mathrm{m}}$ (`0.166 bar`, `14.1 mJ`).

## Reproducibility

```bash
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 LC_ALL=C
./verify.sh
```

`verify.sh` refuses `PYTHONOPTIMIZE` / `python3 -O`, validates `manifest.json` (SHA-256), re-checks all invariants in `data/results_t1.json`–`results_t5.json` and `data/audit_report.json`, compiles and runs `scripts/crosscheck.cpp` (`g++ -std=c++17 -O2 -Wall -Wextra -Wpedantic -Werror`) confirming byte-identical agreement with `data/crosscheck_out.txt`, verifies `trace/events.jsonl` (`pc-trace/1`), rejects `32/32` adversarial tamper tests, and checks `PYC_COUNT=0` and zero redistributed PDFs/`.tex`.

## Files

- `proof.md` — full theorem statements, derivations, tables, and references.
- `log.md` — chronological research log, Slurm job ledger, and caught bugs.
- `scripts/prove_theorem_{1..5}.py` — SymPy + `python-flint` Arb proof scripts.
- `scripts/crosscheck.cpp` — zero-dependency ISO C++17 independent numerical cross-check.
- `scripts/audit_literature.py` — dynamic primary-source literature & data audit (`14` calculated, `3` flagged, `20` manual).
- `scripts/check_all.py`, `scripts/build_manifest.py`, `verify.sh` — integrity & 32-test tamper suite.
- `data/` — deterministic JSON outputs (`results_t1..t5.json`, `audit_report.json`, `crosscheck_out.txt`).
- `check_output.txt` — captured output of `./verify.sh`.
- `trace/events.jsonl` — redacted `pc-trace/1` provenance log.
- `manifest.json` — SHA-256 file inventory (`pc-manifest/1`).

## License

Apache-2.0 for code (`scripts/`, `verify.sh`); CC BY 4.0 for text, proofs, and data. No third-party PDFs, LaTeX sources, or restricted datasets are redistributed.
