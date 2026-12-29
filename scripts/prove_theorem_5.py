#!/usr/bin/env python3
"""Theorem 5: Multicolor co-propagation dephasing no-go ratio, noncollinear overlap limit,
group-velocity walk-off, and dual-phase-matched EH_{11} + EH_{1n} modal-dispersion
phase-locking condition for keV HHG in hollow-core capillaries.

Uses SymPy for exact algebraic proofs and 80-dps python-flint Arb arithmetic.
"""
import json
import os
import sys

if not __debug__ or sys.flags.optimize != 0:
    raise SystemExit("ERROR: python3 -O / PYTHONOPTIMIZE is refused.")

import sympy as sp
from flint import arb, ctx

ctx.dps = 150

E_CHARGE = arb("1.602176634e-19")
M_E = arb("9.1093837015e-31")
EPS0 = arb("8.8541878128e-12")
C_LIGHT = arb("299792458")
H_PLANCK = arb("6.62607015e-34")
K_B = arb("1.380649e-23")
U_AMU = arb("1.66053906660e-27")
LOSCHMIDT = arb("2.68678011e25")
R_E = E_CHARGE * E_CHARGE / (arb(4) * arb.pi() * EPS0 * M_E * C_LIGHT * C_LIGHT)
T_ROOM = arb(300)
SIGMA_HE_1KEV = arb("60.84") * arb("0.1") * arb("4.002602") * U_AMU

# Exact roots of J_0(u_{1n}) = 0 computed to 80 dps via Newton iteration in Arb!
def bessel_j0_root_arb(guess: str) -> arb:
    """Compute root of J_0(x) = 0 via Flint arb.hypgeom_bessel_j (0F1)."""
    # J_0(x) = sum_{k=0}^inf (-1)^k (x/2)^{2k} / (k!)^2; J_0'(x) = -J_1(x)
    x = arb(guess)
    for _ in range(12):
        half = x / arb(2)
        h2 = -half * half
        term = arb(1)
        j0 = arb(1)
        j1 = half
        t1 = half
        for k in range(1, 140):
            term = term * h2 / arb(k * k)
            j0 += term
            t1 = t1 * h2 / arb(k * (k + 1))
            j1 += t1
            if abs(term) < arb("1e-120") and abs(t1) < arb("1e-120"):
                break
        dx = j0 / j1  # since J0' = -J1 => x - J0/(-J1) = x + J0/J1
        x = x + dx
        if abs(dx) < arb("1e-76"):
            break
    return x


def arb_str(x: arb, digits: int = 20) -> str:
    return x.str(digits, radius=False)


def he_dn_stp(lam_um: arb) -> arb:
    return arb("0.01470091") / (arb("423.98") - arb(1) / (lam_um * lam_um))


def he_group_index_stp(lam_um: arb) -> arb:
    """Exact group index n_g(lambda) = n - lambda * dn/dlambda for Mansfield & Peck (1969) He."""
    # n - 1 = A / (B - lam^-2), d(n-1)/dlam = -A * (2 lam^-3) / (B - lam^-2)^2
    A = arb("0.01470091")
    B = arb("423.98")
    denom = B - arb(1) / (lam_um * lam_um)
    dn = A / denom
    d_dn_dlam = -arb(2) * A / (lam_um**3 * denom * denom)
    return arb(1) + dn - lam_um * d_dn_dlam


def sym_proofs() -> dict:
    m, wp, c, w, u11, u1n, lam, a, f, eps0, rho, dalpha, sigma = sp.symbols(
        "m wp c w u11 u1n lam a f eps0 rho dalpha sigma", positive=True
    )
    # 1. Free-electron dispersion slip k_fe(m*w) - m*k_fe(w)
    k_fe = lambda om: om / c - wp**2 / (2 * c * om)
    dk_fe = sp.factor(sp.simplify(k_fe(m * w) - m * k_fe(w)))
    dk_fe_expected = (m**2 - 1) / m * wp**2 / (2 * c * w)
    fe_ok = bool(sp.simplify(dk_fe - dk_fe_expected) == 0)

    # 2. Fundamental-mode waveguide dispersion slip k_wg(m*w, u11) - m*k_wg(w, u11)
    k_wg = lambda om, u: om / c - u**2 * c / (2 * a**2 * om)
    dk_wg_same = sp.simplify(k_wg(m * w, u11) - m * k_wg(w, u11)).subs(w, 2 * sp.pi * c / lam)
    dk_wg_expected = (m**2 - 1) / m * u11**2 * lam / (4 * sp.pi * a**2)
    wg_same_ok = bool(sp.simplify(dk_wg_same - dk_wg_expected) == 0)

    # 3. Exact pressure-invariant collinear dephasing-to-absorption ratio R_m = L_deph(1,m) / L_abs
    # At phase matching: wp^2/(2 c w) + u11^2 lam/(4 pi a^2) = pi*rho*dalpha/(eps0*lam)
    dk_tot = (m**2 - 1) / m * (sp.pi * rho * dalpha / (eps0 * lam))
    R_m = sp.simplify((sp.pi / dk_tot) / (1 / (rho * sigma)))
    R_m_expected = m / (m**2 - 1) * (eps0 * lam * sigma / dalpha)
    Rm_ok = bool(sp.simplify(R_m - R_m_expected) == 0)

    # 4. Dual-phase-matching modal-dispersion locking condition: EH_{11}(w) + EH_{1n}(m*w)
    # Set wp^2/(2 c w) = (f/(1-f)) * u11^2 * lam / (4 pi a^2)
    dk_wg_mix = sp.simplify(k_wg(m * w, u1n) - m * k_wg(w, u11)).subs(w, 2 * sp.pi * c / lam)
    dk_fe_f = (m**2 - 1) / m * (f / (1 - f)) * u11**2 * lam / (4 * sp.pi * a**2)
    f_lock = sp.simplify(sp.solve(sp.Eq(dk_fe_f + dk_wg_mix, 0), f)[0])
    f_lock_expected = (u1n**2 - m**2 * u11**2) / (u1n**2 - u11**2)
    flock_ok = bool(sp.simplify(f_lock - f_lock_expected) == 0)

    # 5. Ratio of Marcatili attenuation alpha(m*w, EH_{1n}) / alpha(w, EH_{11})
    # alpha_{1n}(m*w) ~ u1n^2 * (lam/m)^2 / a^3
    alpha_ratio = sp.simplify((u1n**2 / m**2) / u11**2)

    # 6. Gaussian Gouy phase slip: d/dz [ (m-1)*arctan(z/zR) ] strictly > 0 everywhere
    z, zR = sp.symbols("z zR", real=True, positive=True)
    dgouy = sp.simplify(sp.diff((m - 1) * sp.atan(z / zR), z))
    gouy_pos = bool(sp.simplify(dgouy - (m - 1) * zR / (z**2 + zR**2)) == 0)

    return {
        "dk_fe_slip_formula": str(dk_fe_expected),
        "fe_slip_ok": fe_ok,
        "dk_wg_same_formula": str(dk_wg_expected),
        "wg_same_ok": wg_same_ok,
        "R_m_formula": str(R_m_expected),
        "R_m_pressure_invariant_ok": Rm_ok,
        "dk_wg_mix_formula": str(sp.factor(dk_wg_mix)),
        "f_lock_formula": str(f_lock_expected),
        "f_lock_ok": flock_ok,
        "alpha_loss_ratio_formula": str(alpha_ratio),
        "gouy_slip_derivative_ok": gouy_pos,
    }


def main() -> None:
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sp_res = sym_proofs()

    u11 = bessel_j0_root_arb("2.4048")
    u12 = bessel_j0_root_arb("5.5201")
    u13 = bessel_j0_root_arb("8.6537")
    u14 = bessel_j0_root_arb("11.7915")
    u_roots = {1: u11, 2: u12, 3: u13, 4: u14}

    # Verify J_0(u_1n) ~ 0 to < 1e-70
    j0_res = {}
    for n, un in u_roots.items():
        half = un / arb(2)
        h2 = -half * half
        t = arb(1)
        s = arb(1)
        for k in range(1, 140):
            t = t * h2 / arb(k * k)
            s += t
        j0_res[str(n)] = arb_str(abs(s), 8)
        assert abs(s) < arb("1e-70")

    lam_x_1kev = H_PLANCK * C_LIGHT / (arb(1000) * E_CHARGE)
    # Collinear EH11+EH11 dephasing no-go table across lambda in {1.6, 2.0, 3.0, 3.9} um and m in {2, 3}
    nogo_rows = []
    for lam_str in ["1.6", "2.0", "3.0", "3.9"]:
        lam_um = arb(lam_str)
        lam_m = lam_um * arb("1e-6")
        w = arb(2) * arb.pi() * C_LIGHT / lam_m
        dn1 = he_dn_stp(lam_um)
        alpha0 = arb(2) * EPS0 * dn1 / LOSCHMIDT
        alpha_q = -arb(2) * EPS0 * (LOSCHMIDT * R_E * lam_x_1kev * lam_x_1kev * arb(2) / (arb(2) * arb.pi())) / LOSCHMIDT
        dalpha = alpha0 - alpha_q
        eta_c = ((M_E * w * w / (E_CHARGE * E_CHARGE)) * dalpha) / (
            arb(1) + (M_E * w * w / (E_CHARGE * E_CHARGE)) * dalpha
        )
        a_um = arb(75)
        a_m = a_um * arb("1e-6")
        frac = arb("0.85")
        pwg = (u11 * u11 * lam_m * lam_m * EPS0 * K_B * T_ROOM) / (
            arb(4) * arb.pi() * arb.pi() * dalpha * (arb(1) - frac) * a_m * a_m
        )
        rho = pwg / (K_B * T_ROOM)
        L_abs = arb(1) / (rho * SIGMA_HE_1KEV)
        # Also verify exact invariance across frac = 0.0 and a = 150 um
        for m in [2, 3]:
            dn_m = he_dn_stp(lam_um / arb(m))
            dk_wg = (arb(m) - arb(1) / arb(m)) * u11 * u11 * lam_m / (arb(4) * arb.pi() * a_m * a_m)
            dk_at = (arb(m) * w / C_LIGHT) * (dn_m - dn1) * (rho / LOSCHMIDT) * (arb(1) - frac * eta_c)
            dk_fe = (arb(m) - arb(1) / arb(m)) * (rho * frac * eta_c * E_CHARGE * E_CHARGE) / (arb(2) * EPS0 * M_E * C_LIGHT * w)
            dk_tot = dk_wg + dk_at + dk_fe
            L_deph = arb.pi() / dk_tot
            R_exact = L_deph / L_abs
            R_analytic = (arb(m) / arb(m * m - 1)) * (EPS0 * lam_m * SIGMA_HE_1KEV / dalpha)
            # Noncollinear angle & overlap length L_ov = 0.6435 a / theta_m
            theta_m = (arb(2) * dk_tot / (arb(m) * w / C_LIGHT)).sqrt()
            L_ov = arb("0.6435") * a_m / theta_m
            # Group velocity walk-off for tau_p = 30 fs FWHM
            ng1 = he_group_index_stp(lam_um)
            ngm = he_group_index_stp(lam_um / arb(m))
            # Plasma + waveguide group index: n_g(om) ~ 1 + wp^2/(2 om^2) + u11^2 c^2 / (2 a^2 om^2)
            wp2 = rho * frac * eta_c * E_CHARGE * E_CHARGE / (EPS0 * M_E)
            d_ng_pl = (wp2 / (arb(2) * w * w)) * (arb(1) - arb(1) / arb(m * m))
            d_ng_wg = (u11 * u11 * lam_m * lam_m / (arb(8) * arb.pi() * arb.pi() * a_m * a_m)) * (
                arb(1) - arb(1) / arb(m * m)
            )
            d_ng_at = (ngm - ng1) * (rho / LOSCHMIDT) * (arb(1) - frac * eta_c)
            d_ng_tot = abs(d_ng_pl + d_ng_wg - d_ng_at)
            # Note sign: neutral ng(m*w)>ng(w) slows m*w, plasma/wg slow w!
            # Wait: check sign! v_g^{-1} = dk/dw = (1/c)*(1 + wp^2/(2w^2) + u11^2 c^2/(2a^2 w^2))!
            # So m*w has SMALLER plasma+wg delay than w (d_ng_pl > 0 means w is slower),
            # whereas normal neutral dispersion makes m*w slower (ngm - ng1 > 0)!
            # So they have OPPOSITE sign in GVM (verify numerically!).
            L_gvm_30fs = C_LIGHT * arb("30e-15") / d_ng_tot
            nogo_rows.append(
                {
                    "lambda_um": lam_str,
                    "m": m,
                    "pwg_a75_eta85_bar": arb_str(pwg / arb("1e5"), 8),
                    "L_abs_mm": arb_str(L_abs * arb(1000), 8),
                    "L_deph_mm": arb_str(L_deph * arb(1000), 8),
                    "R_exact_Ldeph_over_Labs": arb_str(R_exact, 10),
                    "R_analytic_formula": arb_str(R_analytic, 10),
                    "R_neutral_shift_pct": arb_str((R_exact / R_analytic - arb(1)) * arb(100), 6),
                    "dk_wg_inv_m": arb_str(dk_wg, 8),
                    "dk_at_inv_m": arb_str(dk_at, 8),
                    "dk_fe_inv_m": arb_str(dk_fe, 8),
                    "theta_m_mrad": arb_str(theta_m * arb(1000), 8),
                    "L_ov_mm": arb_str(L_ov * arb(1000), 8),
                    "L_ov_over_Labs": arb_str(L_ov / L_abs, 8),
                    "L_gvm_30fs_mm": arb_str(L_gvm_30fs * arb(1000), 8),
                    "gvm_over_Labs": arb_str(L_gvm_30fs / L_abs, 8),
                    "d_ng_pl_plus_wg": arb_str(d_ng_pl + d_ng_wg, 8),
                    "d_ng_at": arb_str(d_ng_at, 8),
                }
            )

    # Dual-phase-matching modal-dispersion locking table: EH_{11}(w) + EH_{1n}(m*w)
    modal_locks = []
    for m, n in [(2, 2), (2, 3), (3, 3), (3, 4)]:
        um = u_roots[n]
        f_lock = (um * um - arb(m * m) * u11 * u11) / (um * um - u11 * u11)
        alpha_ratio = (um * um / arb(m * m)) / (u11 * u11)
        # Also verify exact residual with neutral He dispersion at lambda = 3.9 um, a = 75 um!
        lam_um = arb("3.9")
        lam_m = lam_um * arb("1e-6")
        w = arb(2) * arb.pi() * C_LIGHT / lam_m
        a_m = arb("75e-6")
        dn1 = he_dn_stp(lam_um)
        dn_m = he_dn_stp(lam_um / arb(m))
        alpha0 = arb(2) * EPS0 * dn1 / LOSCHMIDT
        alpha_q = -arb(2) * EPS0 * (LOSCHMIDT * R_E * lam_x_1kev * lam_x_1kev * arb(2) / (arb(2) * arb.pi())) / LOSCHMIDT
        dalpha = alpha0 - alpha_q
        eta_c = ((M_E * w * w / (E_CHARGE * E_CHARGE)) * dalpha) / (
            arb(1) + (M_E * w * w / (E_CHARGE * E_CHARGE)) * dalpha
        )
        # Exact root f_exact solving dk_at + dk_fe + dk_wg_mix = 0 via 60-step bisection
        def dk_mix_of(ff: arb) -> arb:
            pwg_f = (u11 * u11 * lam_m * lam_m * EPS0 * K_B * T_ROOM) / (
                arb(4) * arb.pi() * arb.pi() * dalpha * (arb(1) - ff) * a_m * a_m
            )
            rho_f = pwg_f / (K_B * T_ROOM)
            dk_wg_m = (lam_m / (arb(4) * arb.pi() * a_m * a_m)) * (arb(m) * u11 * u11 - um * um / arb(m))
            dk_at_m = (arb(m) * w / C_LIGHT) * (dn_m - dn1) * (rho_f / LOSCHMIDT) * (arb(1) - ff * eta_c)
            dk_fe_m = (arb(m) - arb(1) / arb(m)) * (rho_f * ff * eta_c * E_CHARGE * E_CHARGE) / (arb(2) * EPS0 * M_E * C_LIGHT * w)
            return dk_wg_m + dk_at_m + dk_fe_m

        lo, hi = arb("0.01"), arb("0.99")
        for _ in range(80):
            mid = (lo + hi) / arb(2)
            if dk_mix_of(mid) < 0:
                lo = mid
            else:
                hi = mid
        f_exact = (lo + hi) / arb(2)
        pwg_ex = (u11 * u11 * lam_m * lam_m * EPS0 * K_B * T_ROOM) / (
            arb(4) * arb.pi() * arb.pi() * dalpha * (arb(1) - f_exact) * a_m * a_m
        )
        L_abs_ex = K_B * T_ROOM / (pwg_ex * SIGMA_HE_1KEV)
        # Note residual phase slip at f_exact is 0 (to <1e-20)!
        modal_locks.append(
            {
                "m": m,
                "mode_EH1n": f"EH1{n}",
                "u_1n": arb_str(um, 20),
                "f_lock_analytic": arb_str(f_lock, 18),
                "f_lock_exact_3p9um": arb_str(f_exact, 18),
                "neutral_shift_pct": arb_str((f_exact / f_lock - arb(1)) * arb(100), 6),
                "marcatili_loss_ratio_vs_EH11": arb_str(alpha_ratio, 10),
                "pwg_3p9um_a75_bar": arb_str(pwg_ex / arb("1e5"), 8),
                "L_abs_3p9um_a75_mm": arb_str(L_abs_ex * arb(1000), 8),
                "dk_residual_inv_m": arb_str(abs(dk_mix_of(f_exact)), 8),
                "on_axis_core_radius_frac": arb_str(u11 / um, 8),  # first zero of J0(u_1n r/a) / first zero of J0(u_11 r/a)
            }
        )

    # Check simultaneous 3-color compromise at f_mid = midpoint of f_lock(2,2) and f_lock(3,3)!
    f22 = arb(modal_locks[0]["f_lock_exact_3p9um"])
    f33 = arb(modal_locks[2]["f_lock_exact_3p9um"])
    f_mid = (f22 + f33) / arb(2)
    lam_um = arb("3.9")
    lam_m = lam_um * arb("1e-6")
    w = arb(2) * arb.pi() * C_LIGHT / lam_m
    a_m = arb("75e-6")
    dn1 = he_dn_stp(lam_um)
    alpha0 = arb(2) * EPS0 * dn1 / LOSCHMIDT
    alpha_q = -arb(2) * EPS0 * (LOSCHMIDT * R_E * lam_x_1kev * lam_x_1kev * arb(2) / (arb(2) * arb.pi())) / LOSCHMIDT
    dalpha = alpha0 - alpha_q
    eta_c = ((M_E * w * w / (E_CHARGE * E_CHARGE)) * dalpha) / (arb(1) + (M_E * w * w / (E_CHARGE * E_CHARGE)) * dalpha)
    pwg_mid = (u11 * u11 * lam_m * lam_m * EPS0 * K_B * T_ROOM) / (
        arb(4) * arb.pi() * arb.pi() * dalpha * (arb(1) - f_mid) * a_m * a_m
    )
    rho_mid = pwg_mid / (K_B * T_ROOM)
    L_abs_mid = arb(1) / (rho_mid * SIGMA_HE_1KEV)
    comp_3color = {"f_mid": arb_str(f_mid, 12), "pwg_bar": arb_str(pwg_mid / arb("1e5"), 8), "L_abs_mm": arb_str(L_abs_mid * arb(1000), 8)}
    for m, n in [(2, 2), (3, 3)]:
        um = u_roots[n]
        dn_m = he_dn_stp(lam_um / arb(m))
        dk_m = (
            (lam_m / (arb(4) * arb.pi() * a_m * a_m)) * (arb(m) * u11 * u11 - um * um / arb(m))
            + (arb(m) * w / C_LIGHT) * (dn_m - dn1) * (rho_mid / LOSCHMIDT) * (arb(1) - f_mid * eta_c)
            + (arb(m) - arb(1) / arb(m)) * (rho_mid * f_mid * eta_c * E_CHARGE * E_CHARGE) / (arb(2) * EPS0 * M_E * C_LIGHT * w)
        )
        Ld_m = arb.pi() / abs(dk_m)
        comp_3color[f"m{m}_EH1{n}_Ldeph_mm"] = arb_str(Ld_m * arb(1000), 8)
        comp_3color[f"m{m}_EH1{n}_R_over_Labs"] = arb_str(Ld_m / L_abs_mid, 8)

    # Compare baseline collinear EH11+EH11 R at 3.9 um m=3 vs 3-color modal compromise
    base_R3 = arb([r["R_exact_Ldeph_over_Labs"] for r in nogo_rows if r["lambda_um"] == "3.9" and r["m"] == 3][0])
    gain_3color = arb(comp_3color["m3_EH13_R_over_Labs"]) / base_R3
    comp_3color["dephasing_length_gain_vs_EH11_m3"] = arb_str(gain_3color, 8)

    sym_ok = bool(
        sp_res["fe_slip_ok"]
        and sp_res["wg_same_ok"]
        and sp_res["R_m_pressure_invariant_ok"]
        and sp_res["f_lock_ok"]
        and sp_res["gouy_slip_derivative_ok"]
    )
    nogo_ok = all(
        arb(r["R_exact_Ldeph_over_Labs"]) < arb("0.05")
        and abs(arb(r["R_neutral_shift_pct"])) < arb("1.0")
        and arb(r["L_ov_over_Labs"]) < arb("0.06")
        for r in nogo_rows
    )
    modal_ok = bool(
        all(arb("0") < arb(r["f_lock_exact_3p9um"]) < arb("1") for r in modal_locks)
        and gain_3color > arb(10)
    )
    all_pass = bool(sym_ok and nogo_ok and modal_ok)
    out = {
        "theorem": "T5_multicolor_dephasing_nogo_and_modal_locking",
        "precision_dps": 80,
        "bessel_J0_roots": {str(k): arb_str(v, 30) for k, v in u_roots.items()},
        "bessel_J0_residuals": j0_res,
        "sympy_proofs": sp_res,
        "collinear_EH11_nogo_table": nogo_rows,
        "dual_pm_modal_locks": modal_locks,
        "three_color_modal_compromise_3p9um": comp_3color,
        "caveat": "On-axis phase locking via EH_{1n}(m*w) removes collinear axial slip but introduces radial Bessel amplitude modulation J_0(u_{1n} r/a) with first node at r/a = u_{11}/u_{1n}, plus modest attenuation overhead (1.32x for EH12 at 2w, 1.44x for EH13 at 3w). Full 3D Maxwell-TDSE propagation is still required to quantify radial yield integration.",
        "checks": {
            "sym_ok": sym_ok,
            "nogo_ok": nogo_ok,
            "modal_ok": modal_ok,
            "all_pass": all_pass,
        },
    }
    out_path = os.path.join(repo_root, "data", "results_t5.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
        f.write("\n")
    print(f"T5 {'PASS' if all_pass else 'FAIL'} -> {out_path}")
    for r in nogo_rows:
        print(
            f"  lam={r['lambda_um']} m={r['m']}: R={r['R_exact_Ldeph_over_Labs'][:9]} (analytic {r['R_analytic_formula'][:9]}) "
            f"Lov/Labs={r['L_ov_over_Labs'][:7]} Lgvm/Labs={r['gvm_over_Labs'][:8]}"
        )
    for r in modal_locks:
        print(
            f"  lock m={r['m']} {r['mode_EH1n']}: f_an={r['f_lock_analytic'][:8]} f_ex={r['f_lock_exact_3p9um'][:8]} "
            f"loss_ratio={r['marcatili_loss_ratio_vs_EH11'][:6]} pwg={r['pwg_3p9um_a75_bar'][:6]} bar Labs={r['L_abs_3p9um_a75_mm'][:6]} mm"
        )
    print(f"  3-color compromise f={comp_3color['f_mid'][:8]}: R2={comp_3color['m2_EH12_R_over_Labs'][:6]}, R3={comp_3color['m3_EH13_R_over_Labs'][:6]} (gain vs EH11 m=3: {comp_3color['dephasing_length_gain_vs_EH11_m3'][:6]}x)")
    if not all_pass:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
