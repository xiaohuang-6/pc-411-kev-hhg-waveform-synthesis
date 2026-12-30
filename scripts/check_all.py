#!/usr/bin/env python3
"""Master verification suite for PC-411:
- Refuses python3 -O / PYTHONOPTIMIZE
- Verifies SHA-256 manifest.json integrity
- Re-checks all theorem JSON invariants dynamically (T1-T5 + audit_report.json)
- Compiles & runs zero-dependency ISO C++17 crosscheck.cpp with -Werror and compares against Python
- Runs 36 isolated tamper tests (in temporary directory, never mutating repo)
- Checks zero .pyc/__pycache__ and zero forbidden PDF/.tex files inside repo
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile

if not __debug__ or sys.flags.optimize != 0:
    raise SystemExit("ERROR: python3 -O / PYTHONOPTIMIZE is refused.")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_kv(text: str) -> dict[str, float]:
    out = {}
    for tok in text.replace("\n", " ").split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            try:
                out[k] = float(v)
            except ValueError:
                pass
    return out


def validate_repo_data(base_dir: str, cpp_out_text: str) -> None:
    """Strict validation called both on the real repo and on every tamper-test copy."""
    # 1. Manifest verification
    mpath = os.path.join(base_dir, "manifest.json")
    assert os.path.isfile(mpath), "manifest.json missing"
    manifest = json.load(open(mpath, encoding="utf-8"))
    assert manifest.get("schema") == "pc-manifest/1", "bad manifest schema"
    assert manifest.get("problem") == "PC-411", "bad manifest problem"
    files = manifest["files"]
    assert len(files) == manifest["file_count"], "manifest file_count mismatch"
    for rel, expected_h in files.items():
        full = os.path.join(base_dir, rel)
        assert os.path.isfile(full), f"missing manifest file {rel}"
        assert sha256_file(full) == expected_h, f"sha256 mismatch for {rel}"

    # 2. Load JSONs
    t1 = json.load(open(os.path.join(base_dir, "data", "results_t1.json"), encoding="utf-8"))
    t2 = json.load(open(os.path.join(base_dir, "data", "results_t2.json"), encoding="utf-8"))
    t3 = json.load(open(os.path.join(base_dir, "data", "results_t3.json"), encoding="utf-8"))
    t4 = json.load(open(os.path.join(base_dir, "data", "results_t4.json"), encoding="utf-8"))
    t5 = json.load(open(os.path.join(base_dir, "data", "results_t5.json"), encoding="utf-8"))
    au = json.load(open(os.path.join(base_dir, "data", "audit_report.json"), encoding="utf-8"))

    # 3. Validate T1 invariants
    assert t1["checks"]["all_pass"] is True, "T1 all_pass false"
    assert t1["L2_global_bound"]["formula"] == "4*pi^2/9", "T1 formula mutated"
    assert t1["L2_unconstrained_mean_DC_bound"]["formula"] == "pi^2", "T1 DC formula mutated"
    assert t1["checks"]["dc_over_mono_gt3"] is True, "T1 DC gain <= 3"
    assert abs(float(t1["L2_unconstrained_mean_DC_bound"]["ratio_over_zeromean_L2"]) - 2.25) < 1e-8, "T1 DC/zero-mean ratio wrong"
    assert t1["sympy_proofs"]["f_dc_rms2_one"] is True and t1["sympy_proofs"]["f_dc_disp_zero"] is True and t1["sympy_proofs"]["f_dc_k_is_pi2"] is True, "T1 DC sympy proof failed"
    k_mono = float(t1["mono_exact"]["K_over_Urms"])
    k_l2 = float(t1["L2_global_bound"]["K_over_Urms"])
    k_12 = float(t1["band_limited_subsets"]["two_1_2"]["K_over_Urms"])
    k_13 = float(t1["band_limited_subsets"]["two_1_3"]["K_over_Urms"])
    k_123 = float(t1["band_limited_subsets"]["three_1_2_3"]["K_over_Urms"])
    k_linf = float(t1["Linf_fixed_peak_bang_bang"]["K_over_own_Urms"])
    assert abs(k_mono - 3.1731365667) < 1e-6, f"T1 mono wrong: {k_mono}"
    assert abs(k_l2 - 4.0 * 3.141592653589793**2 / 9.0) < 1e-10, "T1 L2 bound wrong"
    assert k_mono < k_13 < k_12 < k_123 < k_l2, "T1 hierarchy violated"
    assert k_linf < k_l2, "T1 L_inf > L2"
    assert t1["sympy_proofs"]["f_star_continuous_at_0"] is True, "T1 continuity failed"
    assert float(t1["band_limited_subsets"]["two_1_2"]["return_err"]) < 1e-60, "T1 return_err too large"

    # 4. Validate T2 invariants
    assert t2["checks"]["all_pass"] is True, "T2 all_pass false"
    assert t2["sympy_adk_check"]["matches_landau_lifshitz"] is True, "T2 ADK limit wrong"
    assert t2["checks"]["norm_ok"] is True, "T2 norm failed"
    r39 = t2["wavelength_sweeps"]["3.9"]["waveforms"]
    r20 = t2["wavelength_sweeps"]["2.0"]["waveforms"]
    assert r39["mono_1w"]["reaches_1keV_at_matched_eta"] is True, "T2 3.9um mono should reach 1 keV"
    assert r20["mono_1w"]["reaches_1keV_at_matched_eta"] is False, "T2 2.0um mono should not reach 1 keV"
    assert float(t2["wavelength_sweeps"]["3.0"]["waveforms"]["mono_1w"]["cutoff_matched_eta_eV"]) < 1000.0, "T2 3.0um mono should be <1 keV"
    assert t2["wavelength_sweeps"]["3.0"]["waveforms"]["gating_1w_3w_antiphase"]["reaches_1keV_at_matched_eta"] is True, "T2 3.0um flat-top should reach 1 keV"
    assert float(r39["t1_opt_1w_3w"]["proxy_ratio_vs_mono"]) > 10.0, "T2 odd 1w+3w proxy gain missing"
    assert float(r39["t1_opt_1w_2w_3w"]["eta_ratio_at_fixed_mono_energy"]) > 10.0, "T2 ionization penalty missing"
    assert float(r39["t1_opt_1w_2w_3w"]["crest_factor"]) > float(r39["mono_1w"]["crest_factor"]), "T2 crest wrong"
    assert t2["revision"] == 2, "T2 revision != 2"
    assert t2["withdrawn_rev1_pointwise_ranking"]["withdrawn"] is True, "T2 Rev1 singular ranking not withdrawn"
    assert t2["checks"]["caustic_diagnosis_ok"] is True, "T2 caustic diagnosis failed"
    assert t2["checks"]["three_color_dom_ok"] is True, "T2 3-color dominance check false"
    assert t2["checks"]["opt_sym_ok"] is True, "T2 shift symmetry false"
    assert t2["checks"]["opt_cutoff_ok"] is True, "T2 opt cutoff false"
    assert t2["checks"]["quad_conv_ok"] is True, "T2 quad conv false"
    assert t2["checks"]["rev_ex1_beats_t1_1w3w_narrow"] is True, "T2 rev_ex1 narrow check false"
    rev_ex1 = t2["reviewer_examples_3p9um"]["rev_1w_2w_r0p06_neg_sin"]
    rev_ex2 = t2["reviewer_examples_3p9um"]["rev_1w_2w_r0p02_neg_sin"]
    assert float(rev_ex1["band_short_ratio_vs_mono"]["990_1010"]) > 40.0, "T2 rev_ex1 B20 too low"
    assert float(rev_ex2["cutoff_refined_eV"]) > 1400.0, "T2 rev_ex2 cutoff too low"
    d_0525 = [r for r in t2["caustic_diagnosis_phi2_1p7437"] if r["r2"].startswith("0.0525")][0]
    d_0526 = [r for r in t2["caustic_diagnosis_phi2_1p7437"] if r["r2"].startswith("0.0526")][0]
    assert float(d_0526["pointwise_ratio_vs_mono_singular"]) > 400.0, "T2 caustic blow-up at r2=0.0526 missing"
    assert float(d_0526["band_950_1050_ratio"]) < 25.0 and abs(float(d_0525["band_950_1050_ratio"]) - float(d_0526["band_950_1050_ratio"])) < 1.0, "T2 finite band not smooth at caustic"
    assert float(t2["quadrature_convergence_check"]["mono_airy_vs_short_long_950_1050_rel_diff"]) < 0.05, "T2 Airy vs short+long check failed"
    opt39 = t2["ionization_constrained_optimization"]["3.9"]
    assert float(opt39["1w_2w"]["best_cutoff"]["cutoff_refined_eV"]) > float(t2["reviewer_examples_3p9um"]["mono_1w_refined"]["cutoff_refined_eV"]), "T2 opt 1w+2w cutoff <= mono"
    assert float(opt39["1w_3w"]["best_cutoff"]["cutoff_refined_eV"]) > float(opt39["1w_2w"]["best_cutoff"]["cutoff_refined_eV"]), "T2 opt 1w+3w cutoff <= 1w+2w"
    assert float(opt39["1w_3w"]["best_band_950_1050"]["band_short_ratio_vs_mono"]["950_1050"]) > float(opt39["1w_2w"]["best_band_950_1050"]["band_short_ratio_vs_mono"]["950_1050"]), "T2 B100 1w+3w <= 1w+2w"
    assert float(opt39["1w_3w"]["best_band_900_1100"]["band_short_ratio_vs_mono"]["900_1100"]) > float(opt39["1w_2w"]["best_band_900_1100"]["band_short_ratio_vs_mono"]["900_1100"]), "T2 B200 1w+3w <= 1w+2w"
    assert float(opt39["1w_3w"]["best_band_950_1050_dipole"]["band_dipole_ratio_vs_mono"]["950_1050"]) > float(opt39["1w_2w"]["best_band_950_1050_dipole"]["band_dipole_ratio_vs_mono"]["950_1050"]), "T2 dipole 1w+3w <= 1w+2w"
    assert float(opt39["1w_3w"]["best_band_950_1050_short_long"]["band_short_long_ratio_vs_mono"]["950_1050"]) > float(opt39["1w_2w"]["best_band_950_1050_short_long"]["band_short_long_ratio_vs_mono"]["950_1050"]), "T2 s+l 1w+3w <= 1w+2w"
    assert float(opt39["1w_3w"]["best_uniform_airy_950_1050"]["uniform_airy_ratio_vs_mono"]["950_1050"]) > float(opt39["1w_2w"]["best_uniform_airy_950_1050"]["uniform_airy_ratio_vs_mono"]["950_1050"]), "T2 Airy100 1w+3w <= 1w+2w"
    assert float(opt39["1w_3w"]["best_band_950_1050_plateau"]["band_short_ratio_vs_mono"]["950_1050"]) > float(opt39["1w_2w"]["best_band_950_1050_plateau"]["band_short_ratio_vs_mono"]["950_1050"]), "T2 plateau 1w+3w <= 1w+2w"
    assert float(opt39["1w_2w_3w"]["best_band_950_1050"]["band_short_ratio_vs_mono"]["950_1050"]) >= float(opt39["1w_3w"]["best_band_950_1050"]["band_short_ratio_vs_mono"]["950_1050"]), "T2 3-color B100 < 1w+3w"
    assert float(opt39["1w_2w_3w"]["best_band_990_1010"]["band_short_ratio_vs_mono"]["990_1010"]) >= float(opt39["1w_2w"]["best_band_990_1010"]["band_short_ratio_vs_mono"]["990_1010"]), "T2 3-color B20 < 1w+2w"

    # 5. Validate T3 invariants
    assert t3["checks"]["all_pass"] is True, "T3 all_pass false"
    assert t3["sympy_proofs"]["Y_matches_constant1999"] is True, "T3 Constant1999 failed"
    assert t3["sympy_proofs"]["pwg_a2_matches"] is True, "T3 pwg_a2 failed"
    p_eff = float(t3["p_eff_loglog_slope"])
    assert 1.4 < p_eff < 1.85, f"T3 p_eff out of range: {p_eff}"
    assert float(t3["noble_gases_at_1keV_NIST"]["Ne"]["sigma_ratio_vs_He"]) > 100.0, "T3 Ne/He ratio wrong"
    assert float(t3["noble_gases_at_1keV_NIST"]["Ar"]["sigma_ratio_vs_He"]) > 50.0, "T3 Ar/He ratio wrong"
    he39 = [r for r in t3["he_1keV_capillary_geometry"] if r["lambda_um"] == "3.9"][0]
    assert float(he39["L_loss_over_L_abs_eta85"]) > 2.0, "T3 L_loss/L_abs too small"

    # 6. Validate T4 invariants
    assert t4["checks"]["all_pass"] is True, "T4 all_pass false"
    assert t4["sympy_proofs"]["dz_scales_eta_m2"] is True, "T4 dz scaling failed"
    assert t4["sympy_proofs"]["saturated_yield_rho_cancels"] is True, "T4 rho cancel failed"
    assert t4["sympy_proofs"]["relative_exponents_vs_dz"]["marcatili_capillary_loss"] == -1, "T4 loss exp wrong"
    s1 = float([r["L_med_over_L_loss"] for r in t4["he_3p9um_scaling_ladder"] if r["eta_scale"] == "1"][0])
    s2 = float([r["L_med_over_L_loss"] for r in t4["he_3p9um_scaling_ladder"] if r["eta_scale"] == "2"][0])
    assert abs(s1 / s2 - 2.0) < 1e-6, "T4 loss halving failed"

    # 7. Validate T5 invariants
    assert t5["checks"]["all_pass"] is True, "T5 all_pass false"
    assert t5["sympy_proofs"]["R_m_pressure_invariant_ok"] is True, "T5 R_m failed"
    assert t5["sympy_proofs"]["f_lock_ok"] is True, "T5 f_lock failed"
    for row in t5["collinear_EH11_nogo_table"]:
        assert float(row["R_exact_Ldeph_over_Labs"]) < 0.05, "T5 no-go ratio >= 0.05"
    assert float(t5["three_color_modal_compromise_3p9um"]["dephasing_length_gain_vs_EH11_m3"]) > 10.0, "T5 modal gain too low"
    c3 = t5["three_color_modal_compromise_3p9um"]
    assert float(c3["L_loss_EH11_1w_mm"]) < float(c3["L_abs_mm"]), "T5 EH11 loss length should be < L_abs at a=75 um"
    assert float(c3["usable_Lmin_gain_with_loss_a75"]) < float(c3["dephasing_length_gain_vs_EH11_m3"]), "T5 loss-included gain must be < lossless gain"
    assert float(c3["a_min_Lloss3_eq_Labs_um"]) > 180.0, "T5 a_min_Lloss3_eq_Labs_um out of range"

    # 8. Validate audit_report.json
    assert au["schema"] == "pc-audit/1", "audit schema wrong"
    assert au["all_calculated_pass"] is True, "audit all_calculated_pass false"
    assert au["calculated_count"] == len(au["calculated"]), "audit calculated_count mismatch"
    assert au["flagged_count"] == len(au["flagged"]), "audit flagged_count mismatch"
    assert au["manual_count"] == len(au["manual"]), "audit manual_count mismatch"
    for m in au["manual"]:
        assert "pass" not in m and "verified" not in m and "confirmed" not in m, f"manual entry has fake boolean: {m['id']}"
    assert any(f["id"] == "flag_chipperfield_zero_mean_vs_dc_offset" for f in au["flagged"]), "Missing corrected Chipperfield flag"
    assert not any("different-norm" in json.dumps(f).lower() for f in au["flagged"]), "Old unsupported different-norm wording found"

    # 9. Cross-check C++17 outputs vs Python JSON
    kv = parse_kv(cpp_out_text)
    assert abs(kv["T1_MONO_K"] - k_mono) < 1e-10, "C++ T1_MONO_K mismatch"
    assert abs(kv["T1_L2_EXACT"] - k_l2) < 1e-10, "C++ T1_L2_EXACT mismatch"
    assert abs(kv["T1_BAND_1_2"] - k_12) < 1e-8, "C++ T1_BAND_1_2 mismatch"
    assert abs(kv["T1_BAND_1_3"] - k_13) < 1e-8, "C++ T1_BAND_1_3 mismatch"
    assert abs(kv["T1_BAND_1_2_3"] - k_123) < 1e-8, "C++ T1_BAND_1_2_3 mismatch"
    assert abs(kv["T1_LINF_OWN"] - k_linf) < 1e-10, "C++ T1_LINF_OWN mismatch"
    assert abs(kv["T1_L2_DC_EXACT"] - float(t1["L2_unconstrained_mean_DC_bound"]["K_over_Urms"])) < 1e-10, "C++ T1_L2_DC_EXACT mismatch"
    assert kv["DC_RMS_ERR"] < 1e-12 and kv["DC_DISP_ERR"] < 1e-12, "C++ DC Simpson error too large"
    assert abs(kv["T2_ETA_CRIT_3P9"] - float(t2["wavelength_sweeps"]["3.9"]["eta_crit_1keV"])) / kv["T2_ETA_CRIT_3P9"] < 1e-9, "C++ T2 eta_crit mismatch"
    assert abs(kv["T2_MONO_ERMS_3P9"] - float(r39["mono_1w"]["E_rms_matched_eta_au"])) < 1e-8, "C++ T2 E_rms mismatch"
    assert abs(kv["T2_EX1_ERMS"] - float(rev_ex1["E_rms_matched_eta_au"])) < 1e-8, "C++ T2 EX1 E_rms mismatch"
    assert abs(kv["T2_EX1_CUT_EV"] - float(rev_ex1["cutoff_refined_eV"])) < 0.05, "C++ T2 EX1 cutoff mismatch"
    assert abs(kv["T2_MONO_B100"] - float(t2["reviewer_examples_3p9um"]["mono_1w_refined"]["band_short"]["950_1050"])) / kv["T2_MONO_B100"] < 1e-7, "C++ T2 mono B100 mismatch"
    assert abs(kv["T2_EX1_B100_RAT"] - float(rev_ex1["band_short_ratio_vs_mono"]["950_1050"])) / kv["T2_EX1_B100_RAT"] < 1e-5, "C++ T2 ex1 B100 mismatch"
    assert abs(kv["T2_D0525_B100_RAT"] - float(d_0525["band_950_1050_ratio"])) / kv["T2_D0525_B100_RAT"] < 1e-5, "C++ T2 d0525 B100 mismatch"
    assert abs(kv["T2_OPT13_B100_RAT"] - float(opt39["1w_3w"]["best_band_950_1050"]["band_short_ratio_vs_mono"]["950_1050"])) / kv["T2_OPT13_B100_RAT"] < 1e-5, "C++ T2 opt13 B100 mismatch"
    lc4 = float([r["L_opt_over_Labs"] for r in t3["constant_1999_optimal_lengths"] if float(r["Lc_over_Labs"]) == 4.0][0])
    assert abs(kv["T3_LOPT_LC4"] - lc4) < 1e-10, "C++ T3 L_opt mismatch"
    assert abs(kv["T3_PWG85_BAR"] - float(he39["pwg_eta85_bar"])) / kv["T3_PWG85_BAR"] < 1e-9, "C++ T3 pwg mismatch"
    assert abs(kv["T3_LABS85_MM"] - float(he39["L_abs_eta85_mm"])) / kv["T3_LABS85_MM"] < 1e-9, "C++ T3 Labs mismatch"
    assert abs(kv["T3_LLOSS_MM"] - float(he39["L_loss_EH11_mm"])) / kv["T3_LLOSS_MM"] < 1e-9, "C++ T3 Lloss mismatch"
    assert abs(kv["T4_RATIO_ETA1"] - s1) < 1e-9 and abs(kv["T4_RATIO_ETA2"] - s2) < 1e-9, "C++ T4 ratio mismatch"
    r39_2 = [r for r in t5["collinear_EH11_nogo_table"] if r["lambda_um"] == "3.9" and r["m"] == 2][0]
    r39_3 = [r for r in t5["collinear_EH11_nogo_table"] if r["lambda_um"] == "3.9" and r["m"] == 3][0]
    assert abs(kv["T5_R2"] - float(r39_2["R_analytic_formula"])) < 1e-10, "C++ T5 R2 mismatch"
    assert abs(kv["T5_R3"] - float(r39_3["R_analytic_formula"])) < 1e-10, "C++ T5 R3 mismatch"
    assert abs(kv["T5_F22"] - float(t5["dual_pm_modal_locks"][0]["f_lock_analytic"])) < 1e-10, "C++ T5 f22 mismatch"
    assert abs(kv["T5_F33"] - float(t5["dual_pm_modal_locks"][2]["f_lock_analytic"])) < 1e-10, "C++ T5 f33 mismatch"
    assert abs(kv["T5_LL1_MM"] - float(c3["L_loss_EH11_1w_mm"])) < 1e-5, "C++ T5 LL1 mismatch"
    assert abs(kv["T5_LL2_MM"] - float(c3["L_loss_EH12_2w_mm"])) < 1e-5, "C++ T5 LL2 mismatch"
    assert abs(kv["T5_LL3_MM"] - float(c3["L_loss_EH13_3w_mm"])) < 1e-5, "C++ T5 LL3 mismatch"
    assert abs(kv["T5_LABS_MID_MM"] - float(c3["L_abs_mm"])) < 1e-5, "C++ T5 Labs_mid mismatch"
    assert abs(kv["T5_AMIN_LL3_UM"] - float(c3["a_min_Lloss3_eq_Labs_um"])) < 1e-4, "C++ T5 a_min_ll3 mismatch"

    # 10. Trace schema check
    tpath = os.path.join(base_dir, "trace", "events.jsonl")
    assert os.path.isfile(tpath), "trace/events.jsonl missing"
    with open(tpath, encoding="utf-8") as f:
        lines = [ln.strip() for ln in f if ln.strip()]
    assert len(lines) >= 6, "trace/events.jsonl too short"
    for ln in lines:
        ev = json.loads(ln)
        assert ev.get("schema") == "pc-trace/1", "bad trace schema"


def run_tamper_tests(cpp_out_text: str) -> int:
    def mutate_json(base: str, rel: str, fn) -> None:
        p = os.path.join(base, rel)
        d = json.load(open(p, encoding="utf-8"))
        fn(d)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(d, f, indent=2)
            f.write("\n")

    def rehash(base: str) -> None:
        mpath = os.path.join(base, "manifest.json")
        m = json.load(open(mpath, encoding="utf-8"))
        for rel in list(m["files"].keys()):
            full = os.path.join(base, rel)
            if os.path.isfile(full):
                m["files"][rel] = sha256_file(full)
        with open(mpath, "w", encoding="utf-8") as f:
            json.dump(m, f, indent=2)
            f.write("\n")

    def make_cases():
        return [
            ("01_manifest_corrupt_proof", lambda b: open(os.path.join(b, "proof.md"), "a").write("\nx\n"), False),
            ("02_manifest_bad_schema", lambda b: mutate_json(b, "manifest.json", lambda d: d.__setitem__("schema", "bad")), False),
            ("03_manifest_bad_problem", lambda b: mutate_json(b, "manifest.json", lambda d: d.__setitem__("problem", "PC-999")), False),
            ("04_manifest_wrong_count", lambda b: mutate_json(b, "manifest.json", lambda d: d.__setitem__("file_count", 1)), False),
            ("05_manifest_missing_file", lambda b: os.remove(os.path.join(b, "README.md")), False),
            ("06_t1_all_pass_false", lambda b: mutate_json(b, "data/results_t1.json", lambda d: d["checks"].__setitem__("all_pass", False)), True),
            ("07_t1_bad_formula", lambda b: mutate_json(b, "data/results_t1.json", lambda d: d["L2_global_bound"].__setitem__("formula", "pi^2")), True),
            ("08_t1_mono_shift", lambda b: mutate_json(b, "data/results_t1.json", lambda d: d["mono_exact"].__setitem__("K_over_Urms", "3.20")), True),
            ("09_t1_l2_bound_shift", lambda b: mutate_json(b, "data/results_t1.json", lambda d: d["L2_global_bound"].__setitem__("K_over_Urms", "10.0")), True),
            ("10_t1_hierarchy_flip", lambda b: mutate_json(b, "data/results_t1.json", lambda d: d["band_limited_subsets"]["two_1_3"].__setitem__("K_over_Urms", "3.90")), True),
            ("11_t1_return_err_large", lambda b: mutate_json(b, "data/results_t1.json", lambda d: d["band_limited_subsets"]["two_1_2"].__setitem__("return_err", "1e-5")), True),
            ("12_t2_all_pass_false", lambda b: mutate_json(b, "data/results_t2.json", lambda d: d["checks"].__setitem__("all_pass", False)), True),
            ("13_t2_adk_limit_false", lambda b: mutate_json(b, "data/results_t2.json", lambda d: d["sympy_adk_check"].__setitem__("matches_landau_lifshitz", False)), True),
            ("14_t2_2um_flag_flip", lambda b: mutate_json(b, "data/results_t2.json", lambda d: d["wavelength_sweeps"]["2.0"]["waveforms"]["mono_1w"].__setitem__("reaches_1keV_at_matched_eta", True)), True),
            ("15_t2_ionization_penalty_drop", lambda b: mutate_json(b, "data/results_t2.json", lambda d: d["wavelength_sweeps"]["3.9"]["waveforms"]["t1_opt_1w_2w_3w"].__setitem__("eta_ratio_at_fixed_mono_energy", "1.0")), True),
            ("16_t3_all_pass_false", lambda b: mutate_json(b, "data/results_t3.json", lambda d: d["checks"].__setitem__("all_pass", False)), True),
            ("17_t3_peff_oob", lambda b: mutate_json(b, "data/results_t3.json", lambda d: d.__setitem__("p_eff_loglog_slope", "2.5")), True),
            ("18_t3_ne_ratio_low", lambda b: mutate_json(b, "data/results_t3.json", lambda d: d["noble_gases_at_1keV_NIST"]["Ne"].__setitem__("sigma_ratio_vs_He", "1.0")), True),
            ("19_t3_const_sym_false", lambda b: mutate_json(b, "data/results_t3.json", lambda d: d["sympy_proofs"].__setitem__("Y_matches_constant1999", False)), True),
            ("20_t4_all_pass_false", lambda b: mutate_json(b, "data/results_t4.json", lambda d: d["checks"].__setitem__("all_pass", False)), True),
            ("21_t4_loss_exp_bad", lambda b: mutate_json(b, "data/results_t4.json", lambda d: d["sympy_proofs"]["relative_exponents_vs_dz"].__setitem__("marcatili_capillary_loss", 0)), True),
            ("22_t4_rho_cancel_false", lambda b: mutate_json(b, "data/results_t4.json", lambda d: d["sympy_proofs"].__setitem__("saturated_yield_rho_cancels", False)), True),
            ("23_t5_nogo_ratio_high", lambda b: mutate_json(b, "data/results_t5.json", lambda d: d["collinear_EH11_nogo_table"][0].__setitem__("R_exact_Ldeph_over_Labs", "0.5")), True),
            ("24_t5_flock_false", lambda b: mutate_json(b, "data/results_t5.json", lambda d: d["sympy_proofs"].__setitem__("f_lock_ok", False)), True),
            ("25_t5_modal_gain_low", lambda b: mutate_json(b, "data/results_t5.json", lambda d: d["three_color_modal_compromise_3p9um"].__setitem__("dephasing_length_gain_vs_EH11_m3", "1.0")), True),
            ("26_audit_pass_false", lambda b: mutate_json(b, "data/audit_report.json", lambda d: d.__setitem__("all_calculated_pass", False)), True),
            ("27_audit_manual_fake_bool", lambda b: mutate_json(b, "data/audit_report.json", lambda d: d["manual"][0].__setitem__("verified", True)), True),
            ("28_trace_bad_schema", lambda b: open(os.path.join(b, "trace/events.jsonl"), "w").write('{"schema":"bad"}\n'), True),
            ("29_t1_dc_formula_bad", lambda b: mutate_json(b, "data/results_t1.json", lambda d: d["L2_unconstrained_mean_DC_bound"].__setitem__("formula", "4*pi^2")), True),
            ("30_t2_rev_ex1_b20_low", lambda b: mutate_json(b, "data/results_t2.json", lambda d: d["reviewer_examples_3p9um"]["rev_1w_2w_r0p06_neg_sin"]["band_short_ratio_vs_mono"].__setitem__("990_1010", "10.0")), True),
            ("31_t5_loss_ignored_a75", lambda b: mutate_json(b, "data/results_t5.json", lambda d: d["three_color_modal_compromise_3p9um"].__setitem__("usable_Lmin_gain_with_loss_a75", "50.0")), True),
            ("32_audit_chipperfield_wrong_norm", lambda b: mutate_json(b, "data/audit_report.json", lambda d: d["flagged"][2].__setitem__("issue", "different-norm bound")), True),
            ("33_t2_rev2_not_withdrawn", lambda b: mutate_json(b, "data/results_t2.json", lambda d: d["withdrawn_rev1_pointwise_ranking"].__setitem__("withdrawn", False)), True),
            ("34_t2_caustic_blowup_hidden", lambda b: mutate_json(b, "data/results_t2.json", lambda d: [r for r in d["caustic_diagnosis_phi2_1p7437"] if r["r2"].startswith("0.0526")][0].__setitem__("pointwise_ratio_vs_mono_singular", "50.0")), True),
            ("35_t2_band100_ranking_flip", lambda b: mutate_json(b, "data/results_t2.json", lambda d: d["ionization_constrained_optimization"]["3.9"]["1w_3w"]["best_band_950_1050"]["band_short_ratio_vs_mono"].__setitem__("950_1050", "10.0")), True),
            ("36_t2_airy_conv_broken", lambda b: mutate_json(b, "data/results_t2.json", lambda d: d["quadrature_convergence_check"].__setitem__("mono_airy_vs_short_long_950_1050_rel_diff", "0.5")), True),
        ]

    cases = make_cases()
    rejected = 0
    with tempfile.TemporaryDirectory(prefix="pc411_tamper_") as tmp:
        for name, mutate, do_rehash in cases:
            copy_dir = os.path.join(tmp, name)
            shutil.copytree(ROOT, copy_dir, ignore=shutil.ignore_patterns(".git", "__pycache__", "work"))
            mutate(copy_dir)
            if do_rehash:
                rehash(copy_dir)
            try:
                validate_repo_data(copy_dir, cpp_out_text)
            except Exception:
                rejected += 1
            else:
                raise AssertionError(f"Tamper test {name} was NOT rejected!")
    assert rejected == len(cases)
    return rejected


def main() -> None:
    # Check hygiene: zero pyc, zero __pycache__, zero redistributed PDFs / .tex
    pyc_count = 0
    pdf_tex_count = 0
    for dp, dns, fns in os.walk(ROOT):
        if ".git" in dns:
            dns.remove(".git")
        if "work" in dns:
            dns.remove("work")
        if "__pycache__" in dns:
            pyc_count += 1
        for fn in fns:
            if fn.endswith((".pyc", ".pyo")):
                pyc_count += 1
            if fn.endswith((".pdf", ".tex")):
                pdf_tex_count += 1
    assert pyc_count == 0, f"Found {pyc_count} pyc/__pycache__ entries"
    assert pdf_tex_count == 0, f"Found {pdf_tex_count} redistributed pdf/tex files"

    # Compile & run ISO C++17 crosscheck.cpp in temp dir (zero repo mutation!)
    with tempfile.TemporaryDirectory(prefix="pc411_cpp_") as tmp:
        exe = os.path.join(tmp, "crosscheck")
        subprocess.run(
            ["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Wpedantic", "-Werror",
             os.path.join(ROOT, "scripts", "crosscheck.cpp"), "-o", exe, "-lm"],
            check=True,
        )
        proc = subprocess.run([exe], check=True, capture_output=True, text=True)
        cpp_out = proc.stdout

    # Check stored crosscheck_out.txt byte-identical
    stored_cpp = open(os.path.join(ROOT, "data", "crosscheck_out.txt"), encoding="utf-8").read()
    assert cpp_out == stored_cpp, "C++17 output differs from data/crosscheck_out.txt"

    validate_repo_data(ROOT, cpp_out)
    n_tamper = run_tamper_tests(cpp_out)
    print(f"PC-411 CHECK_ALL: PASS")
    print(f"MANIFEST: PASS")
    print(f"THEOREMS_T1_T5: PASS")
    print(f"AUDIT: PASS")
    print(f"CPP17_WERROR_CROSSCHECK: PASS (byte-identical)")
    print(f"TAMPER_TESTS: {n_tamper}/{n_tamper} rejected")
    print(f"PYC_COUNT: {pyc_count}")
    print(f"PDF_TEX_COUNT: {pdf_tex_count}")


if __name__ == "__main__":
    main()
