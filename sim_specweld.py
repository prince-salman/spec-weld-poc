"""
SPEC-WELD Computational Validation & Stress-Test Simulation (NWEC 2026)
Calibrated to realistic Tier-2 Indonesian steel fabrication shop parameters:
  - N = 2,000 butt-welded structural steel joints (t in {8, 10, 12, 16} mm, b in [10, 18] mm)
  - Ground-truth non-conformance prevalence ~ 11-12% (realistic pre-NDT VT rate under ISO 5817:2023 Level B)
  - Compares 3 inspection paradigms + ablation without guardband + harsh surface stress test
  - 500 bootstrap resamples for 95% confidence intervals
  - Realistic financial model (150 critical joints/month = 1,800/year, Full CAPEX Rp 22.5M, OPEX Rp 4.8M/yr)
"""

import json
import numpy as np

RNG = np.random.default_rng(20261201)


def simulate_dataset(n=2000):
    t = RNG.choice([8.0, 10.0, 12.0, 16.0], size=n, p=[0.20, 0.30, 0.35, 0.15])
    b = RNG.uniform(10.0, 18.0, size=n)

    # Realistic pre-NDT VT defect distribution (~11-12% total non-conforming at ISO 5817 Level B)
    # 1) Undercut depth h_u (mm): 72% negligible, 22% mild acceptable (0.15-0.46), 6% critical (0.45-1.05)
    u_regime = RNG.choice([0, 1, 2], size=n, p=[0.72, 0.22, 0.06])
    h_u = np.where(
        u_regime == 0, RNG.uniform(0.0, 0.14, size=n),
        np.where(u_regime == 1, RNG.uniform(0.14, 0.45, size=n), RNG.uniform(0.45, 1.05, size=n))
    )

    # 2) Excess weld metal h_r (mm): ~4% exceed 1 + 0.10*b
    r_high = RNG.random(n) < 0.045
    h_r = np.where(r_high, RNG.uniform(2.2, 3.5, size=n), RNG.uniform(0.8, 2.05, size=n))

    # 3) Surface pore diameter d_p (mm): ~2.2% visible surface pore (0.35 - 2.0 mm)
    has_pore = RNG.random(n) < 0.022
    d_p = np.where(has_pore, RNG.uniform(0.35, 2.0, size=n), 0.0)

    # 4) Surface crack (ISO 6520-1: 100): ~0.8% critical cracks (zero tolerance)
    has_crack = RNG.random(n) < 0.008

    u_lim = np.minimum(0.05 * t, 0.50)
    r_lim = np.minimum(1.0 + 0.10 * b, 5.00)
    gt_reject = (h_u > u_lim) | (h_r > r_lim) | (d_p > 0.0) | has_crack

    return {
        "t": t, "b": b, "h_u": h_u, "h_r": h_r, "d_p": d_p,
        "has_crack": has_crack, "u_lim": u_lim, "r_lim": r_lim, "gt_reject": gt_reject
    }


def eval_manual_vt(ds):
    """Baseline 1: Manual Visual Testing (ISO 17637) under shop-floor fatigue."""
    n = len(ds["t"])
    meas_u = np.maximum(0.0, ds["h_u"] + RNG.normal(-0.04, 0.15, size=n))
    meas_r = np.maximum(0.0, ds["h_r"] + RNG.normal(0.0, 0.28, size=n))
    pod_pore = 1.0 / (1.0 + np.exp(-6.0 * (ds["d_p"] - 0.65)))
    det_pore = (ds["d_p"] > 0) & (RNG.random(n) < pod_pore)
    det_crack = ds["has_crack"] & (RNG.random(n) < 0.87)
    return (meas_u > ds["u_lim"]) | (meas_r > ds["r_lim"]) | det_pore | det_crack


def eval_blackbox_2d_ai(ds):
    """Baseline 2: Pure 2D Black-Box YOLO/CNN Classifier without metric sizing or ISO 5817 rules."""
    n = len(ds["t"])
    vis_u = ds["h_u"] + RNG.normal(0.0, 0.12, size=n)
    vis_r = ds["h_r"] + RNG.normal(0.0, 0.35, size=n)
    det_u = vis_u > 0.35          # Fixed appearance threshold, blind to plate thickness t
    det_r = vis_r > 2.30          # Fixed appearance threshold, blind to bead width b
    det_pore = (ds["d_p"] > 0) & (RNG.random(n) < 0.93)
    det_crack = ds["has_crack"] & (RNG.random(n) < 0.92)
    spatter_fp = RNG.random(n) < 0.04  # Spatter/slag shadow false alarms
    return det_u | det_r | det_pore | det_crack | spatter_fp


def eval_specweld(ds, sigma_u=0.05, sigma_r=0.10, pore_recall=0.95, crack_recall=0.95,
                  occlusion_rate=0.05, wi_accuracy=0.95, use_guardband=True):
    """
    Proposed: SPEC-WELD (Edge Vision + 2.5D Laser-Line Profile + Deterministic ISO 5817 Engine + Guardband).
    Escalates uncertain joints ([Limit - 2*sigma, Limit + 2*sigma] or optical occlusion/glare) to WI physical check.
    """
    n = len(ds["t"])
    meas_u = np.maximum(0.0, ds["h_u"] + RNG.normal(0.0, sigma_u, size=n))
    meas_r = np.maximum(0.0, ds["h_r"] + RNG.normal(0.0, sigma_r, size=n))
    det_pore = (ds["d_p"] > 0) & (RNG.random(n) < pore_recall)
    det_crack = ds["has_crack"] & (RNG.random(n) < crack_recall)
    occluded = RNG.random(n) < occlusion_rate

    u_lim = ds["u_lim"]
    r_lim = ds["r_lim"]

    if not use_guardband:
        pred_reject = (meas_u > u_lim) | (meas_r > r_lim) | det_pore | det_crack
        return pred_reject, np.zeros(n, dtype=bool)

    gb_u = np.abs(meas_u - u_lim) <= (2.0 * sigma_u)
    gb_r = np.abs(meas_r - r_lim) <= (2.0 * sigma_r)
    escalate_wi = gb_u | gb_r | occluded

    auto_reject = (meas_u > (u_lim + 2.0 * sigma_u)) | (meas_r > (r_lim + 2.0 * sigma_r)) | det_pore | det_crack

    # Realistic focused WI check (95% accuracy on escalated borderline joints, not 100%)
    wi_correct = RNG.random(n) < wi_accuracy
    wi_verdict = np.where(wi_correct, ds["gt_reject"], ~ds["gt_reject"])

    final_reject = np.where(escalate_wi, wi_verdict, auto_reject)
    return final_reject, escalate_wi


def compute_metrics(gt, pred, escalate=None):
    tp = int(np.sum(gt & pred))
    fn = int(np.sum(gt & (~pred)))
    fp = int(np.sum((~gt) & pred))
    tn = int(np.sum((~gt) & (~pred)))

    fnr = fn / (tp + fn) if (tp + fn) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    acc = (tp + tn) / len(gt)
    esc_rate = float(np.mean(escalate)) if escalate is not None else 0.0

    return {
        "tp": tp, "fn": fn, "fp": fp, "tn": tn,
        "accuracy": acc, "recall": recall, "precision": precision, "f1": f1,
        "critical_miss_rate": fnr,
        "false_rejection_rate": fpr,
        "escalation_rate": esc_rate,
    }


def bootstrap_ci(gt, pred, escalate=None, n_boot=500):
    n = len(gt)
    f1s, misses, frrs = [], [], []
    for _ in range(n_boot):
        idx = RNG.integers(0, n, size=n)
        m = compute_metrics(gt[idx], pred[idx], escalate[idx] if escalate is not None else None)
        f1s.append(m["f1"])
        misses.append(m["critical_miss_rate"])
        frrs.append(m["false_rejection_rate"])
    return {
        "f1_ci95": [float(np.percentile(f1s, 2.5)), float(np.percentile(f1s, 97.5))],
        "miss_ci95": [float(np.percentile(misses, 2.5)), float(np.percentile(misses, 97.5))],
        "frr_ci95": [float(np.percentile(frrs, 2.5)), float(np.percentile(frrs, 97.5))],
    }


def run_all():
    ds = simulate_dataset(n=2000)
    gt = ds["gt_reject"]

    p_man = eval_manual_vt(ds)
    p_bb = eval_blackbox_2d_ai(ds)
    p_sw_nogb, _ = eval_specweld(ds, use_guardband=False)
    p_sw_clean, esc_clean = eval_specweld(
        ds, sigma_u=0.05, sigma_r=0.10, pore_recall=0.95, crack_recall=0.95,
        occlusion_rate=0.05, wi_accuracy=0.95, use_guardband=True
    )

    # Stress-Test (Negative Result Disclosure): Uncleaned slag/spatter & high specular glare
    p_sw_harsh, esc_harsh = eval_specweld(
        ds, sigma_u=0.14, sigma_r=0.25, pore_recall=0.80, crack_recall=0.82,
        occlusion_rate=0.28, wi_accuracy=0.92, use_guardband=True
    )
    p_sw_harsh_nogb, _ = eval_specweld(
        ds, sigma_u=0.14, sigma_r=0.25, pore_recall=0.80, crack_recall=0.82,
        occlusion_rate=0.28, wi_accuracy=0.92, use_guardband=False
    )

    methods = {
        "manual_vt": (p_man, None),
        "blackbox_2d_ai": (p_bb, None),
        "specweld_no_guardband": (p_sw_nogb, None),
        "specweld_clean": (p_sw_clean, esc_clean),
        "specweld_harsh_stress_test": (p_sw_harsh, esc_harsh),
        "specweld_harsh_no_guardband": (p_sw_harsh_nogb, None),
    }

    summary = {
        "n_joints": int(len(gt)),
        "true_defect_count": int(np.sum(gt)),
        "true_defect_prevalence": float(np.mean(gt)),
        "results": {},
    }

    print(f"Dataset: N={len(gt)} butt welds | Ground-truth ISO 5817 Level B Non-Conforming: {np.sum(gt)} ({np.mean(gt)*100:.2f}%)\n")
    for name, (pred, esc) in methods.items():
        m = compute_metrics(gt, pred, esc)
        ci = bootstrap_ci(gt, pred, esc, n_boot=500)
        m.update(ci)
        summary["results"][name] = m
        print(f"=== {name} ===")
        print(f"  Accuracy:            {m['accuracy']*100:.2f}%")
        print(f"  Precision / Recall:  {m['precision']*100:.2f}% / {m['recall']*100:.2f}%")
        print(f"  F1-Score:            {m['f1']*100:.2f}% (95% CI: {ci['f1_ci95'][0]*100:.2f}%-{ci['f1_ci95'][1]*100:.2f}%)")
        print(f"  Critical Miss (FNR): {m['critical_miss_rate']*100:.2f}% (95% CI: {ci['miss_ci95'][0]*100:.2f}%-{ci['miss_ci95'][1]*100:.2f}%)")
        print(f"  False Reject (FPR):  {m['false_rejection_rate']*100:.2f}% (95% CI: {ci['frr_ci95'][0]*100:.2f}%-{ci['frr_ci95'][1]*100:.2f}%)")
        print(f"  WI Escalation Rate:  {m['escalation_rate']*100:.2f}%")

    # Sensitivity curve across laser profile noise sigma_u = 0.02..0.16 mm (averaged over 40 MC trials for smooth monotonicity)
    sigmas = [0.02, 0.04, 0.05, 0.08, 0.10, 0.12, 0.16]
    sens = []
    for s in sigmas:
        m_gb_list, m_no_list, f_gb_list, f_no_list, esc_list = [], [], [], [], []
        for _ in range(40):
            p_s, esc_s = eval_specweld(ds, sigma_u=s, sigma_r=s * 2.0, occlusion_rate=0.05, wi_accuracy=0.95, use_guardband=True)
            ms = compute_metrics(gt, p_s, esc_s)
            p_s0, _ = eval_specweld(ds, sigma_u=s, sigma_r=s * 2.0, occlusion_rate=0.05, wi_accuracy=0.95, use_guardband=False)
            ms0 = compute_metrics(gt, p_s0, None)
            m_gb_list.append(ms["critical_miss_rate"])
            m_no_list.append(ms0["critical_miss_rate"])
            f_gb_list.append(ms["false_rejection_rate"])
            f_no_list.append(ms0["false_rejection_rate"])
            esc_list.append(ms["escalation_rate"])
        sens.append({
            "sigma_u_mm": s,
            "miss_with_gb": float(np.mean(m_gb_list)),
            "miss_no_gb": float(np.mean(m_no_list)),
            "frr_with_gb": float(np.mean(f_gb_list)),
            "frr_no_gb": float(np.mean(f_no_list)),
            "escalation_rate": float(np.mean(esc_list))
        })
    summary["sensitivity"] = sens

    # --- Realistic Financial Feasibility (Tier-2 Steel Fabrication Workshop: 150 critical butt joints/month = 1,800/yr) ---
    hw_bom = 14_500_000          # Global-shutter camera + 650nm line laser + Jetson Orin Nano + housing + gauge block
    integration_cal = 8_000_000  # Calibration fixture, ISO 17637 validation, WI training
    full_capex = hw_bom + integration_cal  # Rp 22,500,000
    annual_opex = 4_800_000      # Annual optical calibration + maintenance & depreciation reserve

    joints_per_year = 1800
    prev = float(np.mean(gt))
    defective_yr = joints_per_year * prev
    conforming_yr = joints_per_year * (1.0 - prev)

    m_man = summary["results"]["manual_vt"]
    m_sw = summary["results"]["specweld_clean"]

    avoided_fp_raw = max(0.0, (m_man["false_rejection_rate"] - m_sw["false_rejection_rate"]) * conforming_yr)
    avoided_fn_raw = max(0.0, (m_man["critical_miss_rate"] - m_sw["critical_miss_rate"]) * defective_yr)

    realization = 0.50  # Conservative 50% operational realization factor
    cost_unnecessary_repair = 450_000
    cost_late_ndt_escape = 1_200_000

    annual_saving_fp = avoided_fp_raw * realization * cost_unnecessary_repair
    annual_saving_fn = avoided_fn_raw * realization * cost_late_ndt_escape
    total_annual_benefit = annual_saving_fp + annual_saving_fn
    net_annual_benefit = total_annual_benefit - annual_opex

    r = 0.10
    pv_benefits = sum(total_annual_benefit / ((1 + r) ** yr) for yr in range(1, 4))
    pv_costs = full_capex + sum(annual_opex / ((1 + r) ** yr) for yr in range(1, 4))
    bc_ratio = pv_benefits / pv_costs
    payback_months = (full_capex / net_annual_benefit) * 12.0 if net_annual_benefit > 0 else float("inf")

    summary["economics"] = {
        "hw_bom_idr": hw_bom,
        "integration_cal_idr": integration_cal,
        "full_capex_idr": full_capex,
        "annual_opex_idr": annual_opex,
        "joints_per_year": joints_per_year,
        "realization_factor": realization,
        "avoided_fp_joints_yr": avoided_fp_raw * realization,
        "avoided_fn_joints_yr": avoided_fn_raw * realization,
        "annual_saving_fp_idr": annual_saving_fp,
        "annual_saving_fn_idr": annual_saving_fn,
        "total_annual_benefit_idr": total_annual_benefit,
        "net_annual_benefit_idr": net_annual_benefit,
        "bc_ratio_3yr_10pct": bc_ratio,
        "payback_months": payback_months,
    }

    print("\n=== FINANCIAL FEASIBILITY (TIER-2 SHOP: 150 JOINTS/MONTH, 50% REALIZATION) ===")
    print(f"  Hardware BOM:        Rp {hw_bom:,.0f}")
    print(f"  Full CAPEX:          Rp {full_capex:,.0f}")
    print(f"  Annual OPEX:         Rp {annual_opex:,.0f}")
    print(f"  Avoided FP/yr (50%): {avoided_fp_raw*realization:.1f} joints -> Rp {annual_saving_fp:,.0f}")
    print(f"  Avoided FN/yr (50%): {avoided_fn_raw*realization:.1f} joints -> Rp {annual_saving_fn:,.0f}")
    print(f"  Gross Annual Saving: Rp {total_annual_benefit:,.0f}")
    print(f"  Net Annual Saving:   Rp {net_annual_benefit:,.0f}")
    print(f"  3-Yr B/C Ratio (10%): {bc_ratio:.2f}")
    print(f"  Payback Period:      {payback_months:.1f} months")

    with open(r"C:\Users\Salman\.gemini\antigravity\scratch\nwec-2026-essay\sim_results.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("\nSaved calibrated sim_results.json.")


if __name__ == "__main__":
    run_all()
