import json
import os
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from pathlib import Path
import sys
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
import config
V2_DIR = str(config.CLEAN_DIR)
AUDIT_DIR = str(config.AUDIT_DIR)
FEAT_DIR = str(config.FEAT_DIR)
PREPARED_DIR = str(config.PREPARED_DIR)


def main():
    report = {"csv_checks": {}, "rf_residual_leakage_test": {}, "all_invariants_passed": True}

    csv_files = [
        "main_benchmark_per_seed.csv",
        "main_benchmark_summary.csv",
        "latent_confounding_audit_per_seed.csv",
        "latent_confounding_audit_summary.csv",
        "ablation_per_seed.csv",
        "ablation_summary.csv",
        "kshot_per_seed.csv",
        "kshot_summary.csv",
        "topM_per_seed.csv",
        "topM_summary.csv",
        "transfer_stratified_per_seed.csv",
        "transfer_stratified_summary.csv",
        "gwas_pc_plat_sex_adj_clumped_top30.csv",
    ]

    for fn in csv_files:
        p = os.path.join(V2_DIR, fn)
        df = pd.read_csv(p)

        check_cols = [c for c in df.columns if c not in ("best_pT", "n_snps")]
        n_nan = int(df[check_cols].isna().sum().sum())
        ok_seeds = True
        if "n_seeds" in df.columns:
            ok_seeds = bool((df["n_seeds"] == 5).all())
        ok_bounds = True
        for mc in ("ACC", "AUC", "F1", "ACC_mean", "AUC_mean", "F1_mean"):
            if mc in df.columns:
                if not ((df[mc] >= 0.0).all() and (df[mc] <= 1.0).all()):
                    ok_bounds = False
        report["csv_checks"][fn] = {
            "rows": int(len(df)),
            "n_nan_core": n_nan,
            "all_5_seeds": ok_seeds,
            "metrics_in_0_1": ok_bounds,
        }
        if n_nan > 0 or not ok_seeds or not ok_bounds:
            report["all_invariants_passed"] = False


    df_coh = pd.read_csv(os.path.join(AUDIT_DIR, "cohort_forensic_audited_1154.csv"))
    unrel = np.load(os.path.join(AUDIT_DIR, "unrelated_mask_131k.npy"))
    keep = np.where(unrel)[0]
    df_u = df_coh.iloc[keep].reset_index(drop=True)
    y = df_u["Label"].values.astype(np.int64)
    plat = (df_u["Platform"].values == "Illumina_Human610_Quad (ADNI-1)").astype(np.int64)
    sex = (df_u["inferred_sex"].values == "Male").astype(np.int64)

    X_mm = np.memmap(os.path.join(PREPARED_DIR, "X_int8.dat"), dtype=np.int8, mode="r", shape=(1154, 50000))
    X = np.array(X_mm[keep, :5000], dtype=np.float32)
    del X_mm
    idx = np.arange(len(y))
    tr, te = train_test_split(idx, test_size=0.20, random_state=42, stratify=y)

    miss = X[tr] < 0
    mu = np.sum(np.where(miss, 0.0, X[tr]), axis=0) / np.maximum(np.sum(~miss, axis=0), 1)
    Xtr = X[tr].copy()
    Xte = X[te].copy()
    for arr in (Xtr, Xte):
        m = arr < 0
        if np.any(m):
            arr[m] = np.take(mu, np.where(m)[1])


    rf_raw_plat = RandomForestClassifier(n_estimators=100, max_depth=8, n_jobs=-1, random_state=42).fit(Xtr, plat[tr])
    auc_raw_plat = float(roc_auc_score(plat[te], rf_raw_plat.predict_proba(Xte)[:, 1]))
    rf_raw_ad = RandomForestClassifier(n_estimators=100, max_depth=8, n_jobs=-1, random_state=42).fit(Xtr, y[tr])
    auc_raw_ad = float(roc_auc_score(y[te], rf_raw_ad.predict_proba(Xte)[:, 1]))


    Ctr = np.column_stack([np.ones(len(tr)), plat[tr], sex[tr]])
    Cte = np.column_stack([np.ones(len(te)), plat[te], sex[te]])
    beta = np.linalg.pinv(Ctr) @ Xtr
    Rtr = Xtr - Ctr @ beta
    Rte = Xte - Cte @ beta

    rf_res_plat = RandomForestClassifier(n_estimators=100, max_depth=8, n_jobs=-1, random_state=42).fit(Rtr, plat[tr])
    auc_res_plat = float(roc_auc_score(plat[te], rf_res_plat.predict_proba(Rte)[:, 1]))
    rf_res_ad = RandomForestClassifier(n_estimators=100, max_depth=8, n_jobs=-1, random_state=42).fit(Rtr, y[tr])
    auc_res_ad = float(roc_auc_score(y[te], rf_res_ad.predict_proba(Rte)[:, 1]))

    report["rf_residual_leakage_test"] = {
        "RF_raw_to_Platform_AUC": auc_raw_plat,
        "RF_raw_to_AD_AUC": auc_raw_ad,
        "RF_PlatSexResid_to_Platform_AUC": auc_res_plat,
        "RF_PlatSexResid_to_AD_AUC": auc_res_ad,
        "diagnosis": (
            "CONFIRMED: Linearly residualizing discrete {0,1,2} genotypes on binary Platform/Sex "
            "creates covariate-specific fractional offsets (e.g., 0 - beta_plat vs 0) that nonlinear "
            "decision trees (Random Forest) exploit to recover Platform with near-perfect AUC, "
            "explaining why RF jumps to ~0.60 (= Covariates-Only AUC 0.616) while linear ElasticNet stays at ~0.506!"
            if auc_res_plat > 0.85
            else "No nonlinear residual recovery detected."
        ),
    }

    with open(os.path.join(V2_DIR, "v2_invariant_audit_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
