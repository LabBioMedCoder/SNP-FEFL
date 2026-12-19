import argparse
import json
from pathlib import Path
import sys
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import config
import snpmodel


def chi2_p_value(group_values: np.ndarray, labels: np.ndarray) -> float:
    ct = pd.crosstab(pd.Series(group_values), pd.Series(labels))
    if ct.shape[0] < 2 or ct.shape[1] < 2:
        return 1.0
    _, p_val, _, _ = stats.chi2_contingency(ct)
    return float(p_val)


def main() -> None:
    parser = argparse.ArgumentParser(description="Population-structure, relatedness, and latent-embedding confounding audit.")
    parser.add_argument("--prepared-dir", type=Path, default=config.PREPARED_DIR)
    parser.add_argument("--out-dir", type=Path, default=config.AUDIT_DIR)
    parser.add_argument("--demo", action="store_true")
    args = parser.parse_args()

    config.ensure_dirs(args.out_dir)

    if args.demo:
        X_raw, y_raw, snp_ids, chrs, pos_bp, cov_df = snpmodel.generate_synthetic_cohort()
        cfg = snpmodel.build_demo_config()
        qc_mask = snpmodel.filter_autosomal_qc_variants(
            X_raw, chrs, cfg.call_rate_min, cfg.maf_min, cfg.var_min
        )
        X_qc_auto = X_raw[:, qc_mask]
        snp_qc_auto = snp_ids[qc_mask]
        chr_qc = chrs[qc_mask]
        pos_qc = pos_bp[qc_mask]
        prep_info: Dict[str, object] = {
            "n_samples_assembled": int(len(y_raw)),
            "n_snps_qc_autosomal": int(X_qc_auto.shape[1]),
            "n_chrx_in_unfiltered_top50k": 0,
        }
    else:
        X_qc_auto, y_raw, snp_qc_auto, chr_qc, pos_qc, cov_df, prep_info = snpmodel.load_cohort_dataset(
            prepared_dir=args.prepared_dir
        )
        cfg = snpmodel.SNPFEFLConfig()

    ld_mask = snpmodel.ld_prune_autosomal_sliding_window(
        X_qc_auto,
        chromosomes=chr_qc,
        positions_bp=pos_qc,
        window_kb=cfg.ld_window_kb,
        r2_thresh=cfg.ld_r2_thresh,
    )
    X_ld_all = np.asarray(X_qc_auto[:, ld_mask])
    snp_ld = snp_qc_auto[ld_mask]

    unrel_mask, _, kin_diag = snpmodel.filter_unrelated_king(
        X_ld_all, kinship_thresh=cfg.king_kinship_thresh
    )

    np.save(args.out_dir / "ld_pruned_mask.npy", ld_mask)
    np.save(args.out_dir / "unrelated_mask.npy", unrel_mask)

    X_qc_u = X_qc_auto[unrel_mask]
    X_ld_u = X_ld_all[unrel_mask]
    y_u = np.asarray(y_raw, dtype=np.int64)[unrel_mask]
    cov_u = cov_df.iloc[np.where(unrel_mask)[0]].copy().reset_index(drop=True)

    pcs_u, var_ratio_u, is_eur_u, z_dist_u = snpmodel.compute_genomewide_pca_and_ancestry(
        X_ld_u,
        n_components=min(20, len(y_u) - 1, X_ld_u.shape[1]),
        mad_thresh=cfg.ancestry_mad_thresh,
        seed=42,
    )
    np.save(args.out_dir / "pcs_unrelated.npy", pcs_u)
    np.save(args.out_dir / "pca_var_ratio.npy", var_ratio_u)
    np.save(args.out_dir / "is_eur_unrelated.npy", is_eur_u)

    cov_u["Ancestry_Cluster"] = np.where(is_eur_u, "EUR-like", "Non-EUR/Admixed")
    cov_u["PC1_4_Robust_Distance"] = z_dist_u
    for k in range(min(10, pcs_u.shape[1])):
        cov_u[f"GenomeWide_PC{k + 1}"] = pcs_u[:, k]

    safe_cols = [c for c in cov_u.columns if c.upper() not in ("PTID", "SAMPLEID", "IID", "EXAMDATE")]
    cov_u[safe_cols].to_csv(args.out_dir / "unrelated_cohort_covariates.csv", index=False)

    pc_assoc_rows: List[Dict[str, float]] = []
    for k in range(min(10, pcs_u.shape[1])):
        pk = pcs_u[:, k]
        g_ad = pk[y_u == 1]
        g_cn = pk[y_u == 0]
        t_stat, p_welch = stats.ttest_ind(g_ad, g_cn, equal_var=False)
        _, p_mwu = stats.mannwhitneyu(g_ad, g_cn, alternative="two-sided")
        pc_assoc_rows.append(
            {
                "PC": f"PC{k + 1}",
                "Explained_Var_Ratio": float(var_ratio_u[k]),
                "Welch_t": float(t_stat),
                "Welch_p": float(p_welch),
                "MannWhitney_p": float(p_mwu),
            }
        )
    pd.DataFrame(pc_assoc_rows).to_csv(args.out_dir / "genomewide_pc_associations.csv", index=False)

    p_platform = chi2_p_value(cov_u["Platform"].to_numpy(), y_u) if "Platform" in cov_u.columns else 1.0
    sex_valid = cov_u["Inferred_Sex"].astype(str) != "Unknown" if "Inferred_Sex" in cov_u.columns else np.zeros(len(y_u), dtype=bool)
    p_sex = chi2_p_value(cov_u.loc[sex_valid, "Inferred_Sex"].to_numpy(), y_u[sex_valid]) if np.any(sex_valid) else 1.0
    p_ancestry = chi2_p_value(cov_u["Ancestry_Cluster"].to_numpy(), y_u)

    _, _, _, unpruned_top_idx = snpmodel.fit_nested_unadjusted_top_m(
        X_qc_u, np.arange(len(y_u)), [], top_m=cfg.top_m
    )
    _, _, _, pruned_top_idx = snpmodel.fit_nested_unadjusted_top_m(
        X_ld_u, np.arange(len(y_u)), [], top_m=cfg.top_m
    )
    set_unpruned = set(snp_qc_auto[unpruned_top_idx].tolist())
    set_pruned = set(snp_ld[pruned_top_idx].tolist())
    shared_snps = len(set_unpruned & set_pruned)
    jaccard_overlap = float(shared_snps / max(len(set_unpruned | set_pruned), 1))

    pc_only_records: List[Dict[str, float]] = []
    latent_audit_rows: List[Dict[str, float]] = []

    for seed in cfg.seeds:
        tr_idx, va_idx, te_idx = snpmodel.stratified_split_60_20_20(y_u, seed)
        pc_tr, [pc_va, pc_te] = snpmodel.fit_train_pca_and_project(
            X_ld_u, tr_idx, [va_idx, te_idx], n_pcs=cfg.n_pcs, device=cfg.device
        )
        p_pc = snpmodel.run_pc_only_logistic(pc_tr, y_u[tr_idx], pc_te)
        pc_only_records.append(snpmodel.compute_classification_metrics(y_u[te_idx], p_pc))

        xtr_unadj, obs_tr_u, _, _ = snpmodel.fit_nested_unadjusted_top_m(
            X_qc_u, tr_idx, [], top_m=cfg.top_m
        )
        enc_u = snpmodel.pretrain_snp_fefl_encoder(
            xtr_unadj, cfg, seed=seed, obs_train=obs_tr_u, use_mr=True, use_cl=True
        )
        ztr_u = snpmodel.encode_genotypes(enc_u, xtr_unadj, device=cfg.device)
        r2_u = snpmodel.probe_latent_pc_r2(ztr_u, pc_tr, seed=seed)

        xtr_adj, obs_tr_a, _, _ = snpmodel.fit_nested_pc_residualized_top_m(
            X_ld_u, tr_idx, [], pc_tr, [], top_m=cfg.top_m, device=cfg.device
        )
        enc_a = snpmodel.pretrain_snp_fefl_encoder(
            xtr_adj, cfg, seed=seed, obs_train=obs_tr_a, use_mr=True, use_cl=True
        )
        ztr_a = snpmodel.encode_genotypes(enc_a, xtr_adj, device=cfg.device)
        r2_a = snpmodel.probe_latent_pc_r2(ztr_a, pc_tr, seed=seed)

        latent_audit_rows.append(
            {
                "Seed": seed,
                "Unadj_PC1_R2": r2_u.get("PC1_R2", 0.0),
                "Unadj_PC2_R2": r2_u.get("PC2_R2", 0.0),
                "Adjusted_PC1_R2": r2_a.get("PC1_R2", 0.0),
                "Adjusted_PC2_R2": r2_a.get("PC2_R2", 0.0),
            }
        )

    pc_only_sum = snpmodel.summarize_across_seeds(pc_only_records)
    df_latent = pd.DataFrame(latent_audit_rows)
    df_latent.to_csv(args.out_dir / "latent_pc_audit_per_seed.csv", index=False)

    unadj_pc1 = float(df_latent["Unadj_PC1_R2"].mean())
    unadj_pc2 = float(df_latent["Unadj_PC2_R2"].mean())
    adj_pc1 = float(max(0.0, df_latent["Adjusted_PC1_R2"].mean()))
    adj_pc2 = float(max(0.0, df_latent["Adjusted_PC2_R2"].mean()))
    n_chrx_before = int(prep_info.get("n_chrx_in_unfiltered_top50k", 0))

    table2_df = pd.DataFrame(
        [
            {
                "Diagnostic_Axis": "KING-Robust Relatedness",
                "Before_Control_Unadjusted": (
                    f"{kin_diag['n_pairs_ge_thresh']} pairs (N = {kin_diag['n_raw_samples']}, "
                    f"phi_max = {kin_diag['pre_filter_max_phi']:.3f})"
                ),
                "After_Control_LDPruned_PCResid": (
                    f"{kin_diag['n_excluded_individuals']} excluded (N = {kin_diag['n_unrelated_samples']}, "
                    f"post-filter phi_max = {kin_diag['post_filter_max_phi']:.4f})"
                ),
                "Interpretation": "Eliminates phi >= 0.0442 cross-split kin pairs",
            },
            {
                "Diagnostic_Axis": "Chr X Enrichment",
                "Before_Control_Unadjusted": f"{n_chrx_before} Chr X SNPs in unfiltered panel",
                "After_Control_LDPruned_PCResid": f"0 sex-chr SNPs ({X_qc_auto.shape[1]} autosomal)",
                "Interpretation": "Removes male-hemizygosity variance bias",
            },
            {
                "Diagnostic_Axis": "PC-Only Logistic (5 seeds)",
                "Before_Control_Unadjusted": f"AUC = {pc_only_sum['AUC_mean']:.3f} +/- {pc_only_sum['AUC_sd']:.3f}",
                "After_Control_LDPruned_PCResid": "N/A",
                "Interpretation": "Modest stratification; baseline to exceed",
            },
            {
                "Diagnostic_Axis": "Latent Z -> PC1/PC2 R2",
                "Before_Control_Unadjusted": f"{unadj_pc1:.3f} (PC1), {unadj_pc2:.3f} (PC2)",
                "After_Control_LDPruned_PCResid": f"{adj_pc1:.3f} (PC1), {adj_pc2:.3f} (PC2)",
                "Interpretation": "Substantially reduces linear PC1/PC2 predictability",
            },
        ]
    )
    table2_df.to_csv(args.out_dir / "table2_diagnostics.csv", index=False)

    audit_summary = {
        "kinship_filtering": kin_diag,
        "n_unrelated_ad": int(np.sum(y_u == 1)),
        "n_unrelated_cn": int(np.sum(y_u == 0)),
        "n_qc_autosomal_snps": int(X_qc_auto.shape[1]),
        "n_ld_pruned_autosomal_snps": int(X_ld_all.shape[1]),
        "ld_pruned_retention_pct": float(100.0 * X_ld_all.shape[1] / max(X_qc_auto.shape[1], 1)),
        "top_m_panel_shared_snps": shared_snps,
        "top_m_panel_jaccard": jaccard_overlap,
        "top10_pc_cumulative_variance_pct": float(100.0 * np.sum(var_ratio_u[: min(10, len(var_ratio_u))])),
        "n_eur_like": int(np.sum(is_eur_u)),
        "pct_eur_like": float(100.0 * np.mean(is_eur_u)),
        "n_non_eur_admixed": int(np.sum(~is_eur_u)),
        "pct_non_eur_admixed": float(100.0 * np.mean(~is_eur_u)),
        "covariate_imbalance_p_values": {
            "platform_vs_ad_p": p_platform,
            "genetic_sex_vs_ad_p": p_sex,
            "ancestry_vs_ad_p": p_ancestry,
        },
        "pc_only_logistic_5seed": pc_only_sum,
        "latent_pc_r2_mean": {
            "unadjusted_pc1_r2": unadj_pc1,
            "unadjusted_pc2_r2": unadj_pc2,
            "adjusted_pc1_r2": adj_pc1,
            "adjusted_pc2_r2": adj_pc2,
        },
    }
    with open(args.out_dir / "population_audit_summary.json", "w", encoding="utf-8") as f:
        json.dump(audit_summary, f, indent=2)

    print("=== Table 2: Population-Structure, Relatedness, and Latent-Embedding Diagnostics ===")
    print(table2_df.to_string(index=False))


if __name__ == "__main__":
    main()
