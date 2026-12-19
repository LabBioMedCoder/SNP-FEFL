import argparse
from pathlib import Path
import sys
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import config
import snpmodel


def evaluate_protocol_split(
    protocol_name: str,
    X_qc_u: np.ndarray,
    X_ld_u: np.ndarray,
    chr_qc: np.ndarray,
    pos_qc: np.ndarray,
    y_u: np.ndarray,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    te_idx: np.ndarray,
    cfg: snpmodel.SNPFEFLConfig,
    seed: int,
) -> List[Dict[str, object]]:
    y_tr, y_va, y_te = y_u[tr_idx], y_u[va_idx], y_u[te_idx]
    pc_tr, [pc_va, pc_te] = snpmodel.fit_train_pca_and_project(
        X_ld_u, tr_idx, [va_idx, te_idx], n_pcs=cfg.n_pcs, device=cfg.device
    )

    pte_prs, _, _ = snpmodel.run_ld_aware_ct_prs(
        X_qc_u,
        chr_qc,
        pos_qc,
        tr_idx,
        va_idx,
        te_idx,
        y_u,
        pc_tr,
        pc_va,
        pc_te,
        window_kb=cfg.ld_window_kb,
        r2_thresh=cfg.ld_r2_thresh,
        device=cfg.device,
    )
    m_prs = snpmodel.compute_classification_metrics(y_te, pte_prs)

    xtr_adj, obs_tr_adj, [xva_adj, xte_adj], _ = snpmodel.fit_nested_pc_residualized_top_m(
        X_ld_u, tr_idx, [va_idx, te_idx], pc_tr, [pc_va, pc_te], top_m=cfg.top_m, device=cfg.device
    )
    pte_en, _, _ = snpmodel.run_elasticnet_baseline(xtr_adj, y_tr, xva_adj, y_va, xte_adj, seed=seed)
    m_en = snpmodel.compute_classification_metrics(y_te, pte_en)

    enc = snpmodel.pretrain_snp_fefl_encoder(
        xtr_adj, cfg, seed=seed, obs_train=obs_tr_adj, use_mr=True, use_cl=True
    )
    zte = snpmodel.encode_genotypes(enc, xte_adj, device=cfg.device)
    min_class_te = int(np.min(np.bincount(y_te)))
    k_eff = min(cfg.k_shot, max(1, min_class_te - 1))
    ep_te = snpmodel.generate_deterministic_episodes(
        y_te, k_shot=k_eff, q_query=cfg.q_query, n_episodes=cfg.n_episodes, seed=seed
    )
    m_fefl = snpmodel.evaluate_episodic_prototypical(
        zte, y_te, ep_te, use_mixup=True, n_mix=cfg.n_mix, mixup_alpha=cfg.mixup_alpha, seed=seed
    )

    rows: List[Dict[str, object]] = []
    for method_name, m_dict in [
        ("C+T PRS + PCs", m_prs),
        ("ElasticNet (LD+PC)", m_en),
        ("SNP-FEFL (LD+PC)", m_fefl),
    ]:
        rows.append(
            {
                "Evaluation_Protocol": protocol_name,
                "Test_N": int(len(te_idx)),
                "Method": method_name,
                "Seed": seed,
                **m_dict,
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ancestry-stratified and cross-phase held-out generalization (Table 6)."
    )
    parser.add_argument("--prepared-dir", type=Path, default=config.PREPARED_DIR)
    parser.add_argument("--audit-dir", type=Path, default=config.AUDIT_DIR)
    parser.add_argument("--out-dir", type=Path, default=config.TRANSFER_DIR)
    parser.add_argument("--demo", action="store_true")
    args = parser.parse_args()

    config.ensure_dirs(args.out_dir)

    if args.demo:
        X_raw, y_raw, _, chrs, pos_bp, cov_df = snpmodel.generate_synthetic_cohort()
        cfg = snpmodel.build_demo_config()
        qc_m = snpmodel.filter_autosomal_qc_variants(X_raw, chrs, cfg.call_rate_min, cfg.maf_min, cfg.var_min)
        X_qc_auto = X_raw[:, qc_m]
        chr_qc = chrs[qc_m]
        pos_qc = pos_bp[qc_m]
        ld_mask = snpmodel.ld_prune_autosomal_sliding_window(X_qc_auto, chr_qc, pos_qc, cfg.ld_window_kb, cfg.ld_r2_thresh)
        X_ld_all = X_qc_auto[:, ld_mask]
        unrel_mask, _, _ = snpmodel.filter_unrelated_king(X_ld_all, cfg.king_kinship_thresh)
    else:
        X_qc_auto, y_raw, _, chr_qc, pos_qc, cov_df, _ = snpmodel.load_cohort_dataset(prepared_dir=args.prepared_dir)
        cfg = snpmodel.SNPFEFLConfig()
        ld_path = args.audit_dir / "ld_pruned_mask.npy"
        unrel_path = args.audit_dir / "unrelated_mask.npy"
        ld_mask = (
            np.load(ld_path)
            if ld_path.exists()
            else snpmodel.ld_prune_autosomal_sliding_window(X_qc_auto, chr_qc, pos_qc, cfg.ld_window_kb, cfg.ld_r2_thresh)
        )
        X_ld_all = np.asarray(X_qc_auto[:, ld_mask])
        unrel_mask = (
            np.load(unrel_path)
            if unrel_path.exists()
            else snpmodel.filter_unrelated_king(X_ld_all, cfg.king_kinship_thresh)[0]
        )

    X_qc_u = np.asarray(X_qc_auto[unrel_mask])
    X_ld_u = np.asarray(X_ld_all[unrel_mask])
    y_u = np.asarray(y_raw, dtype=np.int64)[unrel_mask]
    cov_u = cov_df.iloc[np.where(unrel_mask)[0]].copy().reset_index(drop=True)

    eur_cache = args.audit_dir / "is_eur_unrelated.npy"
    if not args.demo and eur_cache.exists() and len(np.load(eur_cache)) == len(y_u):
        is_eur_u = np.load(eur_cache).astype(bool)
    else:
        _, _, is_eur_u, _ = snpmodel.compute_genomewide_pca_and_ancestry(
            X_ld_u, n_components=min(20, len(y_u) - 1, X_ld_u.shape[1]), mad_thresh=cfg.ancestry_mad_thresh, seed=42
        )

    plat_str = cov_u["Platform"].astype(str).str.upper() if "Platform" in cov_u.columns else pd.Series(["UNKNOWN"] * len(y_u))
    phase_str = cov_u["Phase"].astype(str).str.upper().str.replace("-", "", regex=False) if "Phase" in cov_u.columns else pd.Series(["UNKNOWN"] * len(y_u))
    is_adni1 = (plat_str.str.contains("610") | (phase_str == "ADNI1")).to_numpy()
    is_adnigo2 = (plat_str.str.contains("OMNI") | phase_str.isin(["ADNIGO", "ADNI2"])).to_numpy()
    if not np.any(is_adni1) or not np.any(is_adnigo2):
        half = len(y_u) // 2
        is_adni1 = np.arange(len(y_u)) < half
        is_adnigo2 = ~is_adni1

    eur_idx = np.where(is_eur_u)[0]
    noneur_idx = np.where(~is_eur_u)[0]
    adni1_idx = np.where(is_adni1)[0]
    adnigo2_idx = np.where(is_adnigo2)[0]

    all_rows: List[Dict[str, object]] = []
    for seed in cfg.seeds:
        if len(eur_idx) >= 20 and np.min(np.bincount(y_u[eur_idx])) >= 6:
            tr_l, va_l, te_l = snpmodel.stratified_split_60_20_20(y_u[eur_idx], seed)
            all_rows.extend(
                evaluate_protocol_split(
                    "Within EUR-like",
                    X_qc_u,
                    X_ld_u,
                    chr_qc,
                    pos_qc,
                    y_u,
                    eur_idx[tr_l],
                    eur_idx[va_l],
                    eur_idx[te_l],
                    cfg,
                    seed,
                )
            )

        if len(noneur_idx) >= 15 and np.min(np.bincount(y_u[noneur_idx])) >= 3:
            tr_n, va_n, te_n = snpmodel.stratified_split_60_20_20(y_u[noneur_idx], seed)
            all_rows.extend(
                evaluate_protocol_split(
                    "Within Non-EUR / Admixed",
                    X_qc_u,
                    X_ld_u,
                    chr_qc,
                    pos_qc,
                    y_u,
                    noneur_idx[tr_n],
                    noneur_idx[va_n],
                    noneur_idx[te_n],
                    cfg,
                    seed,
                )
            )

        if len(eur_idx) >= 20 and len(noneur_idx) >= 6 and np.min(np.bincount(y_u[noneur_idx])) >= 2:
            tr_src, va_src = train_test_split(eur_idx, test_size=0.20, random_state=seed, stratify=y_u[eur_idx])
            all_rows.extend(
                evaluate_protocol_split(
                    "Cross-Ancestry (EUR -> Non-EUR)",
                    X_qc_u,
                    X_ld_u,
                    chr_qc,
                    pos_qc,
                    y_u,
                    tr_src,
                    va_src,
                    noneur_idx,
                    cfg,
                    seed,
                )
            )

        if len(adni1_idx) >= 20 and len(adnigo2_idx) >= 10:
            tr_p1, va_p1 = train_test_split(adni1_idx, test_size=0.20, random_state=seed, stratify=y_u[adni1_idx])
            all_rows.extend(
                evaluate_protocol_split(
                    "Cross-Phase (ADNI-1 -> ADNI-GO/2)",
                    X_qc_u,
                    X_ld_u,
                    chr_qc,
                    pos_qc,
                    y_u,
                    tr_p1,
                    va_p1,
                    adnigo2_idx,
                    cfg,
                    seed,
                )
            )

            tr_p2, va_p2 = train_test_split(adnigo2_idx, test_size=0.20, random_state=seed, stratify=y_u[adnigo2_idx])
            all_rows.extend(
                evaluate_protocol_split(
                    "Cross-Phase (ADNI-GO/2 -> ADNI-1)",
                    X_qc_u,
                    X_ld_u,
                    chr_qc,
                    pos_qc,
                    y_u,
                    tr_p2,
                    va_p2,
                    adni1_idx,
                    cfg,
                    seed,
                )
            )

    df_seeds = pd.DataFrame(all_rows)
    df_seeds.to_csv(args.out_dir / "table6_ancestry_cross_phase_per_seed.csv", index=False)

    summary_rows = []
    for (prot, meth), grp in df_seeds.groupby(["Evaluation_Protocol", "Method"], sort=False):
        summary_rows.append(
            {
                "Evaluation_Protocol": prot,
                "Test_N": int(grp["Test_N"].iloc[0]),
                "Method": meth,
                **snpmodel.summarize_across_seeds(grp.to_dict("records")),
            }
        )
    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv(args.out_dir / "table6_ancestry_cross_phase_summary.csv", index=False)

    print("=== Table 6: Ancestry-Stratified and Cross-Phase Held-Out Generalization ===")
    print(df_summary.to_string(index=False))


if __name__ == "__main__":
    main()
