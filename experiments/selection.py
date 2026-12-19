import argparse
from pathlib import Path
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import config
import snpmodel


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Gradient x Input SNP attribution and B=20 multi-run stability selection (Table 7)."
    )
    parser.add_argument("--prepared-dir", type=Path, default=config.PREPARED_DIR)
    parser.add_argument("--audit-dir", type=Path, default=config.AUDIT_DIR)
    parser.add_argument("--out-dir", type=Path, default=config.ATTR_DIR)
    parser.add_argument("--demo", action="store_true")
    args = parser.parse_args()

    config.ensure_dirs(args.out_dir)

    if args.demo:
        X_raw, y_raw, snp_ids, chrs, pos_bp, _ = snpmodel.generate_synthetic_cohort()
        cfg = snpmodel.build_demo_config()
        qc_m = snpmodel.filter_autosomal_qc_variants(X_raw, chrs, cfg.call_rate_min, cfg.maf_min, cfg.var_min)
        X_qc_auto = X_raw[:, qc_m]
        snp_qc = snp_ids[qc_m]
        chr_qc = chrs[qc_m]
        pos_qc = pos_bp[qc_m]
        ld_mask = snpmodel.ld_prune_autosomal_sliding_window(X_qc_auto, chr_qc, pos_qc, cfg.ld_window_kb, cfg.ld_r2_thresh)
        X_ld_all = X_qc_auto[:, ld_mask]
        unrel_mask, _, _ = snpmodel.filter_unrelated_king(X_ld_all, cfg.king_kinship_thresh)
    else:
        X_qc_auto, y_raw, snp_qc, chr_qc, pos_qc, _, _ = snpmodel.load_cohort_dataset(prepared_dir=args.prepared_dir)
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

    X_ld_u = np.asarray(X_ld_all[unrel_mask])
    y_u = np.asarray(y_raw, dtype=np.int64)[unrel_mask]
    snp_ld = snp_qc[ld_mask]
    chr_ld = chr_qc[ld_mask]

    df_all = snpmodel.run_stability_selection(
        X_ld_pruned=X_ld_u,
        y=y_u,
        snp_ids=snp_ld,
        cfg=cfg,
        chromosomes=chr_ld,
    )
    df_all.to_csv(args.out_dir / "table7_stability_selection_all.csv", index=False)

    df_stable = df_all[df_all["Stable_Selected"]].copy().reset_index(drop=True)
    df_stable.to_csv(args.out_dir / "table7_stable_candidates.csv", index=False)

    df_top10 = df_all.head(10)[
        ["Rank", "SNP", "Chr", "Ij_x1e3_Mean", "Ij_x1e3_SD", "Stability", "Selection_Count"]
    ].copy()
    df_top10.to_csv(args.out_dir / "table7_top10_summary.csv", index=False)

    print("=== Table 7: Top-10 Stability-Selected Candidate SNPs ===")
    print(df_top10.to_string(index=False))


if __name__ == "__main__":
    main()
