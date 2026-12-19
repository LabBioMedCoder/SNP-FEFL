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
        description="Multi-seed benchmark comparison (Table 3), ablations (Table 4), K-shot/Top-M sweeps & matched budget (Table 5)."
    )
    parser.add_argument("--prepared-dir", type=Path, default=config.PREPARED_DIR)
    parser.add_argument("--audit-dir", type=Path, default=config.AUDIT_DIR)
    parser.add_argument("--out-dir", type=Path, default=config.BENCH_DIR)
    parser.add_argument("--validate-hyperparams", action="store_true")
    parser.add_argument("--demo", action="store_true")
    args = parser.parse_args()

    config.ensure_dirs(args.out_dir)

    if args.demo:
        X_raw, y_raw, snp_ids, chrs, pos_bp, _ = snpmodel.generate_synthetic_cohort()
        cfg = snpmodel.build_demo_config()
        skip_qc = False
        ld_mask = None
        unrel_mask = None
    else:
        X_raw, y_raw, snp_ids, chrs, pos_bp, _, prep_info = snpmodel.load_cohort_dataset(
            prepared_dir=args.prepared_dir
        )
        cfg = snpmodel.SNPFEFLConfig()
        skip_qc = bool(prep_info.get("already_qc_autosomal", False))
        ld_path = args.audit_dir / "ld_pruned_mask.npy"
        unrel_path = args.audit_dir / "unrelated_mask.npy"
        ld_mask = np.load(ld_path) if ld_path.exists() else None
        unrel_mask = np.load(unrel_path) if unrel_path.exists() else None

    if args.validate_hyperparams:
        x_qc = (
            X_raw
            if skip_qc
            else X_raw[:, snpmodel.filter_autosomal_qc_variants(X_raw, chrs, cfg.call_rate_min, cfg.maf_min, cfg.var_min)]
        )
        chr_qc = chrs if skip_qc else chrs[snpmodel.filter_autosomal_qc_variants(X_raw, chrs, cfg.call_rate_min, cfg.maf_min, cfg.var_min)]
        pos_qc = pos_bp if skip_qc else pos_bp[snpmodel.filter_autosomal_qc_variants(X_raw, chrs, cfg.call_rate_min, cfg.maf_min, cfg.var_min)]
        ld_m = (
            ld_mask
            if (ld_mask is not None and len(ld_mask) == x_qc.shape[1])
            else snpmodel.ld_prune_autosomal_sliding_window(x_qc, chr_qc, pos_qc, cfg.ld_window_kb, cfg.ld_r2_thresh)
        )
        x_ld = np.asarray(x_qc[:, ld_m])
        unrel_m = (
            unrel_mask
            if (unrel_mask is not None and len(unrel_mask) == len(y_raw))
            else snpmodel.filter_unrelated_king(x_ld, cfg.king_kinship_thresh)[0]
        )
        best_m, best_k, df_val = snpmodel.select_m_and_k_on_validation(x_ld[unrel_m], y_raw[unrel_m], cfg)
        df_val.to_csv(args.out_dir / "validation_grid_m_and_k.csv", index=False)
        print(f"Validation-selected primary settings: Top_M={best_m}, K_shot={best_k}")

    results = snpmodel.run_full_manuscript_experiments(
        X_raw=X_raw,
        y_raw=y_raw,
        snp_ids=snp_ids,
        chromosomes=chrs,
        positions_bp=pos_bp,
        cfg=cfg,
        skip_qc=skip_qc,
        precomputed_ld_mask=ld_mask,
        precomputed_unrelated_mask=unrel_mask,
        run_attribution=False,
    )

    for name, df in results.items():
        df.to_csv(args.out_dir / f"{name}.csv", index=False)
        if name.endswith("_summary"):
            print(f"=== {name} ===")
            print(df.to_string(index=False))


if __name__ == "__main__":
    main()
