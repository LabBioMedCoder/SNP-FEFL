from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import config
import snpmodel
from preprocessing.plink_qc_merge import load_or_derive_labels


def infer_sample_id_from_path(path: str) -> str:
    base = os.path.basename(path)
    if base.lower().endswith(".csv"):
        base = base[:-4]
    return base


def list_sample_files(sample_dir: str, pattern: str = "*.csv") -> Dict[str, str]:
    paths = sorted(glob.glob(os.path.join(sample_dir, pattern)))
    out: Dict[str, str] = {}
    for p in paths:
        if os.path.basename(p).lower() == "x.csv":
            continue
        sid = infer_sample_id_from_path(p)
        out[sid] = p
    return out


def read_sample_table(path: str, usecols: Optional[List[str]] = None) -> pd.DataFrame:
    if usecols is None:
        usecols = ["SNP", "Chr", "Position", "Genotype"]
    df = pd.read_csv(path, usecols=usecols, low_memory=False)
    if "SNP" not in df.columns or "Genotype" not in df.columns:
        raise ValueError(f"{path} must contain SNP and Genotype columns.")
    df["SNP"] = df["SNP"].astype(str)
    return df


def build_reference_snp_order(ref_csv: str, sort_by_pos: bool = True) -> pd.DataFrame:
    df = read_sample_table(ref_csv, usecols=["SNP", "Chr", "Position", "Genotype"])
    df = df.drop_duplicates(subset=["SNP"], keep="first").copy()
    chr_int = snpmodel.parse_autosome_numbers(df["Chr"].to_numpy())
    df["Chr_Int"] = chr_int
    df["Position_Int"] = pd.to_numeric(df["Position"], errors="coerce").fillna(-1).astype(np.int64)
    if sort_by_pos:
        df["_sort_chr"] = np.where(chr_int > 0, chr_int, 99)
        df = df.sort_values(by=["_sort_chr", "Position_Int", "SNP"], kind="mergesort").reset_index(drop=True)
        df = df.drop(columns=["_sort_chr"])
    return df[["SNP", "Chr", "Chr_Int", "Position_Int"]]


def load_genotype_vector_aligned(
    sample_csv: str,
    ref_snp_ids: np.ndarray,
    fast_check_n: int = 2048,
) -> Tuple[np.ndarray, int]:
    df = read_sample_table(sample_csv, usecols=["SNP", "Genotype"])
    snp = df["SNP"].to_numpy()
    geno = pd.to_numeric(df["Genotype"], errors="coerce").to_numpy(dtype=np.float32)
    raw_marker_count = int(len(snp))

    if len(snp) == len(ref_snp_ids) and np.array_equal(snp[:fast_check_n], ref_snp_ids[:fast_check_n]):
        return geno, raw_marker_count

    ref_index = pd.Series(np.arange(len(ref_snp_ids), dtype=np.int64), index=ref_snp_ids)
    pos = ref_index.reindex(snp).to_numpy()
    out = np.full((len(ref_snp_ids),), np.nan, dtype=np.float32)
    valid = ~pd.isna(pos)
    posv = pos[valid].astype(np.int64)
    out[posv] = geno[valid]
    return out, raw_marker_count


def stream_cohort_qc_and_sex(
    sample_paths: List[str],
    ref_df: pd.DataFrame,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ref_snp_ids = ref_df["SNP"].to_numpy()
    chr_str = ref_df["Chr"].astype(str).str.strip().str.upper().str.replace("^CHR", "", regex=True).to_numpy()
    is_chrx = (chr_str == "X") | (chr_str == "23")

    m_snps = len(ref_snp_ids)
    n_samples = len(sample_paths)
    sum_g = np.zeros(m_snps, dtype=np.float64)
    sum_g2 = np.zeros(m_snps, dtype=np.float64)
    cnt = np.zeros(m_snps, dtype=np.int64)
    chrx_het_rates = np.full(n_samples, np.nan, dtype=np.float32)
    marker_counts = np.zeros(n_samples, dtype=np.int64)

    for i, p in enumerate(sample_paths):
        geno, raw_cnt = load_genotype_vector_aligned(p, ref_snp_ids)
        marker_counts[i] = raw_cnt
        valid = (~np.isnan(geno)) & (geno >= 0.0)
        g = geno[valid].astype(np.float64)
        sum_g[valid] += g
        sum_g2[valid] += g * g
        cnt[valid] += 1

        if np.any(is_chrx):
            gx = geno[is_chrx]
            vx = (~np.isnan(gx)) & (gx >= 0.0)
            if np.any(vx):
                chrx_het_rates[i] = float(np.sum((np.rint(gx[vx]) == 1)) / np.sum(vx))

    call_rate = (cnt / max(n_samples, 1)).astype(np.float32)
    mean_g = np.divide(sum_g, cnt, out=np.zeros_like(sum_g), where=cnt > 0)
    ex2 = np.divide(sum_g2, cnt, out=np.zeros_like(sum_g2), where=cnt > 0)
    var_g = np.maximum(ex2 - mean_g * mean_g, 0.0).astype(np.float32)
    af = np.clip(mean_g / 2.0, 0.0, 1.0)
    maf = np.minimum(af, 1.0 - af).astype(np.float32)
    return call_rate, maf, var_g, chrx_het_rates, marker_counts


def cmd_prepare(args: argparse.Namespace) -> None:
    sample_id_to_path = list_sample_files(str(args.sample_dir), pattern=args.pattern)
    if not sample_id_to_path:
        raise FileNotFoundError(f"No per-sample CSV files found in {args.sample_dir}")

    labels_df = load_or_derive_labels(args.labels, args.clinical_csv)
    matched = labels_df[labels_df["SampleID"].isin(sample_id_to_path)].copy()
    matched = matched.sort_values("SampleID", kind="mergesort").reset_index(drop=True)
    if matched.empty:
        raise ValueError("No overlapping sample IDs between sample_dir CSVs and labels.")

    if args.max_samples is not None:
        matched = matched.iloc[: args.max_samples].reset_index(drop=True)

    sample_paths = [sample_id_to_path[sid] for sid in matched["SampleID"]]
    ref_csv = args.ref_csv if args.ref_csv is not None else sample_paths[0]
    ref_df = build_reference_snp_order(str(ref_csv), sort_by_pos=not args.no_sort)
    ref_snp_ids = ref_df["SNP"].to_numpy()

    call_rate, maf, var_g, chrx_het, raw_counts = stream_cohort_qc_and_sex(sample_paths, ref_df)

    pass_cr = call_rate >= args.call_rate_min
    pass_all_qc = pass_cr & (maf >= args.maf_min) & (var_g >= args.var_min)
    chr_int = ref_df["Chr_Int"].to_numpy()
    is_auto = (chr_int >= 1) & (chr_int <= 22)
    keep_auto = pass_all_qc & is_auto

    qc_idx_all = np.where(pass_all_qc)[0]
    top50k_unfiltered = qc_idx_all[np.argsort(-var_g[qc_idx_all])[: min(50000, len(qc_idx_all))]]
    chr_str_all = ref_df["Chr"].astype(str).str.strip().str.upper().str.replace("^CHR", "", regex=True).to_numpy()
    n_chrx_top50k = int(np.sum((chr_str_all[top50k_unfiltered] == "X") | (chr_str_all[top50k_unfiltered] == "23")))

    auto_indices = np.where(keep_auto)[0]
    if len(auto_indices) == 0:
        raise RuntimeError("No autosomal SNPs passed quality control thresholds.")

    out_dir = Path(args.out_dir)
    config.ensure_dirs(out_dir)
    n_samples = len(sample_paths)
    n_auto = len(auto_indices)
    y = matched["Label"].to_numpy(dtype=np.int64)

    x_path = out_dir / "X_qc_auto_int8.dat"
    X_mm = np.memmap(x_path, dtype=np.int8, mode="w+", shape=(n_samples, n_auto))
    for i, p in enumerate(sample_paths):
        geno_full, _ = load_genotype_vector_aligned(p, ref_snp_ids)
        sub = geno_full[auto_indices]
        X_mm[i, :] = np.where(np.isnan(sub) | (sub < 0.0), -1, np.rint(sub)).astype(np.int8)
    X_mm.flush()

    snp_meta = pd.DataFrame(
        {
            "SNP": ref_snp_ids[auto_indices],
            "Chr": chr_int[auto_indices],
            "Position": ref_df["Position_Int"].to_numpy()[auto_indices],
            "Call_Rate": call_rate[auto_indices],
            "MAF": maf[auto_indices],
            "Variance": var_g[auto_indices],
        }
    )
    snp_meta.to_csv(out_dir / "xxx.csv", index=False)
    np.save(out_dir / "y.npy", y)

    phases = matched["Phase"].fillna("Unknown").astype(str).to_numpy()
    platforms = matched["Platform"].fillna("Unknown").astype(str).to_numpy()
    ref_len = len(ref_snp_ids)
    resolved_platforms = []
    for ph, pl, mc in zip(phases, platforms, raw_counts):
        if pl != "Unknown":
            resolved_platforms.append(pl)
        elif ph.upper().replace("-", "") == "ADNI1":
            resolved_platforms.append("Human610_Quad")
        elif ph.upper().replace("-", "") in ("ADNIGO", "ADNI2"):
            resolved_platforms.append("HumanOmniExpress")
        else:
            resolved_platforms.append("Human610_Quad" if mc <= int(ref_len * 1.05) else "HumanOmniExpress")

    inferred_sex = np.where(np.isnan(chrx_het), "Unknown", np.where(chrx_het < 0.05, "Male", "Female"))
    cov_df = pd.DataFrame(
        {
            "Sample_Index": np.arange(n_samples, dtype=np.int64),
            "Label": y,
            "Phase": phases,
            "Platform": np.array(resolved_platforms, dtype=str),
            "ChrX_Het_Rate": chrx_het,
            "Inferred_Sex": inferred_sex,
        }
    )
    cov_df.to_csv(out_dir / "cohort.csv", index=False)

    meta = {
        "n_samples_assembled": int(n_samples),
        "n_ad_assembled": int(np.sum(y == 1)),
        "n_cn_assembled": int(np.sum(y == 0)),
        "n_snps_raw_ref": int(ref_len),
        "n_snps_pass_call_rate": int(np.sum(pass_cr)),
        "n_snps_pass_all_qc": int(np.sum(pass_all_qc)),
        "n_snps_qc_autosomal": int(n_auto),
        "n_chrx_in_unfiltered_top50k": n_chrx_top50k,
        "qc_filter": {
            "call_rate_min": float(args.call_rate_min),
            "maf_min": float(args.maf_min),
            "var_min": float(args.var_min),
            "autosomes_only": [1, 22],
        },
    }
    with open(out_dir / "prepared_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"Prepared {n_samples} samples x {n_auto} autosomal QC SNPs in {out_dir}")


def cmd_pretrain(args: argparse.Namespace) -> None:
    data_dir = Path(args.data_dir)
    X_qc, y_raw, snp_ids, chrs, pos_bp, _, _ = snpmodel.load_cohort_dataset(prepared_dir=data_dir)

    cfg = snpmodel.SNPFEFLConfig(
        top_m=args.top_m,
        n_pcs=args.n_pcs,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        mask_prob=args.mask_prob,
        lambda_con=args.lambda_contrast,
        tau=args.temperature,
        latent_dim=args.emb_dim,
        proj_dim=args.proj_dim,
        device=args.device,
    )

    ld_cache = data_dir / "ld_pruned_mask.npy"
    if ld_cache.exists():
        ld_mask = np.load(ld_cache)
    else:
        ld_mask = snpmodel.ld_prune_autosomal_sliding_window(
            X_qc, chrs, pos_bp, window_kb=cfg.ld_window_kb, r2_thresh=cfg.ld_r2_thresh
        )
        np.save(ld_cache, ld_mask)

    X_ld = np.asarray(X_qc[:, ld_mask])
    unrel_cache = data_dir / "unrelated_mask.npy"
    if unrel_cache.exists():
        unrel_mask = np.load(unrel_cache)
    else:
        unrel_mask, _, _ = snpmodel.filter_unrelated_king(X_ld, kinship_thresh=cfg.king_kinship_thresh)
        np.save(unrel_cache, unrel_mask)

    X_ld_u = X_ld[unrel_mask]
    y_u = y_raw[unrel_mask]
    snp_ld = snp_ids[ld_mask]

    tr_idx, va_idx, te_idx = snpmodel.stratified_split_60_20_20(y_u, args.seed)
    pc_tr, [pc_va, pc_te] = snpmodel.fit_train_pca_and_project(
        X_ld_u, tr_idx, [va_idx, te_idx], n_pcs=cfg.n_pcs, device=cfg.device
    )
    Xtr, obs_tr, [Xva, Xte], sel_idx = snpmodel.fit_nested_pc_residualized_top_m(
        X_ld_u, tr_idx, [va_idx, te_idx], pc_tr, [pc_va, pc_te], top_m=cfg.top_m, device=cfg.device
    )

    encoder = snpmodel.pretrain_snp_fefl_encoder(
        Xtr, cfg, seed=args.seed, obs_train=obs_tr, use_mr=True, use_cl=True
    )

    ckpt_path = Path(args.out_ckpt) if args.out_ckpt is not None else (data_dir / f"encoder_seed{args.seed}.pt")
    config.ensure_dirs(ckpt_path.parent)
    torch.save(
        {
            "encoder_state_dict": encoder.state_dict(),
            "in_dim": int(Xtr.shape[1]),
            "latent_dim": int(cfg.latent_dim),
            "encoder_hidden": cfg.encoder_hidden,
            "seed": int(args.seed),
            "selected_ld_indices": sel_idx,
            "selected_snp_ids": snp_ld[sel_idx],
            "tr_idx": tr_idx,
            "va_idx": va_idx,
            "te_idx": te_idx,
            "Xva_preprocessed": Xva,
            "Xte_preprocessed": Xte,
            "y_va": y_u[va_idx],
            "y_te": y_u[te_idx],
        },
        ckpt_path,
    )
    print(
        f"Saved frozen encoder checkpoint (60%/20%/20% split, n_train={len(tr_idx)}, "
        f"n_val={len(va_idx)}, n_test={len(te_idx)}) to {ckpt_path}"
    )


def cmd_fewshot_eval(args: argparse.Namespace) -> None:
    data_dir = Path(args.data_dir)
    ckpt_path = Path(args.ckpt) if args.ckpt is not None else (data_dir / f"encoder_seed{args.seed}.pt")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    encoder = snpmodel.MLPEncoder(
        in_dim=int(ckpt["in_dim"]),
        latent_dim=int(ckpt["latent_dim"]),
        hidden_dims=tuple(ckpt["encoder_hidden"]),
    ).to(args.device)
    encoder.load_state_dict(ckpt["encoder_state_dict"])
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad_(False)

    Xte = np.asarray(ckpt["Xte_preprocessed"], dtype=np.float32)
    yte = np.asarray(ckpt["y_te"], dtype=np.int64)
    Zte = snpmodel.encode_genotypes(encoder, Xte, device=args.device)

    episodes = snpmodel.generate_deterministic_episodes(
        yte,
        k_shot=args.k_shot,
        q_query=args.q_query,
        n_episodes=args.episodes,
        seed=args.seed,
    )
    metrics = snpmodel.evaluate_episodic_prototypical(
        Z_eval=Zte,
        y_eval=yte,
        episodes=episodes,
        use_mixup=bool(args.proto_mixup),
        n_mix=args.n_mix,
        mixup_alpha=args.mixup_alpha,
        permute_support_labels=args.permute_support_labels,
        seed=args.seed,
    )
    print(
        f"Held-out 20% test evaluation (seed={args.seed}, K={args.k_shot}, Q={args.q_query}, "
        f"episodes={args.episodes}, ProtoMix={bool(args.proto_mixup)}): "
        f"ACC={metrics['ACC']:.4f}, AUC={metrics['AUC']:.4f}, F1={metrics['F1']:.4f}"
    )


def cmd_attribute(args: argparse.Namespace) -> None:
    data_dir = Path(args.data_dir)
    X_qc, y_raw, snp_ids, chrs, pos_bp, _, _ = snpmodel.load_cohort_dataset(prepared_dir=data_dir)
    cfg = snpmodel.SNPFEFLConfig(
        top_m=args.top_m,
        epochs=args.epochs,
        stability_runs=args.runs,
        stability_top_n=args.top_n,
        stability_delta=args.delta,
        device=args.device,
    )

    ld_cache = data_dir / "ld_pruned_mask.npy"
    ld_mask = (
        np.load(ld_cache)
        if ld_cache.exists()
        else snpmodel.ld_prune_autosomal_sliding_window(X_qc, chrs, pos_bp, cfg.ld_window_kb, cfg.ld_r2_thresh)
    )
    X_ld = np.asarray(X_qc[:, ld_mask])
    unrel_cache = data_dir / "unrelated_mask.npy"
    unrel_mask = (
        np.load(unrel_cache)
        if unrel_cache.exists()
        else snpmodel.filter_unrelated_king(X_ld, cfg.king_kinship_thresh)[0]
    )

    df_stab = snpmodel.run_stability_selection(
        X_ld_pruned=X_ld[unrel_mask],
        y=y_raw[unrel_mask],
        snp_ids=snp_ids[ld_mask],
        cfg=cfg,
        chromosomes=chrs[ld_mask],
    )
    out_csv = Path(args.out_csv)
    config.ensure_dirs(out_csv.parent)
    df_stab.to_csv(out_csv, index=False)
    print(df_stab.head(15).to_string(index=False))


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Standalone SNP-FEFL CLI pipeline aligned with manuscript protocol.")
    sub = p.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("prepare")
    p1.add_argument("--sample_dir", type=Path, default=config.SAMPLE_DIR)
    p1.add_argument("--pattern", type=str, default="*.csv")
    p1.add_argument("--labels", type=Path, default=config.LABELS_PATH)
    p1.add_argument("--clinical_csv", type=Path, default=config.CLINICAL_PATH)
    p1.add_argument("--out_dir", type=Path, default=config.PREPARED_DIR)
    p1.add_argument("--ref_csv", type=Path, default=None)
    p1.add_argument("--no_sort", action="store_true")
    p1.add_argument("--call_rate_min", type=float, default=0.95)
    p1.add_argument("--maf_min", type=float, default=0.01)
    p1.add_argument("--var_min", type=float, default=1e-6)
    p1.add_argument("--max_samples", type=int, default=None)
    p1.set_defaults(func=cmd_prepare)

    p2 = sub.add_parser("pretrain")
    p2.add_argument("--data_dir", type=Path, default=config.PREPARED_DIR)
    p2.add_argument("--out_ckpt", type=Path, default=None)
    p2.add_argument("--top_m", type=int, default=50000)
    p2.add_argument("--n_pcs", type=int, default=10)
    p2.add_argument("--epochs", type=int, default=50)
    p2.add_argument("--batch_size", type=int, default=64)
    p2.add_argument("--lr", type=float, default=1e-3)
    p2.add_argument("--mask_prob", type=float, default=0.30)
    p2.add_argument("--lambda_contrast", type=float, default=0.10)
    p2.add_argument("--temperature", type=float, default=0.20)
    p2.add_argument("--emb_dim", type=int, default=256)
    p2.add_argument("--proj_dim", type=int, default=128)
    p2.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p2.add_argument("--seed", type=int, default=42)
    p2.set_defaults(func=cmd_pretrain)

    p3 = sub.add_parser("fewshot_eval")
    p3.add_argument("--data_dir", type=Path, default=config.PREPARED_DIR)
    p3.add_argument("--ckpt", type=Path, default=None)
    p3.add_argument("--episodes", type=int, default=200)
    p3.add_argument("--k_shot", type=int, default=5)
    p3.add_argument("--q_query", type=int, default=20)
    p3.add_argument("--proto_mixup", type=int, default=1)
    p3.add_argument("--n_mix", type=int, default=3)
    p3.add_argument("--mixup_alpha", type=float, default=0.40)
    p3.add_argument("--permute_support_labels", action="store_true")
    p3.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p3.add_argument("--seed", type=int, default=42)
    p3.set_defaults(func=cmd_fewshot_eval)

    p4 = sub.add_parser("attribute")
    p4.add_argument("--data_dir", type=Path, default=config.PREPARED_DIR)
    p4.add_argument("--out_csv", type=Path, default=config.ATTR_DIR / "ta.csv")
    p4.add_argument("--top_m", type=int, default=50000)
    p4.add_argument("--epochs", type=int, default=50)
    p4.add_argument("--runs", type=int, default=20)
    p4.add_argument("--top_n", type=int, default=100)
    p4.add_argument("--delta", type=float, default=0.60)
    p4.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p4.set_defaults(func=cmd_attribute)

    return p


def main() -> None:
    args = build_argparser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
