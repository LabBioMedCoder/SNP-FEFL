import json
import os
import numpy as np
import pandas as pd
from scipy import stats

from pathlib import Path
import sys
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
import config
PREPARED_DIR = str(config.PREPARED_DIR)
SAMPLE_DIR = str(config.SAMPLE_DIR)
DXSUM_PATH = str(config.DXSUM_PATH)
LABELS_PATH = str(config.LABELS_PATH)
OUT_DIR = str(config.DIAG_DIR)
os.makedirs(OUT_DIR, exist_ok=True)


def main():
    meta = json.load(open(os.path.join(PREPARED_DIR, "meta.json"), "r", encoding="utf-8"))
    N = int(meta["n_samples"])
    K = int(meta["n_snps_selected"])

    sample_ids = np.load(os.path.join(PREPARED_DIR, "sample_ids.npy"), allow_pickle=True).astype(str)
    y = np.load(os.path.join(PREPARED_DIR, "y.npy")).astype(int)
    ref_snp_ids = np.load(os.path.join(PREPARED_DIR, "ref_snp_ids.npy"), allow_pickle=True).astype(str)
    selected_idx = np.load(os.path.join(PREPARED_DIR, "selected_idx.npy")).astype(np.int64)
    selected_snp_ids = np.load(os.path.join(PREPARED_DIR, "selected_snp_ids.npy"), allow_pickle=True).astype(str)
    qc_cr = np.load(os.path.join(PREPARED_DIR, "qc_call_rate.npy"))
    qc_maf = np.load(os.path.join(PREPARED_DIR, "qc_maf.npy"))
    qc_var = np.load(os.path.join(PREPARED_DIR, "qc_var.npy"))

    X = np.memmap(os.path.join(PREPARED_DIR, "X_int8.dat"), dtype=np.int8, mode="r", shape=(N, K))


    ref_csv = os.path.join(SAMPLE_DIR, f"{sample_ids[0]}.csv")
    ref_df = pd.read_csv(ref_csv, usecols=["SNP", "Chr", "Position"], low_memory=False)
    ref_df["SNP"] = ref_df["SNP"].astype(str)
    ref_df = ref_df.drop_duplicates(subset=["SNP"], keep="first")
    chr_num = pd.to_numeric(ref_df["Chr"], errors="coerce")
    ref_df["_chr_num"] = chr_num.fillna(99).astype(int)
    ref_df["_pos"] = pd.to_numeric(ref_df["Position"], errors="coerce").fillna(-1).astype(int)
    ref_df = ref_df.sort_values(by=["_chr_num", "_pos", "SNP"]).reset_index(drop=True)
    assert np.array_equal(ref_df["SNP"].to_numpy(), ref_snp_ids), "Ref SNP ordering mismatch!"

    ref_df["call_rate"] = qc_cr
    ref_df["maf"] = qc_maf
    ref_df["var"] = qc_var
    ref_df["pass_cr"] = qc_cr >= 0.95
    ref_df["pass_maf"] = (qc_cr >= 0.95) & (qc_maf >= 0.01)
    ref_df["pass_qc"] = (qc_cr >= 0.95) & (qc_maf >= 0.01) & (qc_var >= 1e-6)
    ref_df["is_autosome"] = ref_df["_chr_num"].between(1, 22)
    ref_df["in_top50k"] = False
    ref_df.loc[selected_idx, "in_top50k"] = True

    sel_df = ref_df.iloc[selected_idx].copy().reset_index(drop=True)
    sel_df.to_csv(os.path.join(OUT_DIR, "top50k_snp_metadata.csv"), index=False)


    dx = pd.read_csv(DXSUM_PATH, low_memory=False)
    dx_sorted = dx.sort_values(["PTID", "EXAMDATE"])
    dx_first = dx_sorted.drop_duplicates("PTID", keep="first")[["PTID", "PHASE", "DIAGNOSIS", "VISCODE2", "EXAMDATE"]]
    dx_last = dx_sorted.drop_duplicates("PTID", keep="last")[["PTID", "PHASE", "DIAGNOSIS", "VISCODE2", "EXAMDATE"]].rename(
        columns={"PHASE": "LAST_PHASE", "DIAGNOSIS": "LAST_DX", "VISCODE2": "LAST_VIS", "EXAMDATE": "LAST_DATE"}
    )

    csv_sizes = np.array([os.path.getsize(os.path.join(SAMPLE_DIR, f"{sid}.csv")) for sid in sample_ids]) / 1e6
    miss_50k = (X < 0).mean(axis=1)
    frac_0 = (X == 0).mean(axis=1)
    frac_1 = (X == 1).mean(axis=1)
    frac_2 = (X == 2).mean(axis=1)

    cohort = pd.DataFrame({
        "PTID": sample_ids,
        "Label": y,
        "csv_MB": csv_sizes,
        "miss_50k": miss_50k,
        "frac_hom0": frac_0,
        "frac_het1": frac_1,
        "frac_hom2": frac_2,
    }).merge(dx_first, on="PTID", how="left").merge(dx_last, on="PTID", how="left")


    cohort["Platform"] = np.where(cohort["csv_MB"] < 16.0, "Illumina_Human610_Quad (ADNI-1)", "Illumina_HumanOmniExpress (ADNI-GO/2)")
    cohort.to_csv(os.path.join(OUT_DIR, "cohort_provenance_1154.csv"), index=False)


    is_omni = (cohort["Platform"].str.contains("OmniExpress")).to_numpy()
    ct_plat_label = pd.crosstab(cohort["Platform"], cohort["Label"])
    chi2_pl, p_pl, _, _ = stats.chi2_contingency(ct_plat_label)


    X_f = X.astype(np.float32)
    X_f[X_f < 0] = np.nan
    mean_610 = np.nanmean(X_f[~is_omni], axis=0)
    mean_omni = np.nanmean(X_f[is_omni], axis=0)
    diff_plat = np.abs(mean_610 - mean_omni)

    sum_plat = mean_610 + mean_omni
    likely_flip = (diff_plat > 0.5) & (np.abs(sum_plat - 2.0) < 0.25)


    het_610 = np.nanmean((X_f[~is_omni] == 1), axis=0)
    het_omni = np.nanmean((X_f[is_omni] == 1), axis=0)

    sel_df["mean_610"] = mean_610
    sel_df["mean_omni"] = mean_omni
    sel_df["abs_diff_plat"] = diff_plat
    sel_df["likely_allele_flip"] = likely_flip
    sel_df["het_610"] = het_610
    sel_df["het_omni"] = het_omni
    sel_df.to_csv(os.path.join(OUT_DIR, "top50k_platform_shift_audit.csv"), index=False)


    summary = {
        "n_samples": N,
        "n_ad": int((y == 1).sum()),
        "n_cn": int((y == 0).sum()),
        "qc_funnel": {
            "ref_snps_total": int(len(ref_df)),
            "pass_call_rate_095": int(ref_df["pass_cr"].sum()),
            "pass_cr_and_maf_001": int(ref_df["pass_maf"].sum()),
            "pass_all_qc": int(ref_df["pass_qc"].sum()),
            "pass_all_qc_autosomal": int((ref_df["pass_qc"] & ref_df["is_autosome"]).sum()),
            "top50k_selected": int(K),
            "top50k_autosomal": int(sel_df["is_autosome"].sum()),
            "top50k_non_autosomal": int((~sel_df["is_autosome"]).sum()),
            "top50k_chr_counts": sel_df["Chr"].astype(str).value_counts().to_dict(),
        },
        "platform_x_label": {
            "Human610_Quad_total": int((~is_omni).sum()),
            "Human610_Quad_AD": int(y[~is_omni].sum()),
            "Human610_Quad_CN": int((y[~is_omni] == 0).sum()),
            "Human610_Quad_AD_rate": float(y[~is_omni].mean()),
            "HumanOmniExpress_total": int(is_omni.sum()),
            "HumanOmniExpress_AD": int(y[is_omni].sum()),
            "HumanOmniExpress_CN": int((y[is_omni] == 0).sum()),
            "HumanOmniExpress_AD_rate": float(y[is_omni].mean()),
            "chi2_platform_vs_label": float(chi2_pl),
            "p_platform_vs_label": float(p_pl),
        },
        "phase_x_label": pd.crosstab(cohort["PHASE"], cohort["Label"]).to_dict(),
        "top50k_platform_shift": {
            "n_snps_abs_diff_gt_0.1": int((diff_plat > 0.1).sum()),
            "n_snps_abs_diff_gt_0.3": int((diff_plat > 0.3).sum()),
            "n_snps_abs_diff_gt_0.5": int((diff_plat > 0.5).sum()),
            "n_snps_abs_diff_gt_1.0": int((diff_plat > 1.0).sum()),
            "n_snps_likely_allele_flip": int(likely_flip.sum()),
            "median_abs_diff_plat": float(np.nanmedian(diff_plat)),
            "mean_abs_diff_plat": float(np.nanmean(diff_plat)),
            "mean_frac_hom0_610": float(cohort.loc[~is_omni, "frac_hom0"].mean()),
            "mean_frac_het1_610": float(cohort.loc[~is_omni, "frac_het1"].mean()),
            "mean_frac_hom2_610": float(cohort.loc[~is_omni, "frac_hom2"].mean()),
            "mean_frac_hom0_omni": float(cohort.loc[is_omni, "frac_hom0"].mean()),
            "mean_frac_het1_omni": float(cohort.loc[is_omni, "frac_het1"].mean()),
            "mean_frac_hom2_omni": float(cohort.loc[is_omni, "frac_hom2"].mean()),
        },
    }

    with open(os.path.join(OUT_DIR, "cohort_provenance_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
