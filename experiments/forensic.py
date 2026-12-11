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
DIAG_DIR = str(config.DIAG_DIR)
FEAT_DIR = str(config.FEAT_DIR)
OUT_DIR = str(config.AUDIT_DIR)
os.makedirs(OUT_DIR, exist_ok=True)


def compute_king_chunked(X_memmap, col_idx, chunk_size=25000):
    N = X_memmap.shape[0]
    n_het = np.zeros(N, dtype=np.float64)
    n_het_shared = np.zeros((N, N), dtype=np.float64)
    n_opp_hom = np.zeros((N, N), dtype=np.float64)

    for s in range(0, len(col_idx), chunk_size):
        sub_cols = col_idx[s:s + chunk_size]
        G = np.array(X_memmap[:, sub_cols])
        het = (G == 1).astype(np.float32)
        h0 = (G == 0).astype(np.float32)
        h2 = (G == 2).astype(np.float32)
        n_het += het.sum(axis=1)
        n_het_shared += het @ het.T
        n_opp_hom += h0 @ h2.T + h2 @ h0.T

    denom = np.maximum(n_het[:, None] + n_het[None, :], 1.0)
    kinship = (n_het_shared - 2.0 * n_opp_hom) / denom
    np.fill_diagonal(kinship, 0.5)
    return kinship


def main():
    cohort = pd.read_csv(os.path.join(DIAG_DIR, "cohort_with_pcs_ancestry_kinship.csv"))
    pcs_gw = np.load(os.path.join(FEAT_DIR, "pcs_genomewide_ldpruned_20.npy"))
    qc_meta = pd.read_csv(os.path.join(FEAT_DIR, "qc_auto_meta.csv"))
    prune_mask = np.load(os.path.join(FEAT_DIR, "ld_pruned_mask_317k.npy"))
    pruned_idx = np.where(prune_mask)[0]
    N = len(cohort)
    M = len(qc_meta)
    X_qc = np.memmap(os.path.join(FEAT_DIR, "X_qc_auto_int8.dat"), dtype=np.int8, mode="r", shape=(N, M))


    pc1, pc2 = pcs_gw[:, 0], pcs_gw[:, 1]
    cluster_top = (pc1 > 120) & (pc2 > 80)
    cluster_bot = (pc1 > 120) & (pc2 < -50)
    cluster_mid = (pc1 > 50) & (pc1 <= 120)

    def summarize_cluster(mask, name):
        sub = cohort.loc[mask]

        miss_317k = (X_qc[mask] < 0).mean(axis=1)
        return {
            "name": name,
            "n": int(mask.sum()),
            "AD_count": int((sub["Label"] == 1).sum()),
            "CN_count": int((sub["Label"] == 0).sum()),
            "AD_rate": float(sub["Label"].mean()) if len(sub) else 0.0,
            "PHASE_counts": sub["PHASE"].value_counts().to_dict(),
            "Platform_counts": sub["Platform"].value_counts().to_dict(),
            "Sex_counts": sub["inferred_sex"].value_counts().to_dict(),
            "mean_miss_317k": float(miss_317k.mean()) if len(sub) else 0.0,
            "max_miss_317k": float(miss_317k.max()) if len(sub) else 0.0,
            "old_NonEUR_flagged": int((sub["inferred_ancestry_group"] != "Majority_EUR_like").sum()),
            "sample_PTIDs_first5": sub["PTID"].head(5).tolist(),
        }

    c_top_info = summarize_cluster(cluster_top, "Cluster_UpperRight (PC1>120, PC2>80)")
    c_bot_info = summarize_cluster(cluster_bot, "Cluster_LowerRight (PC1>120, PC2<-50)")
    c_mid_info = summarize_cluster(cluster_mid, "Cluster_Middle (50<PC1<=120)")


    main_mask = (pc1 < 25) & (np.abs(pc2) < 25)
    c_main_info = summarize_cluster(main_mask, "Cluster_MainEUR (PC1<25, |PC2|<25)")


    miss_131k = np.zeros(N, dtype=np.float64)
    het_131k = np.zeros(N, dtype=np.float64)
    for s in range(0, len(pruned_idx), 25000):
        G = np.array(X_qc[:, pruned_idx[s:s+25000]])
        miss_131k += (G < 0).sum(axis=1)
        het_131k += (G == 1).sum(axis=1)
    miss_131k /= len(pruned_idx)
    het_131k /= len(pruned_idx)
    r_pc1_miss = float(np.corrcoef(pc1, miss_131k)[0, 1])
    r_pc2_miss = float(np.corrcoef(pc2, miss_131k)[0, 1])
    r_pc1_het = float(np.corrcoef(pc1, het_131k)[0, 1])
    r_pc2_het = float(np.corrcoef(pc2, het_131k)[0, 1])


    pc4_gw = pcs_gw[:, :4]
    med = np.median(pc4_gw, axis=0)
    mad = np.median(np.abs(pc4_gw - med), axis=0) * 1.4826 + 1e-8
    z_dist_gw = np.sqrt(np.sum(((pc4_gw - med) / mad) ** 2, axis=1))
    is_eur_gw = z_dist_gw <= 6.0
    cohort["gw131k_PC1"] = pcs_gw[:, 0]
    cohort["gw131k_PC2"] = pcs_gw[:, 1]
    cohort["gw131k_PC3"] = pcs_gw[:, 2]
    cohort["gw131k_PC4"] = pcs_gw[:, 3]
    cohort["miss_131k"] = miss_131k
    cohort["het_131k"] = het_131k
    cohort["gw131k_pc4_zdist"] = z_dist_gw
    cohort["gw131k_ancestry_group"] = np.where(is_eur_gw, "Majority_EUR_like", "Non_EUR_or_Admixed")

    ct_anc_gw = pd.crosstab(cohort["gw131k_ancestry_group"], cohort["Label"])
    chi2_anc, p_anc, _, _ = stats.chi2_contingency(ct_anc_gw)


    target_snps = ["rs6859", "rs157580", "rs2075650", "rs439401"]
    snp_to_idx = {s: i for i, s in enumerate(qc_meta["SNP"].to_numpy())}
    t_idx = [snp_to_idx[s] for s in target_snps]


    print("[KING] Computing KING-robust kinship on all 131,778 genome-wide LD-pruned autosomal SNPs...")
    kin_131k = compute_king_chunked(X_qc, pruned_idx)
    iu = np.triu_indices(N, k=1)
    kv = kin_131k[iu]
    pairs_131k = []
    for p_i in np.where(kv >= 0.0442)[0]:
        i, j = int(iu[0][p_i]), int(iu[1][p_i])
        val = float(kv[p_i])
        deg = "Duplicate/MZ" if val >= 0.354 else ("1st-degree" if val >= 0.177 else ("2nd-degree" if val >= 0.0884 else "3rd-degree"))
        pairs_131k.append({"idx1": i, "PTID1": cohort.loc[i, "PTID"], "idx2": j, "PTID2": cohort.loc[j, "PTID"], "KING_131k": val, "Degree": deg})

    drop_131k = set()
    for row in sorted(pairs_131k, key=lambda r: -r["KING_131k"]):
        if row["idx1"] not in drop_131k and row["idx2"] not in drop_131k:
            drop_131k.add(row["idx2"])
    unrel_131k = np.array([i not in drop_131k for i in range(N)], dtype=bool)
    cohort["is_unrelated_king131k"] = unrel_131k
    cohort.to_csv(os.path.join(OUT_DIR, "cohort_forensic_audited_1154.csv"), index=False)
    np.save(os.path.join(OUT_DIR, "unrelated_mask_131k.npy"), unrel_131k)
    np.save(os.path.join(OUT_DIR, "is_eur_gw131k.npy"), is_eur_gw)


    G4 = np.array(X_qc[unrel_131k][:, t_idx], dtype=np.float64)
    G4[G4 < 0] = np.nan
    r2_mat = np.zeros((4, 4))
    for a in range(4):
        for b in range(4):
            valid = (~np.isnan(G4[:, a])) & (~np.isnan(G4[:, b]))
            r = np.corrcoef(G4[valid, a], G4[valid, b])[0, 1]
            r2_mat[a, b] = float(r * r)


    all_vars = qc_meta["var"].to_numpy()
    rank_317k = np.argsort(np.argsort(-all_vars)) + 1
    pruned_vars = all_vars[pruned_idx]
    rank_in_pruned_map = {pruned_idx[pos_i]: int(r_i) for pos_i, r_i in enumerate(np.argsort(np.argsort(-pruned_vars)) + 1)}

    chr19_info = []
    for k_i, s in enumerate(target_snps):
        gi = t_idx[k_i]
        row = qc_meta.iloc[gi]
        chr19_info.append({
            "SNP": s,
            "Chr": int(row["_chr_num"]),
            "Position_hg18_or_array": int(row["_pos"]),
            "MAF": float(row["maf"]),
            "Variance": float(row["var"]),
            "Rank_in_317k_by_var": int(rank_317k[gi]),
            "In_131k_LDPruned": bool(prune_mask[gi]),
            "Rank_in_131k_LDPruned_by_var": rank_in_pruned_map.get(gi, -1),
        })

    out = {
        "pca_clusters_131k": {
            "main_EUR": c_main_info,
            "upper_right": c_top_info,
            "lower_right": c_bot_info,
            "middle": c_mid_info,
            "corr_PC1_miss131k": r_pc1_miss,
            "corr_PC2_miss131k": r_pc2_miss,
            "corr_PC1_het131k": r_pc1_het,
            "corr_PC2_het131k": r_pc2_het,
            "corrected_gw131k_EUR_n": int(is_eur_gw.sum()),
            "corrected_gw131k_EUR_pct": float(is_eur_gw.mean() * 100.0),
            "corrected_gw131k_EUR_AD_rate": float(cohort.loc[is_eur_gw, "Label"].mean()),
            "corrected_gw131k_NonEUR_n": int((~is_eur_gw).sum()),
            "corrected_gw131k_NonEUR_pct": float((~is_eur_gw).mean() * 100.0),
            "corrected_gw131k_NonEUR_AD_rate": float(cohort.loc[~is_eur_gw, "Label"].mean()),
            "corrected_gw131k_ancestry_chi2": float(chi2_anc),
            "corrected_gw131k_ancestry_p": float(p_anc),
            "cluster_top_all_flagged_NonEUR_now": bool(np.all(~is_eur_gw[cluster_top])),
        },
        "king_131k_summary": {
            "n_snps_used": int(len(pruned_idx)),
            "n_pairs_ge_00442": len(pairs_131k),
            "pairs": pairs_131k,
            "n_removed": len(drop_131k),
            "n_unrelated": int(unrel_131k.sum()),
        },
        "chr19_4snps_audit": {
            "metadata": chr19_info,
            "r2_matrix_4x4": {target_snps[i]: {target_snps[j]: round(r2_mat[i, j], 4) for j in range(4)} for i in range(4)},
        },
    }
    with open(os.path.join(OUT_DIR, "forensic_audit_report.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
