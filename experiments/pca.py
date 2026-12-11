import json
import os
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, r2_score
from sklearn.model_selection import StratifiedKFold, KFold, cross_val_predict
from sklearn.preprocessing import StandardScaler

from pathlib import Path
import sys
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
import config
PREPARED_DIR = str(config.PREPARED_DIR)
OUT_DIR = str(config.DIAG_DIR)
os.makedirs(OUT_DIR, exist_ok=True)


class MLPEncoder(nn.Module):
    def __init__(self, in_dim: int, emb_dim: int = 256, hidden=(1024, 512)):
        super().__init__()
        h1, h2 = hidden
        self.net = nn.Sequential(
            nn.Linear(in_dim, h1),
            nn.LayerNorm(h1),
            nn.GELU(),
            nn.Linear(h1, h2),
            nn.LayerNorm(h2),
            nn.GELU(),
            nn.Linear(h2, emb_dim),
        )

    def forward(self, x):
        return self.net(x)


def ld_prune_fast_chrom(X_std: np.ndarray, chrs: np.ndarray, pos: np.ndarray,
                        window_kb: int = 500, r2_thresh: float = 0.2) -> np.ndarray:

    N, M = X_std.shape
    keep = np.zeros(M, dtype=bool)
    win_bp = window_kb * 1000

    unique_chrs = np.unique(chrs)
    for c in unique_chrs:
        idx = np.where(chrs == c)[0]

        order = np.argsort(pos[idx])
        idx = idx[order]
        c_pos = pos[idx]

        Xc = X_std[:, idx]
        norms = np.linalg.norm(Xc, axis=0)
        valid = norms > 1e-8
        idx = idx[valid]
        c_pos = c_pos[valid]
        Xc = Xc[:, valid] / norms[valid]

        kept_local = []
        kept_pos = []
        kept_vecs = []

        for j in range(len(idx)):
            pj = c_pos[j]
            vj = Xc[:, j]


            while kept_pos and (pj - kept_pos[0]) > win_bp:
                kept_pos.pop(0)
                kept_vecs.pop(0)
            if not kept_vecs:
                kept_local.append(idx[j])
                kept_pos.append(pj)
                kept_vecs.append(vj)
            else:
                mat = np.column_stack(kept_vecs)
                r2 = (vj @ mat) ** 2
                if np.max(r2) < r2_thresh:
                    kept_local.append(idx[j])
                    kept_pos.append(pj)
                    kept_vecs.append(vj)

        keep[kept_local] = True
    return keep


def compute_king_kinship(G_raw: np.ndarray) -> tuple:

    N, M = G_raw.shape
    het = (G_raw == 1).astype(np.float32)
    hom0 = (G_raw == 0).astype(np.float32)
    hom2 = (G_raw == 2).astype(np.float32)

    n_het = het.sum(axis=1)
    n_het_shared = het @ het.T
    n_opp_hom = hom0 @ hom2.T + hom2 @ hom0.T

    denom = n_het[:, None] + n_het[None, :]
    denom = np.maximum(denom, 1.0)
    kinship = (n_het_shared - 2.0 * n_opp_hom) / denom
    np.fill_diagonal(kinship, 0.5)


    G = G_raw.astype(np.float32)
    miss = G < 0
    G[miss] = np.nan
    mu = np.nanmean(G, axis=0)
    p = np.clip(mu / 2.0, 1e-4, 1.0 - 1e-4)
    G_imp = np.where(miss, mu[None, :], G)
    Z = G_imp - 2.0 * p[None, :]
    denom_grm = 2.0 * np.sum(p * (1.0 - p))
    grm = (Z @ Z.T) / denom_grm
    return kinship, grm


def analyze_pcs(pcs: np.ndarray, var_ratio: np.ndarray, y: np.ndarray,
                is_omni: np.ndarray, is_male: np.ndarray, label_prefix: str):
    rows = []
    for k in range(10):
        pk = pcs[:, k]

        g1, g0 = pk[y == 1], pk[y == 0]
        t_ad, p_ad = stats.ttest_ind(g1, g0, equal_var=False)
        u_ad, pu_ad = stats.mannwhitneyu(g1, g0, alternative="two-sided")
        d_ad = (g1.mean() - g0.mean()) / np.sqrt(0.5 * (g1.var(ddof=1) + g0.var(ddof=1)) + 1e-12)
        auc_ad = max(roc_auc_score(y, pk), 1.0 - roc_auc_score(y, pk))


        p1, p0 = pk[is_omni == 1], pk[is_omni == 0]
        t_pl, p_pl = stats.ttest_ind(p1, p0, equal_var=False)
        auc_pl = max(roc_auc_score(is_omni, pk), 1.0 - roc_auc_score(is_omni, pk))


        s1, s0 = pk[is_male == 1], pk[is_male == 0]
        t_sx, p_sx = stats.ttest_ind(s1, s0, equal_var=False)
        auc_sx = max(roc_auc_score(is_male, pk), 1.0 - roc_auc_score(is_male, pk))

        rows.append({
            "PC_Set": label_prefix,
            "PC": f"PC{k+1}",
            "Explained_Var_Ratio": float(var_ratio[k]),
            "AD_t_stat": float(t_ad),
            "AD_ttest_p": float(p_ad),
            "AD_mwu_p": float(pu_ad),
            "AD_cohens_d": float(d_ad),
            "AD_single_AUC": float(auc_ad),
            "Platform_ttest_p": float(p_pl),
            "Platform_AUC": float(auc_pl),
            "Sex_ttest_p": float(p_sx),
            "Sex_AUC": float(auc_sx),
        })


    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    X_pc10 = StandardScaler().fit_transform(pcs[:, :10])
    lr = LogisticRegression(C=1.0, max_iter=1000)

    prob_ad = cross_val_predict(lr, X_pc10, y, cv=cv, method="predict_proba")[:, 1]
    prob_pl = cross_val_predict(lr, X_pc10, is_omni, cv=cv, method="predict_proba")[:, 1]
    prob_sx = cross_val_predict(lr, X_pc10, is_male, cv=cv, method="predict_proba")[:, 1]


    lr_full = LogisticRegression(C=1e6, max_iter=2000).fit(X_pc10, y)
    p_hat = np.clip(lr_full.predict_proba(X_pc10)[:, 1], 1e-12, 1 - 1e-12)
    ll_full = np.sum(y * np.log(p_hat) + (1 - y) * np.log(1 - p_hat))
    p_null = y.mean()
    ll_null = np.sum(y * np.log(p_null) + (1 - y) * np.log(1 - p_null))
    lrt_stat = 2.0 * (ll_full - ll_null)
    lrt_p = float(stats.chi2.sf(lrt_stat, df=10))
    mcfadden_r2 = float(1.0 - ll_full / ll_null)

    summary = {
        "pc_set": label_prefix,
        "pc1_10_cum_var": float(np.sum(var_ratio[:10])),
        "pc1_20_cum_var": float(np.sum(var_ratio[:20])),
        "pc1_10_AD_5fold_AUC": float(roc_auc_score(y, prob_ad)),
        "pc1_10_AD_5fold_ACC": float(accuracy_score(y, (prob_ad >= 0.5).astype(int))),
        "pc1_10_AD_5fold_F1": float(f1_score(y, (prob_ad >= 0.5).astype(int))),
        "pc1_10_AD_LRT_chi2": float(lrt_stat),
        "pc1_10_AD_LRT_p": lrt_p,
        "pc1_10_AD_McFadden_R2": mcfadden_r2,
        "pc1_10_Platform_5fold_AUC": float(roc_auc_score(is_omni, prob_pl)),
        "pc1_10_Sex_5fold_AUC": float(roc_auc_score(is_male, prob_sx)),
    }
    return pd.DataFrame(rows), summary


def main():
    meta = json.load(open(os.path.join(PREPARED_DIR, "meta.json"), "r", encoding="utf-8"))
    N, K = int(meta["n_samples"]), int(meta["n_snps_selected"])
    y = np.load(os.path.join(PREPARED_DIR, "y.npy")).astype(int)
    mean_50k = np.load(os.path.join(PREPARED_DIR, "mean.npy")).astype(np.float32)
    std_50k = np.load(os.path.join(PREPARED_DIR, "std.npy")).astype(np.float32)

    X_raw = np.array(np.memmap(os.path.join(PREPARED_DIR, "X_int8.dat"), dtype=np.int8, mode="r", shape=(N, K)))
    snp_meta = pd.read_csv(os.path.join(OUT_DIR, "top50k_snp_metadata.csv"), low_memory=False)
    cohort = pd.read_csv(os.path.join(OUT_DIR, "cohort_provenance_1154.csv"))

    is_omni = cohort["Platform"].str.contains("OmniExpress").astype(int).to_numpy()
    is_chrX = (snp_meta["Chr"].astype(str) == "X").to_numpy()
    is_auto = snp_meta["is_autosome"].to_numpy().astype(bool)


    X_chrX = X_raw[:, is_chrX]
    valid_x = X_chrX >= 0
    chrX_het_rate = np.sum((X_chrX == 1) & valid_x, axis=1) / np.maximum(valid_x.sum(axis=1), 1)

    is_male = (chrX_het_rate < 0.05).astype(int)
    cohort["chrX_het_rate"] = chrX_het_rate
    cohort["inferred_sex"] = np.where(is_male == 1, "Male", "Female")
    ct_sex_ad = pd.crosstab(cohort["inferred_sex"], cohort["Label"])
    chi2_sex, p_sex_ad, _, _ = stats.chi2_contingency(ct_sex_ad)
    print(f"[SEX] Males={is_male.sum()} (AD rate={y[is_male==1].mean():.3f}), "
          f"Females={(is_male==0).sum()} (AD rate={y[is_male==0].mean():.3f}), "
          f"chi2={chi2_sex:.3f}, p={p_sex_ad:.3e}")


    X_imp = X_raw.astype(np.float32)
    miss = X_imp < 0
    X_imp[miss] = np.take(mean_50k, np.where(miss)[1])
    X_std = (X_imp - mean_50k[None, :]) / std_50k[None, :]


    print("[PCA] Running PCA on original Top-50,000 SNPs...")
    pca_50k = PCA(n_components=20, svd_solver="randomized", random_state=42)
    pcs_50k = pca_50k.fit_transform(X_std)
    df_pc50k, sum_pc50k = analyze_pcs(pcs_50k, pca_50k.explained_variance_ratio_, y, is_omni, is_male, "Top50k_All")


    print("[PCA] Running PCA on 45,891 autosomal SNPs...")
    X_auto_std = X_std[:, is_auto]
    pca_auto = PCA(n_components=20, svd_solver="randomized", random_state=42)
    pcs_auto = pca_auto.fit_transform(X_auto_std)
    df_pcauto, sum_pcauto = analyze_pcs(pcs_auto, pca_auto.explained_variance_ratio_, y, is_omni, is_male, "Top50k_Autosomal")


    print("[LD-PRUNE] Pruning 45,891 autosomal SNPs (window=500kb, r^2<0.2) for clean ancestry PCA & kinship...")
    auto_meta = snp_meta.loc[is_auto].reset_index(drop=True)
    prune_mask = ld_prune_fast_chrom(
        X_auto_std,
        auto_meta["_chr_num"].to_numpy(),
        auto_meta["_pos"].to_numpy(),
        window_kb=500,
        r2_thresh=0.2,
    )
    n_pruned = int(prune_mask.sum())
    print(f"[LD-PRUNE] Retained {n_pruned} / {X_auto_std.shape[1]} independent autosomal SNPs (r^2 < 0.2)")
    X_pruned_std = X_auto_std[:, prune_mask]
    X_pruned_raw = X_raw[:, is_auto][:, prune_mask]

    pca_pruned = PCA(n_components=20, svd_solver="randomized", random_state=42)
    pcs_pruned = pca_pruned.fit_transform(X_pruned_std)
    df_pcpruned, sum_pcpruned = analyze_pcs(pcs_pruned, pca_pruned.explained_variance_ratio_, y, is_omni, is_male, "LDPruned_Autosomal")


    pc_assoc_df = pd.concat([df_pc50k, df_pcauto, df_pcpruned], ignore_index=True)
    pc_assoc_df.to_csv(os.path.join(OUT_DIR, "pc_association_audit.csv"), index=False)


    for k in range(10):
        cohort[f"Top50k_PC{k+1}"] = pcs_50k[:, k]
        cohort[f"AutoPruned_PC{k+1}"] = pcs_pruned[:, k]


    pc4 = pcs_pruned[:, :4]
    med = np.median(pc4, axis=0)
    mad = np.median(np.abs(pc4 - med), axis=0) * 1.4826 + 1e-8
    z_dist = np.sqrt(np.sum(((pc4 - med) / mad) ** 2, axis=1))

    is_eur_like = z_dist <= 6.0
    cohort["ancestry_pc4_zdist"] = z_dist
    cohort["inferred_ancestry_group"] = np.where(is_eur_like, "Majority_EUR_like", "Non_EUR_or_Admixed")
    ct_anc = pd.crosstab(cohort["inferred_ancestry_group"], cohort["Label"])
    chi2_anc, p_anc_ad, _, _ = stats.chi2_contingency(ct_anc) if ct_anc.shape == (2, 2) else (0.0, 1.0, 0, None)
    print(f"[ANCESTRY] Majority_EUR_like={is_eur_like.sum()} ({is_eur_like.mean()*100:.1f}%, AD={y[is_eur_like].mean():.3f}), "
          f"Non_EUR_or_Admixed={(~is_eur_like).sum()} ({(~is_eur_like).mean()*100:.1f}%, AD={y[~is_eur_like].mean():.3f}), "
          f"chi2={chi2_anc:.3f}, p={p_anc_ad:.3e}")


    print("[KINSHIP] Computing pairwise KING-robust kinship & VanRaden GRM on LD-pruned autosomal SNPs...")
    kinship, grm = compute_king_kinship(X_pruned_raw)
    iu = np.triu_indices(N, k=1)
    k_vals = kinship[iu]
    g_vals = grm[iu]

    rel_pairs = []

    high_idx = np.where((k_vals >= 0.0442) | (g_vals >= 0.0884))[0]
    for idx_pair in high_idx:
        i, j = int(iu[0][idx_pair]), int(iu[1][idx_pair])
        kv = float(k_vals[idx_pair])
        gv = float(g_vals[idx_pair])
        if kv >= 0.354:
            deg = "Duplicate/MZ"
        elif kv >= 0.177:
            deg = "1st-degree"
        elif kv >= 0.0884:
            deg = "2nd-degree"
        elif kv >= 0.0442:
            deg = "3rd-degree"
        else:
            deg = "GRM>=0.0884_only"
        rel_pairs.append({
            "idx1": i, "PTID1": cohort.loc[i, "PTID"], "Label1": int(y[i]), "Phase1": cohort.loc[i, "PHASE"],
            "idx2": j, "PTID2": cohort.loc[j, "PTID"], "Label2": int(y[j]), "Phase2": cohort.loc[j, "PHASE"],
            "KING_kinship": kv, "GRM_value": gv, "Degree": deg
        })
    rel_df = pd.DataFrame(rel_pairs)
    rel_df.to_csv(os.path.join(OUT_DIR, "related_pairs_audit.csv"), index=False)


    drop_set = set()
    for row in sorted(rel_pairs, key=lambda r: -r["KING_kinship"]):
        if row["KING_kinship"] >= 0.0442:
            if row["idx1"] not in drop_set and row["idx2"] not in drop_set:
                drop_set.add(row["idx2"])
    unrelated_mask = np.array([i not in drop_set for i in range(N)], dtype=bool)
    cohort["is_unrelated_king0442"] = unrelated_mask
    cohort.to_csv(os.path.join(OUT_DIR, "cohort_with_pcs_ancestry_kinship.csv"), index=False)
    np.save(os.path.join(OUT_DIR, "pcs_top50k.npy"), pcs_50k.astype(np.float32))
    np.save(os.path.join(OUT_DIR, "pcs_autosomal_pruned.npy"), pcs_pruned.astype(np.float32))
    np.save(os.path.join(OUT_DIR, "unrelated_mask.npy"), unrelated_mask)

    kin_summary = {
        "n_ld_pruned_autosomal_snps": n_pruned,
        "max_offdiag_king": float(np.max(k_vals)),
        "p99_offdiag_king": float(np.percentile(k_vals, 99)),
        "max_offdiag_grm": float(np.max(g_vals)),
        "n_pairs_dup_mz": int(np.sum(k_vals >= 0.354)),
        "n_pairs_1st_deg": int(np.sum((k_vals >= 0.177) & (k_vals < 0.354))),
        "n_pairs_2nd_deg": int(np.sum((k_vals >= 0.0884) & (k_vals < 0.177))),
        "n_pairs_3rd_deg": int(np.sum((k_vals >= 0.0442) & (k_vals < 0.0884))),
        "n_individuals_removed_king0442": int(len(drop_set)),
        "n_unrelated_remaining": int(unrelated_mask.sum()),
    }
    print("[KINSHIP] Summary:", json.dumps(kin_summary, indent=2))


    ckpt_path = os.path.join(PREPARED_DIR, "encoder_pretrain.pt")
    emb_audit = {}
    if os.path.exists(ckpt_path):
        print("[ENCODER AUDIT] Loading original pretrained encoder_pretrain.pt...")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        emb_dim = int(ckpt.get("emb_dim", 256))
        encoder = MLPEncoder(in_dim=K, emb_dim=emb_dim).to(device)
        encoder.load_state_dict(ckpt["encoder"])
        encoder.eval()

        Z_list = []
        with torch.no_grad():
            for s in range(0, N, 128):
                xb = torch.from_numpy(X_std[s:s+128]).to(device)
                Z_list.append(encoder(xb).cpu().numpy())
        Z = np.concatenate(Z_list, axis=0)
        Z_sc = StandardScaler().fit_transform(Z)

        kf = KFold(n_splits=5, shuffle=True, random_state=42)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

        pc_r2_top50k = {}
        pc_maxr_top50k = {}
        pc_r2_auto = {}
        pc_maxr_auto = {}
        for k in range(5):
            pred_k = cross_val_predict(Ridge(alpha=100.0), Z_sc, pcs_50k[:, k], cv=kf)
            pc_r2_top50k[f"PC{k+1}"] = float(r2_score(pcs_50k[:, k], pred_k))
            corrs = [abs(np.corrcoef(Z[:, d], pcs_50k[:, k])[0, 1]) for d in range(Z.shape[1]) if np.std(Z[:, d]) > 1e-8]
            pc_maxr_top50k[f"PC{k+1}"] = float(max(corrs)) if corrs else 0.0

            pred_ka = cross_val_predict(Ridge(alpha=100.0), Z_sc, pcs_pruned[:, k], cv=kf)
            pc_r2_auto[f"AutoPC{k+1}"] = float(r2_score(pcs_pruned[:, k], pred_ka))
            corrs_a = [abs(np.corrcoef(Z[:, d], pcs_pruned[:, k])[0, 1]) for d in range(Z.shape[1]) if np.std(Z[:, d]) > 1e-8]
            pc_maxr_auto[f"AutoPC{k+1}"] = float(max(corrs_a)) if corrs_a else 0.0


        p_z_ad = cross_val_predict(LogisticRegression(C=0.1, max_iter=1000), Z_sc, y, cv=skf, method="predict_proba")[:, 1]
        p_z_pl = cross_val_predict(LogisticRegression(C=0.1, max_iter=1000), Z_sc, is_omni, cv=skf, method="predict_proba")[:, 1]
        p_z_sx = cross_val_predict(LogisticRegression(C=0.1, max_iter=1000), Z_sc, is_male, cv=skf, method="predict_proba")[:, 1]


        test_idx = np.load(os.path.join(PREPARED_DIR, "test_idx.npy"))
        Z_te = torch.from_numpy(Z[test_idx])
        Y_te = y[test_idx]
        rng = np.random.default_rng(42)
        fs_res = {}
        for use_mix in [False, True]:
            accs, aucs, f1s = [], [], []
            for _ in range(200):
                s_idx, q_idx = [], []
                for c in (0, 1):
                    cidx = np.where(Y_te == c)[0]
                    ch = rng.choice(cidx, size=5 + 20, replace=False)
                    s_idx.append(ch[:5])
                    q_idx.append(ch[5:])
                s_idx = np.concatenate(s_idx)
                q_idx = np.concatenate(q_idx)
                zs, ys, zq, yq = Z_te[s_idx], torch.from_numpy(Y_te[s_idx]), Z_te[q_idx], Y_te[q_idx]
                protos = []
                for c in (0, 1):
                    zc = zs[ys == c]
                    if use_mix:
                        z_aug = [zc]
                        for _m in range(3):
                            ii = rng.integers(0, zc.size(0), size=zc.size(0))
                            jj = rng.integers(0, zc.size(0), size=zc.size(0))
                            lam = float(rng.beta(0.4, 0.4))
                            z_aug.append(lam * zc[ii] + (1.0 - lam) * zc[jj])
                        protos.append(torch.cat(z_aug, dim=0).mean(dim=0))
                    else:
                        protos.append(zc.mean(dim=0))
                protos = torch.stack(protos, dim=0)
                d2 = ((zq[:, None, :] - protos[None, :, :]) ** 2).sum(dim=2)
                probs = torch.softmax(-d2, dim=1).numpy()[:, 1]
                preds = (probs >= 0.5).astype(int)
                accs.append(accuracy_score(yq, preds))
                aucs.append(roc_auc_score(yq, probs))
                f1s.append(f1_score(yq, preds))
            key = "proto_mixup_1" if use_mix else "proto_mixup_0"
            fs_res[key] = {
                "ACC_mean": float(np.mean(accs)), "ACC_std": float(np.std(accs)),
                "AUC_mean": float(np.mean(aucs)), "AUC_std": float(np.std(aucs)),
                "F1_mean": float(np.mean(f1s)), "F1_std": float(np.std(f1s)),
            }

        emb_audit = {
            "Z_to_Top50k_PC_CV_R2": pc_r2_top50k,
            "Z_to_Top50k_PC_max_abs_r": pc_maxr_top50k,
            "Z_to_AutoPruned_PC_CV_R2": pc_r2_auto,
            "Z_to_AutoPruned_PC_max_abs_r": pc_maxr_auto,
            "Z_linear_probe_AD_5fold_AUC": float(roc_auc_score(y, p_z_ad)),
            "Z_linear_probe_Platform_5fold_AUC": float(roc_auc_score(is_omni, p_z_pl)),
            "Z_linear_probe_Sex_5fold_AUC": float(roc_auc_score(is_male, p_z_sx)),
            "Original_ckpt_test_fewshot_K5": fs_res,
        }

    full_report = {
        "sex_audit": {
            "n_male": int(is_male.sum()),
            "n_female": int((is_male == 0).sum()),
            "male_AD_rate": float(y[is_male == 1].mean()),
            "female_AD_rate": float(y[is_male == 0].mean()),
            "chi2_sex_vs_AD": float(chi2_sex),
            "p_sex_vs_AD": float(p_sex_ad),
        },
        "ancestry_audit": {
            "n_majority_EUR_like": int(is_eur_like.sum()),
            "pct_majority_EUR_like": float(is_eur_like.mean() * 100.0),
            "EUR_like_AD_rate": float(y[is_eur_like].mean()),
            "n_non_EUR_or_admixed": int((~is_eur_like).sum()),
            "pct_non_EUR_or_admixed": float((~is_eur_like).mean() * 100.0),
            "non_EUR_AD_rate": float(y[~is_eur_like].mean()),
            "chi2_ancestry_vs_AD": float(chi2_anc),
            "p_ancestry_vs_AD": float(p_anc_ad),
        },
        "pca_summaries": {
            "Top50k_All": sum_pc50k,
            "Top50k_Autosomal": sum_pcauto,
            "LDPruned_Autosomal": sum_pcpruned,
        },
        "kinship_summary": kin_summary,
        "pretrained_encoder_audit": emb_audit,
    }

    with open(os.path.join(OUT_DIR, "pca_relatedness_encoder_audit.json"), "w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2, ensure_ascii=False)

    print("\n=== FULL DIAGNOSTIC SUMMARY ===")
    print(json.dumps(full_report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
