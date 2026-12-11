import concurrent.futures
import json
import os
import time
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler

from pathlib import Path
import sys
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
import config
PREPARED_DIR = str(config.PREPARED_DIR)
SAMPLE_DIR = str(config.SAMPLE_DIR)
DIAG_DIR = str(config.DIAG_DIR)
OUT_DIR = str(config.FEAT_DIR)
os.makedirs(OUT_DIR, exist_ok=True)


_CHIP_MAP_CACHE = {}

def _read_one_sample(args):
    idx, csv_path, ref_len, ref_head, qc_auto_idx, snp_to_pos = args
    df = pd.read_csv(csv_path, usecols=["SNP", "Genotype"], low_memory=False)
    snps = df["SNP"].astype(str).to_numpy()
    geno = df["Genotype"].to_numpy(dtype=np.float32)

    if len(snps) == ref_len and np.array_equal(snps[:2048], ref_head):
        sub = geno[qc_auto_idx]
    else:
        sig = (len(snps), snps[0], snps[min(100, len(snps)-1)], snps[-1])
        mapping = _CHIP_MAP_CACHE.get(sig)
        if mapping is None:

            src_list = []
            dst_list = []
            for si, s in enumerate(snps):
                p = snp_to_pos.get(s)
                if p is not None:
                    src_list.append(si)
                    dst_list.append(p)
            mapping = (np.array(src_list, dtype=np.int64), np.array(dst_list, dtype=np.int64))
            _CHIP_MAP_CACHE[sig] = mapping
        src_i, dst_i = mapping
        out = np.full(len(qc_auto_idx), np.nan, dtype=np.float32)
        out[dst_i] = geno[src_i]
        sub = out

    sub_i8 = np.where(np.isnan(sub), -1, np.rint(sub)).astype(np.int8)
    return idx, sub_i8


def build_or_load_qc_autosomal_matrix(sample_ids, ref_snp_ids, ref_df, qc_auto_idx):
    N = len(sample_ids)
    M = len(qc_auto_idx)
    dat_path = os.path.join(OUT_DIR, "X_qc_auto_int8.dat")
    meta_path = os.path.join(OUT_DIR, "qc_auto_meta.csv")

    if os.path.exists(dat_path) and os.path.exists(meta_path) and os.path.getsize(dat_path) == N * M:
        print(f"[LOAD] Existing full QC autosomal memmap found ({N} x {M})")
        X = np.memmap(dat_path, dtype=np.int8, mode="r", shape=(N, M))
        meta_df = pd.read_csv(meta_path)
        return X, meta_df

    print(f"[BUILD] Extracting full QC autosomal matrix ({N} samples x {M} SNPs) with 8 workers...")
    t0 = time.time()
    meta_df = ref_df.iloc[qc_auto_idx][["SNP", "Chr", "_chr_num", "_pos", "call_rate", "maf", "var"]].reset_index(drop=True)
    meta_df.to_csv(meta_path, index=False)

    qc_snps = meta_df["SNP"].to_numpy()
    snp_to_pos = {s: i for i, s in enumerate(qc_snps)}
    ref_len = len(ref_snp_ids)
    ref_head = ref_snp_ids[:2048]

    X = np.memmap(dat_path, dtype=np.int8, mode="w+", shape=(N, M))
    tasks = [
        (i, os.path.join(SAMPLE_DIR, f"{sid}.csv"), ref_len, ref_head, qc_auto_idx, snp_to_pos)
        for i, sid in enumerate(sample_ids)
    ]

    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for i, row_i8 in ex.map(_read_one_sample, tasks):
            X[i, :] = row_i8
            done += 1
            if done % 150 == 0 or done == N:
                print(f"  extracted {done}/{N} samples ({time.time() - t0:.1f}s)")
    X.flush()
    del X
    X = np.memmap(dat_path, dtype=np.int8, mode="r", shape=(N, M))
    return X, meta_df


def ld_prune_genome_wide(X_memmap, meta_df, window_kb: int = 500, r2_thresh: float = 0.2) -> np.ndarray:

    N, M = X_memmap.shape
    keep = np.zeros(M, dtype=bool)
    win_bp = window_kb * 1000
    chrs = meta_df["_chr_num"].to_numpy()
    pos = meta_df["_pos"].to_numpy()

    t0 = time.time()
    for c in range(1, 23):
        idx = np.where(chrs == c)[0]
        if len(idx) == 0:
            continue
        order = np.argsort(pos[idx])
        idx = idx[order]
        c_pos = pos[idx]


        Xc = X_memmap[:, idx].astype(np.float32)
        miss = Xc < 0
        if miss.any():
            Xc[miss] = np.nan
            mu = np.nanmean(Xc, axis=0)
            Xc = np.where(miss, mu[None, :], Xc)
        Xc -= Xc.mean(axis=0, keepdims=True)
        norms = np.linalg.norm(Xc, axis=0)
        valid = norms > 1e-8
        idx = idx[valid]
        c_pos = c_pos[valid]
        Xc = Xc[:, valid] / norms[valid]

        kept_local = []
        kept_pos = []

        active_vecs = np.empty((N, 256), dtype=np.float32)
        active_pos = np.empty(256, dtype=np.int64)
        a_start = 0
        a_end = 0

        for j in range(len(idx)):
            pj = c_pos[j]
            vj = Xc[:, j]
            while a_start < a_end and (pj - active_pos[a_start]) > win_bp:
                a_start += 1

            is_indep = True
            if a_end > a_start:
                r = vj @ active_vecs[:, a_start:a_end]
                if float(np.max(r * r)) >= r2_thresh:
                    is_indep = False

            if is_indep:
                kept_local.append(idx[j])

                if a_end == active_vecs.shape[1]:
                    cur_len = a_end - a_start
                    if cur_len > active_vecs.shape[1] // 2:
                        new_cap = active_vecs.shape[1] * 2
                        new_vecs = np.empty((N, new_cap), dtype=np.float32)
                        new_pos = np.empty(new_cap, dtype=np.int64)
                        new_vecs[:, :cur_len] = active_vecs[:, a_start:a_end]
                        new_pos[:cur_len] = active_pos[a_start:a_end]
                        active_vecs, active_pos = new_vecs, new_pos
                    else:
                        active_vecs[:, :cur_len] = active_vecs[:, a_start:a_end]
                        active_pos[:cur_len] = active_pos[a_start:a_end]
                    a_start = 0
                    a_end = cur_len
                active_vecs[:, a_end] = vj
                active_pos[a_end] = pj
                a_end += 1

        keep[kept_local] = True
        if c in (1, 6, 12, 19, 22):
            print(f"  [LD-PRUNE] Chr {c:2d}: kept {len(kept_local):6d} / {len(idx):6d} ({time.time() - t0:.1f}s)")
    return keep


def residualize_matrix_on_pcs(X_f: np.ndarray, pcs: np.ndarray) -> np.ndarray:

    N = X_f.shape[0]
    P = np.column_stack([np.ones(N, dtype=np.float64), pcs.astype(np.float64)])
    Q, _ = np.linalg.qr(P)
    Q32 = Q.astype(np.float32)
    return X_f - Q32 @ (Q32.T @ X_f)


def impute_and_standardize(X_int8: np.ndarray):
    Xf = X_int8.astype(np.float32)
    miss = Xf < 0
    if miss.any():
        Xf[miss] = np.nan
        mu = np.nanmean(Xf, axis=0)
        Xf = np.where(miss, mu[None, :], Xf)
    else:
        mu = Xf.mean(axis=0)
    sd = Xf.std(axis=0)
    sd = np.where(sd < 1e-6, 1.0, sd)
    return Xf, mu, sd


def main():
    sample_ids = np.load(os.path.join(PREPARED_DIR, "sample_ids.npy"), allow_pickle=True).astype(str)
    y = np.load(os.path.join(PREPARED_DIR, "y.npy")).astype(int)
    ref_snp_ids = np.load(os.path.join(PREPARED_DIR, "ref_snp_ids.npy"), allow_pickle=True).astype(str)
    orig_top50k_snps = np.load(os.path.join(PREPARED_DIR, "selected_snp_ids.npy"), allow_pickle=True).astype(str)
    qc_cr = np.load(os.path.join(PREPARED_DIR, "qc_call_rate.npy"))
    qc_maf = np.load(os.path.join(PREPARED_DIR, "qc_maf.npy"))
    qc_var = np.load(os.path.join(PREPARED_DIR, "qc_var.npy"))


    ref_csv = os.path.join(SAMPLE_DIR, f"{sample_ids[0]}.csv")
    ref_df = pd.read_csv(ref_csv, usecols=["SNP", "Chr", "Position"], low_memory=False)
    ref_df["SNP"] = ref_df["SNP"].astype(str)
    ref_df = ref_df.drop_duplicates(subset=["SNP"], keep="first")
    ref_df["_chr_num"] = pd.to_numeric(ref_df["Chr"], errors="coerce").fillna(99).astype(int)
    ref_df["_pos"] = pd.to_numeric(ref_df["Position"], errors="coerce").fillna(-1).astype(int)
    ref_df = ref_df.sort_values(by=["_chr_num", "_pos", "SNP"]).reset_index(drop=True)
    ref_df["call_rate"] = qc_cr
    ref_df["maf"] = qc_maf
    ref_df["var"] = qc_var

    qc_auto_mask = (qc_cr >= 0.95) & (qc_maf >= 0.01) & (qc_var >= 1e-6) & (ref_df["_chr_num"].between(1, 22).to_numpy())
    qc_auto_idx = np.where(qc_auto_mask)[0]
    print(f"[INFO] Total QC-passed autosomal SNPs: {len(qc_auto_idx)}")


    X_qc, meta_df = build_or_load_qc_autosomal_matrix(sample_ids, ref_snp_ids, ref_df, qc_auto_idx)
    N, M = X_qc.shape


    prune_path = os.path.join(OUT_DIR, "ld_pruned_mask_317k.npy")
    if os.path.exists(prune_path):
        prune_mask = np.load(prune_path)
        print(f"[LOAD] Existing genome-wide LD prune mask: {prune_mask.sum()} / {M} SNPs")
    else:
        print(f"[LD-PRUNE] Running genome-wide sliding-window LD pruning (500kb, r^2 < 0.2) on {M} QC autosomal SNPs...")
        prune_mask = ld_prune_genome_wide(X_qc, meta_df, window_kb=500, r2_thresh=0.2)
        np.save(prune_path, prune_mask)
        print(f"[LD-PRUNE] Done! Retained {prune_mask.sum()} / {M} independent autosomal SNPs ({prune_mask.mean()*100:.1f}%)")

    pruned_idx = np.where(prune_mask)[0]
    n_pruned = len(pruned_idx)


    print(f"[PCA] Computing Genome-Wide Top-20 PCs on {n_pruned} LD-pruned autosomal SNPs...")
    X_pruned_raw = np.array(X_qc[:, pruned_idx])
    X_pruned_f, mu_p, sd_p = impute_and_standardize(X_pruned_raw)
    X_pruned_std = (X_pruned_f - mu_p[None, :]) / sd_p[None, :]
    pca_gw = PCA(n_components=20, svd_solver="randomized", random_state=42)
    pcs_gw = pca_gw.fit_transform(X_pruned_std)
    np.save(os.path.join(OUT_DIR, "pcs_genomewide_ldpruned_20.npy"), pcs_gw.astype(np.float32))
    np.save(os.path.join(OUT_DIR, "pcs_genomewide_ldpruned_varratio.npy"), pca_gw.explained_variance_ratio_.astype(np.float32))


    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    X_pc10 = StandardScaler().fit_transform(pcs_gw[:, :10])
    prob_ad = cross_val_predict(LogisticRegression(C=1.0, max_iter=1000), X_pc10, y, cv=cv, method="predict_proba")[:, 1]
    gw_pc_rows = []
    for k in range(10):
        pk = pcs_gw[:, k]
        t_s, p_v = stats.ttest_ind(pk[y == 1], pk[y == 0], equal_var=False)
        auc_k = max(roc_auc_score(y, pk), 1.0 - roc_auc_score(y, pk))
        gw_pc_rows.append({
            "PC": f"PC{k+1}",
            "Explained_Var_Ratio": float(pca_gw.explained_variance_ratio_[k]),
            "AD_t_stat": float(t_s),
            "AD_ttest_p": float(p_v),
            "AD_single_AUC": float(auc_k),
        })
    pd.DataFrame(gw_pc_rows).to_csv(os.path.join(OUT_DIR, "genomewide_ldpruned_pc_assoc.csv"), index=False)


    var_pruned = X_pruned_f.var(axis=0)
    top50k_ldp_local = np.argsort(-var_pruned)[:50000]
    top50k_ldp_local.sort()
    top50k_ldp_global = pruned_idx[top50k_ldp_local]
    snps_ldp_50k = meta_df["SNP"].to_numpy()[top50k_ldp_global]
    np.save(os.path.join(OUT_DIR, "panelB_ldpruned_top50k_idx.npy"), top50k_ldp_global)
    np.save(os.path.join(OUT_DIR, "panelB_ldpruned_top50k_snps.npy"), snps_ldp_50k)


    print("[PC-RESID] Residualizing all 317,687 QC autosomal SNPs on Top-10 genome-wide PCs BEFORE variance selection...")
    var_pcres = np.zeros(M, dtype=np.float32)
    chunk = 20000
    for s in range(0, M, chunk):
        e = min(M, s + chunk)
        Xc_f, _, _ = impute_and_standardize(np.array(X_qc[:, s:e]))
        Xc_res = residualize_matrix_on_pcs(Xc_f, pcs_gw[:, :10])
        var_pcres[s:e] = Xc_res.var(axis=0)

    top50k_pcres_global = np.argsort(-var_pcres)[:50000]
    top50k_pcres_global.sort()
    snps_pcres_50k = meta_df["SNP"].to_numpy()[top50k_pcres_global]
    np.save(os.path.join(OUT_DIR, "panelC_pcresid_top50k_idx.npy"), top50k_pcres_global)
    np.save(os.path.join(OUT_DIR, "panelC_pcresid_top50k_snps.npy"), snps_pcres_50k)


    var_ldp_pcres = var_pcres[pruned_idx]
    top50k_ldp_pcres_local = np.argsort(-var_ldp_pcres)[:50000]
    top50k_ldp_pcres_local.sort()
    top50k_ldp_pcres_global = pruned_idx[top50k_ldp_pcres_local]
    snps_ldp_pcres_50k = meta_df["SNP"].to_numpy()[top50k_ldp_pcres_global]
    np.save(os.path.join(OUT_DIR, "panelD_ldpruned_pcresid_top50k_idx.npy"), top50k_ldp_pcres_global)
    np.save(os.path.join(OUT_DIR, "panelD_ldpruned_pcresid_top50k_snps.npy"), snps_ldp_pcres_50k)


    set_orig = set(orig_top50k_snps)
    set_ldp = set(snps_ldp_50k)
    set_pcres = set(snps_pcres_50k)
    set_both = set(snps_ldp_pcres_50k)

    def jaccard(a, b):
        return len(a & b) / len(a | b)


    key_loci = {
        "rs744373 (BIN1)": "rs744373",
        "rs242557 (MAPT)": "rs242557",
        "rs1045642 (ABCB1)": "rs1045642",
        "rs3747742 (TREML2)": "rs3747742",
        "rs439401 (APOE)": "rs439401",
        "rs429358 (APOE-e4)": "rs429358",
        "rs2075650 (TOMM40/APOE)": "rs2075650",
        "rs4420638 (APOC1/APOE)": "rs4420638",
        "rs6859 (NECTIN2/APOE)": "rs6859",
        "rs157580 (TOMM40/APOE)": "rs157580",
    }
    set_qc_auto = set(meta_df["SNP"].to_numpy())
    set_pruned_all = set(meta_df["SNP"].to_numpy()[pruned_idx])
    loci_presence = {}
    for name, rs in key_loci.items():
        loci_presence[name] = {
            "in_QC_317k_auto": rs in set_qc_auto,
            "in_LDPruned_all": rs in set_pruned_all,
            "in_Orig_Top50k": rs in set_orig,
            "in_LDPruned_Top50k": rs in set_ldp,
            "in_PCResid_Top50k": rs in set_pcres,
        }

    summary = {
        "n_samples": int(N),
        "n_qc_autosomal_snps": int(M),
        "n_genomewide_ldpruned_snps": int(n_pruned),
        "ld_pruning_retention_pct": float(n_pruned / M * 100.0),
        "gw_pc1_10_cum_var": float(np.sum(pca_gw.explained_variance_ratio_[:10])),
        "gw_pc1_10_AD_5fold_AUC": float(roc_auc_score(y, prob_ad)),
        "gw_pc1_10_AD_5fold_ACC": float(accuracy_score(y, (prob_ad >= 0.5).astype(int))),
        "gw_pc1_10_AD_5fold_F1": float(f1_score(y, (prob_ad >= 0.5).astype(int))),
        "panel_overlap": {
            "Orig_50k_vs_LDPruned_50k_overlap": len(set_orig & set_ldp),
            "Orig_50k_vs_LDPruned_50k_pct": float(len(set_orig & set_ldp) / 50000 * 100.0),
            "Orig_50k_vs_LDPruned_50k_jaccard": float(jaccard(set_orig, set_ldp)),
            "Orig_50k_vs_PCResid_50k_overlap": len(set_orig & set_pcres),
            "Orig_50k_vs_PCResid_50k_pct": float(len(set_orig & set_pcres) / 50000 * 100.0),
            "Orig_50k_vs_PCResid_50k_jaccard": float(jaccard(set_orig, set_pcres)),
            "Orig_50k_vs_LDPruned_PCResid_50k_overlap": len(set_orig & set_both),
            "Orig_50k_vs_LDPruned_PCResid_50k_pct": float(len(set_orig & set_both) / 50000 * 100.0),
            "LDPruned_50k_vs_LDPruned_PCResid_50k_overlap": len(set_ldp & set_both),
            "LDPruned_50k_vs_LDPruned_PCResid_50k_pct": float(len(set_ldp & set_both) / 50000 * 100.0),
        },
        "key_ad_loci_presence": loci_presence,
    }

    with open(os.path.join(OUT_DIR, "ld_pruning_pcresid_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n=== STEP 3 SUMMARY ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
