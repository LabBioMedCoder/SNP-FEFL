import json
import os
import sys
import time
import warnings
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")
from pathlib import Path
import sys
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
import config
sys.path.insert(0, str(Path(__file__).resolve().parent))
from importlib import import_module
m6 = import_module("05_run_clean_experiments")

PREPARED_DIR = str(config.PREPARED_DIR)
FEAT_DIR = str(config.FEAT_DIR)
AUDIT_DIR = str(config.AUDIT_DIR)
V2_DIR = str(config.CLEAN_DIR)
OUT_DIR = str(config.EXTRA_DIAG_DIR)
os.makedirs(OUT_DIR, exist_ok=True)

SEEDS = [42, 100, 2024, 2025, 2026]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def fast_gwas_prs_on_subset(X_auto, sub_idx, y_sub, C_sub, va_idx, y_va, te_idx, meta_chr, meta_pos):

    cl_idx, betas, pvals = m6.train_gwas_ld_clump_gpu(
        X_auto, meta_chr, meta_pos, sub_idx, y_sub, C_sub,
        r2_thresh=0.2, window_bp=500_000, max_candidates=5000
    )
    _, pte, _, _ = m6.run_ct_prs(
        X_auto, sub_idx, va_idx, te_idx, y_sub, y_va, cl_idx, betas, pvals,
        p_grid=(1e-4, 1e-3, 5e-3, 1e-2, 5e-2, 0.1, 0.5)
    )
    return pte


def main():
    t0 = time.time()
    print(f"=== Reviewer #3 Real Empirical Verification Suite (Device: {DEVICE}) ===", flush=True)


    df_all = pd.read_csv(os.path.join(AUDIT_DIR, "cohort_forensic_audited_1154.csv"))
    unrel = np.load(os.path.join(AUDIT_DIR, "unrelated_mask_131k.npy"))
    keep = np.where(unrel)[0]
    df = df_all.iloc[keep].reset_index(drop=True)
    y = df["Label"].values.astype(np.int64)
    plat = (df["Platform"].values == "Illumina_Human610_Quad (ADNI-1)").astype(np.int64)
    sex = (df["inferred_sex"].values == "Male").astype(np.int64)
    N = len(df)

    ref_snps = set(np.load(os.path.join(PREPARED_DIR, "ref_snp_ids.npy"), allow_pickle=True).astype(str).tolist())
    orig_snps = np.load(os.path.join(PREPARED_DIR, "selected_snp_ids.npy"), allow_pickle=True).astype(str)
    orig_set = set(orig_snps.tolist())

    meta_auto = pd.read_csv(os.path.join(FEAT_DIR, "qc_auto_meta.csv"))
    P_auto = len(meta_auto)
    meta_snp = meta_auto["SNP"].values.astype(str)
    meta_chr = meta_auto["_chr_num"].values.astype(np.int32)
    meta_pos = meta_auto["_pos"].values.astype(np.int64)
    auto_snp_to_idx = {s: i for i, s in enumerate(meta_snp)}

    ld_mask = np.load(os.path.join(FEAT_DIR, "ld_pruned_mask_317k.npy"))
    pruned_idx = np.where(ld_mask)[0]
    pruned_set = set(meta_snp[pruned_idx].tolist())

    X_auto = np.array(
        np.memmap(os.path.join(FEAT_DIR, "X_qc_auto_int8.dat"), dtype=np.int8, mode="r", shape=(1154, P_auto))[keep],
        dtype=np.int8
    )
    X_pruned = X_auto[:, pruned_idx]


    print("\n--- CHECK 1: APOE Variant Presence & Quantitative Importance Audit ---", flush=True)
    all_idx = np.arange(N)
    PC_all, _, _ = m6.fit_train_only_pca_gpu(X_pruned, all_idx, all_idx[:2], all_idx[:2], n_pcs=10)
    Cfull_all = np.column_stack([PC_all, plat, sex]).astype(np.float32)


    _, betas_all, pvals_all = m6.train_gwas_ld_clump_gpu(
        X_auto, meta_chr, meta_pos, all_idx, y, Cfull_all, max_candidates=100
    )


    _, _, _, top50k_res_loc = m6.residualize_and_select_topM_gpu(
        X_pruned, all_idx, all_idx[:2], all_idx[:2], Cfull_all, Cfull_all[:2], Cfull_all[:2], top_M=50000
    )
    res50k_snps = set(meta_snp[pruned_idx[top50k_res_loc]].tolist())


    attr_unadj = pd.read_csv(os.path.join(V2_DIR, "attribution_top200_Unadj_Top50k.csv"))
    attr_res = pd.read_csv(os.path.join(V2_DIR, "attribution_top200_LDPruned_PC_Plat_Sex_Resid_Top50k.csv"))
    au_map = attr_unadj.set_index("SNP").to_dict(orient="index")
    ar_map = attr_res.set_index("SNP").to_dict(orient="index")

    target_snps = [
        ("rs429358", "APOE (e4 defining)"),
        ("rs7412", "APOE (e2 defining)"),
        ("rs2075650", "TOMM40/APOE"),
        ("rs157580", "TOMM40"),
        ("rs6859", "NECTIN2 (19q13.32)"),
        ("rs8106922", "TOMM40"),
        ("rs439401", "APOE/APOC1 (Orig #6)"),
        ("rs744373", "BIN1 (Orig #1)"),
        ("rs242557", "MAPT (Orig #2)"),
        ("rs1045642", "ABCB1 (Orig #3)"),
        ("rs3747742", "TREML2 (Orig #4)"),
        ("rs2193147", "GRIN2B (Orig #5)"),
        ("rs3777215", "RHOBTB3 (Orig #7)"),
        ("rs17155969", "JAZF1 (Orig #8)"),
        ("rs6522821", "Intergenic (Orig #9)"),
        ("rs1013045", "CARMIL1 (Orig #10)"),
    ]
    apoe_audit_rows = []
    for snp, label in target_snps:
        idx_a = auto_snp_to_idx.get(snp, None)
        row = {
            "SNP": snp,
            "Annotation": label,
            "In_591k_RefArray": snp in ref_snps,
            "In_317k_AutoQC": idx_a is not None,
            "In_131k_LDPruned": snp in pruned_set,
            "In_Orig_Top50k": snp in orig_set,
            "In_LDPruned_CovRes_Top50k": snp in res50k_snps,
            "Chr": int(meta_chr[idx_a]) if idx_a is not None else -1,
            "Pos": int(meta_pos[idx_a]) if idx_a is not None else -1,
            "MAF": float(meta_auto["maf"].iloc[idx_a]) if idx_a is not None else np.nan,
            "GWAS_Beta_Adj": float(betas_all[idx_a]) if idx_a is not None else np.nan,
            "GWAS_P_Adj": float(pvals_all[idx_a]) if idx_a is not None else np.nan,
            "Attr_Rank_LDRes": int(ar_map[snp]["Rank"]) if snp in ar_map else None,
            "Attr_Stab_LDRes": float(ar_map[snp]["Stability_Freq"]) if snp in ar_map else None,
            "Attr_GxI_LDRes": float(ar_map[snp]["Mean_Grad_x_Input"]) if snp in ar_map else None,
        }
        apoe_audit_rows.append(row)
    df_apoe = pd.DataFrame(apoe_audit_rows)
    df_apoe.to_csv(os.path.join(OUT_DIR, "apoe_and_orig_table2_audit.csv"), index=False)
    print(df_apoe[["SNP", "Annotation", "In_591k_RefArray", "In_317k_AutoQC", "In_131k_LDPruned", "In_Orig_Top50k", "GWAS_P_Adj"]].to_string(index=False), flush=True)


    print("\n--- CHECK 2: Comparable Target-Label Budget Experiment (5 seeds x 10 draws) ---", flush=True)

    budget_rows = []
    protomix_rows = []
    uncert_rows = []
    train_val_rows = []
    proxy_strat_rows = []

    rs2075650_idx = auto_snp_to_idx["rs2075650"]
    rs2075650_geno = X_auto[:, rs2075650_idx]

    for seed in SEEDS:
        ts = time.time()
        tr_idx, va_idx, te_idx = m6.split_60_20_20(N, y, seed)
        y_tr, y_va, y_te = y[tr_idx], y[va_idx], y[te_idx]

        PC_tr, PC_va, PC_te = m6.fit_train_only_pca_gpu(X_pruned, tr_idx, va_idx, te_idx, n_pcs=10)
        Cfull_tr = np.column_stack([PC_tr, plat[tr_idx], sex[tr_idx]]).astype(np.float32)


        Xtr_D, Xva_D, Xte_D, _ = m6.residualize_and_select_topM_gpu(
            X_pruned, tr_idx, va_idx, te_idx, PC_tr, PC_va, PC_te, top_M=50000
        )


        enc_full = m6.train_snp_fefl_encoder(Xtr_D, seed, use_cl=True, use_mr=True, epochs=25)
        enc_noCL = m6.train_snp_fefl_encoder(Xtr_D, seed, use_cl=False, use_mr=True, epochs=25)
        enc_noMR = m6.train_snp_fefl_encoder(Xtr_D, seed, use_cl=True, use_mr=False, epochs=25)

        Ztr = m6.extract_embeddings(enc_full, Xtr_D)
        Zva = m6.extract_embeddings(enc_full, Xva_D)
        Zte = m6.extract_embeddings(enc_full, Xte_D)
        Ztr_n = Ztr / np.maximum(np.linalg.norm(Ztr, axis=1, keepdims=True), 1e-8)
        Zva_n = Zva / np.maximum(np.linalg.norm(Zva, axis=1, keepdims=True), 1e-8)
        Zte_n = Zte / np.maximum(np.linalg.norm(Zte, axis=1, keepdims=True), 1e-8)


        idx0 = np.where(y_tr == 0)[0]
        idx1 = np.where(y_tr == 1)[0]
        for K_val in (5, 10):
            rng = np.random.default_rng(seed * 100 + K_val)
            p0_nomix, p1_nomix, probs_nomix, aucs_nomix = [], [], [], []
            p0_mix, p1_mix, probs_mix, aucs_mix = [], [], [], []
            for ep in range(200):
                s0 = rng.choice(idx0, size=K_val, replace=False)
                s1 = rng.choice(idx1, size=K_val, replace=False)
                e0, e1 = Ztr_n[s0], Ztr_n[s1]


                pr0_nm = e0.mean(axis=0)
                pr1_nm = e1.mean(axis=0)
                p0_nomix.append(pr0_nm)
                p1_nomix.append(pr1_nm)
                logits_nm = (np.sum((Zte_n - pr0_nm)**2, axis=1) - np.sum((Zte_n - pr1_nm)**2, axis=1)) * 5.0
                pb_nm = 1.0 / (1.0 + np.exp(-np.clip(logits_nm, -30, 30)))
                probs_nomix.append(pb_nm)
                aucs_nomix.append(roc_auc_score(y_te, pb_nm))


                a0 = rng.beta(0.4, 0.4, size=(K_val, 1))
                a1 = rng.beta(0.4, 0.4, size=(K_val, 1))
                e0_m = a0 * e0 + (1.0 - a0) * e0[rng.permutation(K_val)]
                e1_m = a1 * e1 + (1.0 - a1) * e1[rng.permutation(K_val)]
                pr0_m = np.vstack([e0, e0_m]).mean(axis=0)
                pr1_m = np.vstack([e1, e1_m]).mean(axis=0)
                p0_mix.append(pr0_m)
                p1_mix.append(pr1_m)
                logits_m = (np.sum((Zte_n - pr0_m)**2, axis=1) - np.sum((Zte_n - pr1_m)**2, axis=1)) * 5.0
                pb_m = 1.0 / (1.0 + np.exp(-np.clip(logits_m, -30, 30)))
                probs_mix.append(pb_m)
                aucs_mix.append(roc_auc_score(y_te, pb_m))

            p0_nomix, p1_nomix = np.array(p0_nomix), np.array(p1_nomix)
            p0_mix, p1_mix = np.array(p0_mix), np.array(p1_mix)
            probs_nomix, probs_mix = np.array(probs_nomix), np.array(probs_mix)
            aucs_nomix, aucs_mix = np.array(aucs_nomix), np.array(aucs_mix)


            tr_var_nm = float(0.5 * (np.var(p0_nomix, axis=0).sum() + np.var(p1_nomix, axis=0).sum()))
            tr_var_m  = float(0.5 * (np.var(p0_mix, axis=0).sum() + np.var(p1_mix, axis=0).sum()))
            mean_diff_l2 = float(0.5 * (np.linalg.norm(p0_mix.mean(0) - p0_nomix.mean(0)) + np.linalg.norm(p1_mix.mean(0) - p1_nomix.mean(0))))
            pred_sd_nm = float(np.mean(np.std(probs_nomix, axis=0)))
            pred_sd_m  = float(np.mean(np.std(probs_mix, axis=0)))

            protomix_rows.append({
                "Seed": seed, "K": K_val,
                "Proto_TraceVar_NoMix": tr_var_nm, "Proto_TraceVar_Mix": tr_var_m,
                "Proto_TraceVar_Ratio": tr_var_m / max(tr_var_nm, 1e-12),
                "Proto_MeanDiff_L2": mean_diff_l2,
                "PredProb_SD_NoMix": pred_sd_nm, "PredProb_SD_Mix": pred_sd_m,
                "Episodic_AUC_Mean_NoMix": float(aucs_nomix.mean()),
                "Episodic_AUC_Mean_Mix": float(aucs_mix.mean()),
                "Episodic_AUC_SD_NoMix": float(aucs_nomix.std(ddof=1)),
                "Episodic_AUC_SD_Mix": float(aucs_mix.std(ddof=1)),
                "Paired_Delta_AUC_Mix_minus_NoMix": float((aucs_mix - aucs_nomix).mean()),
            })


        for vname, enc_v, use_mix in [
            ("Full SNP-FEFL (K=5)", enc_full, True),
            ("w/o Mixup", enc_full, False),
            ("w/o CL (MR only)", enc_noCL, True),
            ("w/o MR (CL only)", enc_noMR, True),
        ]:
            Zv_tr = m6.extract_embeddings(enc_v, Xtr_D)
            Zv_va = m6.extract_embeddings(enc_v, Xva_D)
            Zv_te = m6.extract_embeddings(enc_v, Xte_D)
            Zv_trn = Zv_tr / np.maximum(np.linalg.norm(Zv_tr, axis=1, keepdims=True), 1e-8)
            Zv_van = Zv_va / np.maximum(np.linalg.norm(Zv_va, axis=1, keepdims=True), 1e-8)
            Zv_ten = Zv_te / np.maximum(np.linalg.norm(Zv_te, axis=1, keepdims=True), 1e-8)


            rng_u = np.random.default_rng(seed + 5000)
            ep_aucs_tr, ep_aucs_va, ep_aucs_te = [], [], []
            for ep in range(200):
                s0 = rng_u.choice(idx0, size=5, replace=False)
                s1 = rng_u.choice(idx1, size=5, replace=False)
                e0, e1 = Zv_trn[s0], Zv_trn[s1]
                if use_mix:
                    a0 = rng_u.beta(0.4, 0.4, size=(5, 1))
                    a1 = rng_u.beta(0.4, 0.4, size=(5, 1))
                    p0 = np.vstack([e0, a0 * e0 + (1 - a0) * e0[rng_u.permutation(5)]]).mean(0)
                    p1 = np.vstack([e1, a1 * e1 + (1 - a1) * e1[rng_u.permutation(5)]]).mean(0)
                else:
                    p0, p1 = e0.mean(0), e1.mean(0)

                rem = np.setdiff1d(np.arange(len(y_tr)), np.concatenate([s0, s1]))
                for Zq, yq, bucket in [(Zv_trn[rem], y_tr[rem], ep_aucs_tr),
                                       (Zv_van, y_va, ep_aucs_va),
                                       (Zv_ten, y_te, ep_aucs_te)]:
                    lo = (np.sum((Zq - p0)**2, axis=1) - np.sum((Zq - p1)**2, axis=1)) * 5.0
                    bucket.append(roc_auc_score(yq, 1.0 / (1.0 + np.exp(-np.clip(lo, -30, 30)))))

            uncert_rows.append({
                "Seed": seed, "Variant": vname,
                "Test_AUC_Mean": float(np.mean(ep_aucs_te)),
                "Within_Split_Episodic_SD": float(np.std(ep_aucs_te, ddof=1)),
                "Train_AUC_Mean": float(np.mean(ep_aucs_tr)),
                "Val_AUC_Mean": float(np.mean(ep_aucs_va)),
                "Train_minus_Val_Gap": float(np.mean(ep_aucs_tr) - np.mean(ep_aucs_va)),
            })


        enc_ft = m6.finetune_snp_fefl_episodic(enc_full, Xtr_D, y_tr, Xva_D, y_va, K=5, Q=20, episodes=100, use_mixup=True, seed=seed)
        m_ft_tr, _ = m6.full_train_prototype_eval(m6.extract_embeddings(enc_ft, Xtr_D), y_tr, m6.extract_embeddings(enc_ft, Xtr_D), y_tr)
        m_ft_va, _ = m6.full_train_prototype_eval(m6.extract_embeddings(enc_ft, Xtr_D), y_tr, m6.extract_embeddings(enc_ft, Xva_D), y_va)
        m_ft_te, _ = m6.full_train_prototype_eval(m6.extract_embeddings(enc_ft, Xtr_D), y_tr, m6.extract_embeddings(enc_ft, Xte_D), y_te)
        train_val_rows.append({
            "Seed": seed, "Model": "SNP-FEFL-FT (End-to-End Fine-Tuned)",
            "Train_AUC": m_ft_tr["AUC"], "Val_AUC": m_ft_va["AUC"], "Test_AUC": m_ft_te["AUC"],
            "Train_minus_Val_Gap": m_ft_tr["AUC"] - m_ft_va["AUC"],
        })


        rng_b = np.random.default_rng(seed + 9000)
        for K_shot in (5, 10, 20, 50):

            for draw in range(10):
                s0 = rng_b.choice(idx0, size=K_shot, replace=False)
                s1 = rng_b.choice(idx1, size=K_shot, replace=False)
                sub_loc = np.concatenate([s0, s1])
                sub_abs = tr_idx[sub_loc]
                y_sub = y_tr[sub_loc]


                e0, e1 = Ztr_n[s0], Ztr_n[s1]
                a0 = rng_b.beta(0.4, 0.4, size=(K_shot, 1))
                a1 = rng_b.beta(0.4, 0.4, size=(K_shot, 1))
                p0 = np.vstack([e0, a0 * e0 + (1 - a0) * e0[rng_b.permutation(K_shot)]]).mean(0)
                p1 = np.vstack([e1, a1 * e1 + (1 - a1) * e1[rng_b.permutation(K_shot)]]).mean(0)
                lo = (np.sum((Zte_n - p0)**2, axis=1) - np.sum((Zte_n - p1)**2, axis=1)) * 5.0
                pte_fefl = 1.0 / (1.0 + np.exp(-np.clip(lo, -30, 30)))


                _, pte_en = m6.run_elasticnet(Xtr_D[sub_loc], y_sub, Xva_D, y_va, Xte_D, seed + draw)


                rf = RandomForestClassifier(n_estimators=100, max_depth=6, min_samples_leaf=2, max_features="sqrt", n_jobs=-1, random_state=seed + draw)
                rf.fit(Xtr_D[sub_loc], y_sub)
                pte_rf = rf.predict_proba(Xte_D)[:, 1]


                if len(sub_loc) >= 20:
                    C_sub = PC_tr[sub_loc, :min(4, len(sub_loc)//5)]
                else:
                    C_sub = np.zeros((len(sub_loc), 1), dtype=np.float32)
                pte_prs = fast_gwas_prs_on_subset(X_auto, sub_abs, y_sub, C_sub, va_idx, y_va, te_idx, meta_chr, meta_pos)

                for mname, pte_ in [
                    ("SNP-FEFL (Frozen + 688 Unlabeled)", pte_fefl),
                    ("ElasticNet (2K Labels Only)", pte_en),
                    ("Random Forest (2K Labels Only)", pte_rf),
                    ("LD-Aware C+T PRS (2K Labels Only)", pte_prs),
                ]:
                    budget_rows.append({
                        "Seed": seed, "Draw": draw, "K_per_class": K_shot, "Total_Labels_2K": 2 * K_shot,
                        "Model": mname, **m6.compute_metrics(y_te, pte_)
                    })


        _, pte_en_full = m6.run_elasticnet(Xtr_D, y_tr, Xva_D, y_va, Xte_D, seed)
        rf_full = RandomForestClassifier(n_estimators=200, max_depth=8, min_samples_leaf=5, max_features="sqrt", n_jobs=-1, random_state=seed).fit(Xtr_D, y_tr)
        pte_rf_full = rf_full.predict_proba(Xte_D)[:, 1]
        _, pte_fefl_full = m6.full_train_prototype_eval(Ztr, y_tr, Zte, y_te)
        cl_f, b_f, p_f = m6.train_gwas_ld_clump_gpu(X_auto, meta_chr, meta_pos, tr_idx, y_tr, Cfull_tr)
        _, pte_prs_full, _, _ = m6.run_ct_prs(X_auto, tr_idx, va_idx, te_idx, y_tr, y_va, cl_f, b_f, p_f)

        for mname, pte_ in [
            ("SNP-FEFL (Frozen + 688 Unlabeled)", pte_fefl_full),
            ("ElasticNet (2K Labels Only)", pte_en_full),
            ("Random Forest (2K Labels Only)", pte_rf_full),
            ("LD-Aware C+T PRS (2K Labels Only)", pte_prs_full),
        ]:
            budget_rows.append({
                "Seed": seed, "Draw": 0, "K_per_class": 344, "Total_Labels_2K": len(tr_idx),
                "Model": mname, **m6.compute_metrics(y_te, pte_)
            })


        g_te = rs2075650_geno[te_idx]
        for grp_name, mask_g in [("rs2075650_Carrier (G>=1)", g_te >= 1), ("rs2075650_NonCarrier (G==0)", g_te == 0)]:
            if len(np.unique(y_te[mask_g])) == 2:
                proxy_strat_rows.append({
                    "Seed": seed, "Subgroup": grp_name, "n_test_sub": int(mask_g.sum()),
                    "AD_rate_sub": float(y_te[mask_g].mean()),
                    "SNP_FEFL_Full_AUC": float(roc_auc_score(y_te[mask_g], pte_fefl_full[mask_g])),
                    "CT_PRS_AUC": float(roc_auc_score(y_te[mask_g], pte_prs_full[mask_g])),
                    "ElasticNet_AUC": float(roc_auc_score(y_te[mask_g], pte_en_full[mask_g])),
                })

        print(f"  [Seed {seed}] completed Reviewer #3 checks in {time.time()-ts:.1f}s", flush=True)


    df_bud = pd.DataFrame(budget_rows)
    df_bud.to_csv(os.path.join(OUT_DIR, "equal_label_budget_per_draw.csv"), index=False)

    bud_sum = []
    for (tot, mod), grp in df_bud.groupby(["Total_Labels_2K", "Model"], sort=False):
        seed_means = grp.groupby("Seed")["AUC"].mean()
        within_sds = grp.groupby("Seed")["AUC"].std(ddof=1).fillna(0.0)
        bud_sum.append({
            "Total_Labels_2K": int(tot),
            "K_per_class": int(grp["K_per_class"].iloc[0]),
            "Model": mod,
            "AUC_mean": float(seed_means.mean()),
            "Between_Seed_SD": float(seed_means.std(ddof=1)),
            "Within_Split_Draw_SD": float(within_sds.mean()),
            "ACC_mean": float(grp.groupby("Seed")["ACC"].mean().mean()),
            "F1_mean": float(grp.groupby("Seed")["F1"].mean().mean()),
        })
    df_bud_sum = pd.DataFrame(bud_sum)
    df_bud_sum.to_csv(os.path.join(OUT_DIR, "equal_label_budget_summary.csv"), index=False)

    df_pm = pd.DataFrame(protomix_rows)
    df_pm.to_csv(os.path.join(OUT_DIR, "protomix_variance_audit_per_seed.csv"), index=False)
    pm_sum = df_pm.groupby("K").mean(numeric_only=True).reset_index()
    pm_sum.to_csv(os.path.join(OUT_DIR, "protomix_variance_audit_summary.csv"), index=False)

    df_un = pd.DataFrame(uncert_rows)
    df_un.to_csv(os.path.join(OUT_DIR, "uncertainty_and_overfitting_per_seed.csv"), index=False)


    piv = df_un.pivot(index="Seed", columns="Variant", values="Test_AUC_Mean")
    paired_rows = []
    for var in ["w/o Mixup", "w/o CL (MR only)", "w/o MR (CL only)"]:
        diffs = piv["Full SNP-FEFL (K=5)"] - piv[var]
        mu = float(diffs.mean())
        sd = float(diffs.std(ddof=1))
        ci = float(stats.t.ppf(0.975, df=len(diffs) - 1) * sd / np.sqrt(len(diffs)))
        tstat, pval = stats.ttest_rel(piv["Full SNP-FEFL (K=5)"], piv[var])
        paired_rows.append({
            "Comparison": f"Full SNP-FEFL minus {var}",
            "Delta_AUC_Mean": mu, "Delta_AUC_SD": sd,
            "CI95_Low": mu - ci, "CI95_High": mu + ci,
            "Paired_t": float(tstat), "Paired_p": float(pval),
        })
    pd.DataFrame(paired_rows).to_csv(os.path.join(OUT_DIR, "paired_ablation_delta_auc.csv"), index=False)


    un_sum = []
    for var, grp in df_un.groupby("Variant", sort=False):
        un_sum.append({
            "Variant": var,
            "Test_AUC_Mean": float(grp["Test_AUC_Mean"].mean()),
            "Between_Split_Participant_SD": float(grp["Test_AUC_Mean"].std(ddof=1)),
            "Within_Split_Episodic_SD": float(grp["Within_Split_Episodic_SD"].mean()),
            "Train_AUC_Mean": float(grp["Train_AUC_Mean"].mean()),
            "Val_AUC_Mean": float(grp["Val_AUC_Mean"].mean()),
            "Train_minus_Val_Gap": float(grp["Train_minus_Val_Gap"].mean()),
        })
    pd.DataFrame(un_sum).to_csv(os.path.join(OUT_DIR, "uncertainty_decomposition_summary.csv"), index=False)

    df_tv = pd.DataFrame(train_val_rows)
    df_tv.to_csv(os.path.join(OUT_DIR, "finetune_train_val_gap.csv"), index=False)

    df_px = pd.DataFrame(proxy_strat_rows)
    df_px.to_csv(os.path.join(OUT_DIR, "rs2075650_proxy_stratification_per_seed.csv"), index=False)
    px_sum = df_px.groupby("Subgroup").agg(["mean", "std"]).reset_index()
    px_sum.columns = ["_".join([c for c in col if c]).rstrip("_") for col in px_sum.columns.values]
    px_sum.to_csv(os.path.join(OUT_DIR, "rs2075650_proxy_stratification_summary.csv"), index=False)

    print(f"\n=== ALL REVIEWER #3 REAL CHECKS COMPLETED in {(time.time()-t0)/60:.2f} min ===", flush=True)


if __name__ == "__main__":
    main()
