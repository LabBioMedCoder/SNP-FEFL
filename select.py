import os
import argparse
import numpy as np

def chi2_stat_2xg(counts_2xg: np.ndarray) -> np.ndarray:

    obs = counts_2xg.astype(np.float64)
    row_sum = obs.sum(axis=2)
    col_sum = obs.sum(axis=1)
    total   = obs.sum(axis=(1,2))


    expected = (row_sum[:, :, None] * col_sum[:, None, :]) / np.maximum(total[:, None, None], 1.0)


    mask = expected > 0
    chi2 = np.zeros(obs.shape[0], dtype=np.float64)
    chi2[mask.any(axis=(1,2))] = ((obs - expected) ** 2 / np.where(mask, expected, 1.0)).sum(axis=(1,2))
    return chi2

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_dir", required=True, help="prepared dir with X_int8.dat, y.npy, train_idx.npy, selected_snp_ids.npy, mean/std")
    ap.add_argument("--out_dir", required=True, help="output prepared dir after chi2 selection")
    ap.add_argument("--topm", type=int, default=10000, help="number of SNPs to keep after chi2 ranking")
    ap.add_argument("--include_missing", action="store_true", help="treat missing (-1) as another genotype bin")
    ap.add_argument("--chunk_k", type=int, default=2000, help="process SNPs in chunks to save RAM")
    args = ap.parse_args()

    in_dir = args.in_dir
    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)


    y = np.load(os.path.join(in_dir, "y.npy")).astype(np.int64)
    train_idx = np.load(os.path.join(in_dir, "train_idx.npy")).astype(np.int64)
    snp_ids = np.load(os.path.join(in_dir, "selected_snp_ids.npy"), allow_pickle=True)
    mean = np.load(os.path.join(in_dir, "mean.npy"))
    std  = np.load(os.path.join(in_dir, "std.npy"))

    X_path = os.path.join(in_dir, "X_int8.dat")
    N = y.shape[0]
    K = snp_ids.shape[0]

    X = np.memmap(X_path, mode="r", dtype=np.int8, shape=(N, K))

    y_tr = y[train_idx]
    X_tr = X[train_idx]


    if args.include_missing:

        G = 4
    else:
        G = 3

    chi2_all = np.zeros(K, dtype=np.float64)


    for s in range(0, K, args.chunk_k):
        e = min(K, s + args.chunk_k)
        chunk = X_tr[:, s:e]

        if args.include_missing:

            g = chunk.astype(np.int16)
            g[g < 0] = 3
            g = np.clip(g, 0, 3).astype(np.int64)
        else:

            g = chunk.astype(np.int64)

        kchunk = e - s
        counts = np.zeros((kchunk, 2, G), dtype=np.int64)


        for c in (0, 1):
            idx_c = (y_tr == c)
            gc = g[idx_c]

            if args.include_missing:

                for j in range(kchunk):
                    counts[j, c, :] = np.bincount(gc[:, j], minlength=G)
            else:

                for j in range(kchunk):
                    col = gc[:, j]
                    col = col[col >= 0]
                    counts[j, c, :] = np.bincount(col, minlength=G)

        chi2_all[s:e] = chi2_stat_2xg(counts)

        if (s // args.chunk_k) % 10 == 0:
            print(f"[CHI2] processed {e}/{K}")


    topm = min(args.topm, K)
    keep_idx = np.argsort(-chi2_all)[:topm]
    keep_idx.sort()


    np.save(os.path.join(out_dir, "selected_snp_ids.npy"), snp_ids[keep_idx])
    np.save(os.path.join(out_dir, "chi2_stat.npy"), chi2_all[keep_idx])
    np.save(os.path.join(out_dir, "keep_col_idx.npy"), keep_idx)


    X_out_path = os.path.join(out_dir, "X_int8.dat")
    X_out = np.memmap(X_out_path, mode="w+", dtype=np.int8, shape=(N, topm))
    X_out[:] = X[:, keep_idx]
    X_out.flush()


    Xtr_sel = X_tr[:, keep_idx].astype(np.float32)

    Xtr_sel[Xtr_sel < 0] = np.nan
    m = np.nanmean(Xtr_sel, axis=0)
    sdev = np.nanstd(Xtr_sel, axis=0)
    sdev[sdev < 1e-6] = 1.0

    np.save(os.path.join(out_dir, "mean.npy"), m.astype(np.float32))
    np.save(os.path.join(out_dir, "std.npy"), sdev.astype(np.float32))


    np.save(os.path.join(out_dir, "y.npy"), y)
    for name in ("train_idx.npy", "val_idx.npy", "test_idx.npy"):
        src = os.path.join(in_dir, name)
        if os.path.exists(src):
            arr = np.load(src)
            np.save(os.path.join(out_dir, name), arr)

    print(f"[DONE] wrote {topm} SNPs to {out_dir}")

if __name__ == "__main__":
    main()
