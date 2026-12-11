import argparse
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
import config

VALID = {"A", "C", "G", "T"}

DTYPE = {
    "Sample ID": "string",
    "SNP Name": "string",
    "Allele1 - Top": "string",
    "Allele2 - Top": "string",
    "Allele1 - AB": "string",
    "Allele2 - AB": "string",
    "Chr": "string",
    "Position": "Int64",
    "SNP": "string",
}

USECOLS = ["SNP Name", "Chr", "Position", "Allele1 - Top", "Allele2 - Top"]


def iter_files(data_dir: Path):
    files = sorted([
        p for p in data_dir.iterdir()
        if p.is_file() and p.suffix.lower() in [".csv", ".xlsx", ".xls"]
    ])
    if not files:
        raise FileNotFoundError(f"No csv/xlsx/xls files found in {data_dir.resolve()}")
    return files


def read_file(fp: Path) -> pd.DataFrame:
    if fp.suffix.lower() == ".csv":
        df = pd.read_csv(fp, usecols=USECOLS, dtype=DTYPE, low_memory=False)
    else:
        df = pd.read_excel(fp, usecols=USECOLS, dtype=DTYPE)
    df["Allele1 - Top"] = df["Allele1 - Top"].str.strip().str.upper()
    df["Allele2 - Top"] = df["Allele2 - Top"].str.strip().str.upper()
    return df


def pass1_count_alleles(files):
    counts = defaultdict(lambda: defaultdict(int))
    for fp in files:
        df = read_file(fp)
        a1 = df[["SNP Name", "Allele1 - Top"]].rename(columns={"Allele1 - Top": "allele"})
        a2 = df[["SNP Name", "Allele2 - Top"]].rename(columns={"Allele2 - Top": "allele"})
        long = pd.concat([a1, a2], ignore_index=True)
        long = long[long["allele"].isin(list(VALID))]
        grp = long.groupby(["SNP Name", "allele"]).size()
        for (snp, allele), n in grp.items():
            counts[str(snp)][str(allele)] += int(n)
    return counts


def choose_minor_allele(counts):
    minor = {}
    for snp, adict in counts.items():
        present = {a: c for a, c in adict.items() if c > 0}
        if not present:
            minor[snp] = None
            continue
        m = min(present.values())
        cands = sorted([a for a, c in present.items() if c == m])
        minor[snp] = cands[0]
    return minor


def pass2_encode_and_write(files, minor_map, out_dir: Path):
    for fp in files:
        df = read_file(fp)
        minors = df["SNP Name"].map(lambda x: minor_map.get(str(x), None))
        a1 = df["Allele1 - Top"]
        a2 = df["Allele2 - Top"]
        dose = (a1.eq(minors) & a1.isin(list(VALID))).astype("Int64") + \
               (a2.eq(minors) & a2.isin(list(VALID))).astype("Int64")
        dose = dose.where(minors.notna(), pd.NA)

        out = pd.DataFrame({
            "SNP": df["SNP Name"].astype("string"),
            "Chr": df["Chr"].astype("string"),
            "Position": df["Position"].astype("Int64"),
            "Genotype": dose.astype("Int64"),
        }).sort_values(["Chr", "Position"], kind="mergesort")

        out.to_csv(out_dir / f"{fp.stem}.csv", index=False)


def main():
    parser = argparse.ArgumentParser(
        description="Encode raw Illumina FinalReport files to additive 0/1/2 per-sample CSVs."
    )
    parser.add_argument("--data_dir", type=Path, default=config.RAW_ILLUMINA_DIR)
    parser.add_argument("--out_dir", type=Path, default=config.SAMPLE_DIR)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    files = iter_files(args.data_dir)

    print(f"Found {len(files)} sample files.")
    print("Pass 1/2: counting alleles to determine minor allele per SNP...")
    counts = pass1_count_alleles(files)
    minor_map = choose_minor_allele(counts)

    minor_df = pd.DataFrame({
        "SNP": list(minor_map.keys()),
        "minor_allele": [minor_map[k] for k in minor_map.keys()],
    })
    minor_df.to_csv(args.out_dir / "minor_allele_map.csv", index=False)

    print("Pass 2/2: encoding and writing per-sample CSV files...")
    pass2_encode_and_write(files, minor_map, args.out_dir)
    print(f"Done. Output written to: {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()
