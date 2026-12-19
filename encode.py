import argparse
from collections import defaultdict
from pathlib import Path
import sys

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import config

VALID_ALLELES = ("A", "C", "G", "T")

DTYPE_MAP = {
    "Sample ID": "string",
    "Name": "string",
    "Allele1": "string",
    "Allele2": "string",
    "Chr": "string",
    "Position": "Int64",
}

REQUIRED_COLS = ["Name", "Chr", "Position", "Allele1", "Allele2"]


def iter_raw_files(data_dir: Path):
    files = sorted(
        [
            p
            for p in data_dir.iterdir()
            if p.is_file()
            and p.suffix.lower() in (".csv", ".xlsx", ".xls")
            and p.name != "minor_allele_map.csv"
        ]
    )
    if not files:
        raise FileNotFoundError(f"No raw genotype csv/xlsx/xls files found in {data_dir}")
    return files


def read_illumina_report(fp: Path) -> pd.DataFrame:
    if fp.suffix.lower() == ".csv":
        df = pd.read_csv(fp, usecols=REQUIRED_COLS, dtype=DTYPE_MAP, low_memory=False)
    else:
        df = pd.read_excel(fp, usecols=REQUIRED_COLS, dtype=DTYPE_MAP)
    df["Allele1"] = df["Allele1"].str.strip().str.upper()
    df["Allele2"] = df["Allele2"].str.strip().str.upper()
    return df


def count_cohort_alleles(files):
    counts = defaultdict(lambda: defaultdict(int))
    for fp in files:
        df = read_illumina_report(fp)
        a1 = df[["Name", "Allele1"]].rename(columns={"Allele1": "allele"})
        a2 = df[["Name", "Allele2"]].rename(columns={"Allele2": "allele"})
        long_df = pd.concat([a1, a2], ignore_index=True)
        long_df = long_df[long_df["allele"].isin(VALID_ALLELES)]
        grouped = long_df.groupby(["Name", "allele"]).size()
        for (snp, allele), n_obs in grouped.items():
            counts[str(snp)][str(allele)] += int(n_obs)
    return counts


def resolve_minor_alleles(counts):
    minor = {}
    for snp, adict in counts.items():
        present = {a: c for a, c in adict.items() if c > 0}
        if not present:
            minor[snp] = None
            continue
        min_count = min(present.values())
        candidates = sorted([a for a, c in present.items() if c == min_count])
        minor[snp] = candidates[0]
    return minor


def encode_samples_to_csv(files, minor_map, out_dir: Path) -> None:
    for fp in files:
        df = read_illumina_report(fp)
        minors = df["Name"].map(lambda x: minor_map.get(str(x), None))
        a1 = df["Allele1"]
        a2 = df["Allele2"]
        valid_both = a1.isin(VALID_ALLELES) & a2.isin(VALID_ALLELES) & minors.notna()
        dose = (a1.eq(minors)).astype("Int64") + (a2.eq(minors)).astype("Int64")
        dose = dose.where(valid_both, pd.NA)

        out = pd.DataFrame(
            {
                "SNP": df["Name"].astype("string"),
                "Chr": df["Chr"].astype("string"),
                "Position": df["Position"].astype("Int64"),
                "Genotype": dose.astype("Int64"),
            }
        ).sort_values(["Chr", "Position"], kind="mergesort")

        out.to_csv(out_dir / f"{fp.stem}.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=" 0/1/2 dosage CSVs.")
    parser.add_argument("--data_dir", type=Path, default=config.RAW_ILLUMINA_DIR)
    parser.add_argument("--out_dir", type=Path, default=config.SAMPLE_DIR)
    parser.add_argument("--minor_map_out", type=Path, default=None)
    args = parser.parse_args()

    config.ensure_dirs(args.out_dir)
    files = iter_raw_files(args.data_dir)
    counts = count_cohort_alleles(files)
    minor_map = resolve_minor_alleles(counts)

    map_path = args.minor_map_out if args.minor_map_out is not None else (args.out_dir.parent / ".csv")
    config.ensure_dirs(map_path.parent)
    pd.DataFrame(
        {
            "SNP": list(minor_map.keys()),
            "minor_allele": [minor_map[k] for k in minor_map.keys()],
        }
    ).to_csv(map_path, index=False)

    encode_samples_to_csv(files, minor_map, args.out_dir)
    print(f"Encoded {len(files)} sample files into {args.out_dir}")


if __name__ == "__main__":
    main()
