#!/usr/bin/env python3
"""
Harmonize MGnify SSU tables to Genus level, apply depth QC & per-study balancing,
and export Relative Abundance and CLR-transformed matrices for corridor analysis
"""

import os
import re
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(BASE_DIR, "raw_tables")
PROC_DIR = os.path.join(BASE_DIR, "processed")
os.makedirs(PROC_DIR, exist_ok=True)

MIN_ASSIGNED_READS = 1500      # Drop low-depth runs
MAX_SAMPLES_PER_STUDY = 35     # Cap samples per study to avoid single-BioProject dominance
MIN_PREVALENCE_FRAC = 0.02     # Keep genus if present in >= 2% of all samples...
MIN_BIOME_MEAN_REL = 0.0005    # ...OR >= 0.05% mean relative abundance in at least one biome
RANDOM_SEED = 42

BAD_TAXA_PATTERN = re.compile(
    r"(uncultured|unclassified|ambiguous|metagenome|unknown|incertae_sedis|chloroplast|mitochondria)",
    re.IGNORECASE,
)


def extract_clean_genus(lineage: str):
    """Parse MGnify SILVA lineage into 'Phylum|Genus', returning None for contaminants/unassigned."""
    if not isinstance(lineage, str):
        return None
    if not (lineage.startswith("sk__Bacteria") or lineage.startswith("sk__Archaea")):
        return None
    if BAD_TAXA_PATTERN.search(lineage):
        return None

    parts = {p.split("__", 1)[0].strip(): p.split("__", 1)[1].strip()
             for p in lineage.split(";") if "__" in p}

    phylum = parts.get("p", "")
    genus = parts.get("g", "")
    if not genus or not phylum:
        return None
    return f"{phylum}|{genus}"


def shannon_entropy(counts: np.ndarray) -> float:
    total = counts.sum()
    if total <= 0:
        return 0.0
    p = counts[counts > 0] / total
    return float(-np.sum(p * np.log(p)))


def clr_transform(count_df: pd.DataFrame, pseudo_prop: float = 1e-5) -> pd.DataFrame:
    """Library-size invariant CLR using a fixed proportion-space pseudocount."""
    rel = count_df.div(count_df.sum(axis=1), axis=0).values.astype(np.float64)
    rel_adj = rel + pseudo_prop
    rel_adj = rel_adj / rel_adj.sum(axis=1, keepdims=True)
    log_rel = np.log(rel_adj)
    clr = log_rel - log_rel.mean(axis=1, keepdims=True)
    return pd.DataFrame(clr, index=count_df.index, columns=count_df.columns)


def main():
    manifest = pd.read_csv(os.path.join(RAW_DIR, "study_manifest.tsv"), sep="\t")
    rng = np.random.default_rng(RANDOM_SEED)

    study_tables = []
    meta_rows = []

    print("[1/4] Parsing & aggregating each study to clean Phylum|Genus counts...")
    for _, row in manifest.iterrows():
        biome = row["biome"]
        study_id = row["study_id"]
        path = os.path.join(BASE_DIR, row["file_path"].replace("\\", os.sep))
        if not os.path.exists(path):
            continue

        df = pd.read_csv(path, sep="\t")
        tax_col = df.columns[0]
        run_cols = [c for c in df.columns[1:] if pd.api.types.is_numeric_dtype(df[c])]
        if not run_cols:
            continue

        df["clean_genus"] = df[tax_col].apply(extract_clean_genus)
        df = df.dropna(subset=["clean_genus"])

        # Collapse multiple species/strains to Phylum|Genus
        genus_df = df.groupby("clean_genus")[run_cols].sum()

        # Prefix sample IDs with study_id to guarantee global uniqueness
        genus_df.columns = [f"{study_id}__{c}" for c in genus_df.columns]

        # Transpose to Samples x Genera
        sample_df = genus_df.T

        # Depth QC filter
        lib_sizes = sample_df.sum(axis=1)
        sample_df = sample_df[lib_sizes >= MIN_ASSIGNED_READS]
        if len(sample_df) < 5:
            print(f"  [-] Skipped {study_id} ({biome}): only {len(sample_df)} runs passed >= {MIN_ASSIGNED_READS} reads")
            continue
        if sample_df.empty:
            print(f"  [-] Skipped {study_id} ({biome}): 0 runs passed >= {MIN_ASSIGNED_READS} reads")
            continue

        # Cap samples per study for balanced biome representation
        if len(sample_df) > MAX_SAMPLES_PER_STUDY:
            chosen = rng.choice(sample_df.index.values, size=MAX_SAMPLES_PER_STUDY, replace=False)
            sample_df = sample_df.loc[sorted(chosen)]

        study_tables.append(sample_df)

        for sid in sample_df.index:
            counts = sample_df.loc[sid].values
            meta_rows.append({
                "sample_id": sid,
                "run_id": sid.split("__", 1)[1],
                "study_id": study_id,
                "biome": biome,
                "assigned_reads": int(counts.sum()),
                "observed_genera": int((counts > 0).sum()),
                "shannon_H": round(shannon_entropy(counts), 4),
            })

        print(f"  [+] {biome:18s} | {study_id} | kept {len(sample_df):2d} samples")

    print("\n[2/4] Merging all studies into a unified Samples x Genera matrix...")
    full_counts = pd.concat(study_tables, axis=0, sort=False).fillna(0.0)
    meta_df = pd.DataFrame(meta_rows).set_index("sample_id").loc[full_counts.index]

    print(f"      Merged raw dimensions: {full_counts.shape[0]} samples x {full_counts.shape[1]} genera")

    print("[3/4] Applying prevalence & biome-level abundance filtering...")
    rel_raw = full_counts.div(full_counts.sum(axis=1), axis=0)
    overall_prev = (full_counts > 0).mean(axis=0)
    biome_max_mean_rel = rel_raw.groupby(meta_df["biome"]).mean().max(axis=0)

    keep_genera = (overall_prev >= MIN_PREVALENCE_FRAC) | (biome_max_mean_rel >= MIN_BIOME_MEAN_REL)
    counts_filt = full_counts.loc[:, keep_genera]
    rel_filt = counts_filt.div(counts_filt.sum(axis=1), axis=0)
    clr_filt = clr_transform(counts_filt)

    print(f"      Filtered dimensions:   {counts_filt.shape[0]} samples x {counts_filt.shape[1]} genera")

    print("[4/4] Saving processed datasets to ./processed/ ...")
    meta_df.index.name = "sample_id"
    meta_df.reset_index().to_csv(os.path.join(PROC_DIR, "sample_metadata.tsv"), sep="\t", index=False)
    counts_filt.astype(int).to_csv(os.path.join(PROC_DIR, "genus_counts.tsv"), sep="\t")
    rel_filt.round(6).to_csv(os.path.join(PROC_DIR, "genus_rel_abundance.tsv"), sep="\t")
    clr_filt.round(5).to_csv(os.path.join(PROC_DIR, "genus_clr.tsv"), sep="\t")

    print("\n=== Final Sample & Study Counts by Biome ===")
    summary = meta_df.groupby("biome").agg(
        n_studies=("study_id", "nunique"),
        n_samples=("run_id", "count"),
        median_reads=("assigned_reads", "median"),
        median_genera=("observed_genera", "median"),
        mean_shannon=("shannon_H", "mean"),
    ).round(2)
    print(summary)


if __name__ == "__main__":
    main()