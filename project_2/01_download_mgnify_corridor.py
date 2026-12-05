#!/usr/bin/env python3
"""
Download and pre-audit lightweight MGnify v5.0 SSU taxonomic abundance tables (.tsv)
for the 4-biome ecological corridor:
Human Gut <-> Wastewater <-> Freshwater <-> Agricultural Soil

Guarantees every saved study:
  - Uses MGnify Pipeline v5.0 + amplicon sequencing
  - Is not a multi-biome / off-target study (checked via MGnify biome tags + title/abstract)
  - Has >= MIN_QUALIFYING_RUNS samples passing >= MIN_CLEAN_GENUS_READS clean Bacteria/Archaea reads
  - Prints full diagnostic cards (top 5 genera, biome tags, read depth, abstract) for verification
"""

import io
import os
import re
import time
import numpy as np
import requests
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "raw_tables")
os.makedirs(OUT_DIR, exist_ok=True)

API_BASE = "https://www.ebi.ac.uk/metagenomics/api/v1"

# Target study counts and strict QC thresholds (aligned with Script 02)
STUDIES_PER_BIOME = 5         # Target independent BioProjects per biome
MIN_QUALIFYING_RUNS = 15      # Minimum runs that MUST pass clean-genus depth QC
MIN_CLEAN_GENUS_READS = 1500  # Must match MIN_ASSIGNED_READS in 02_preprocess_corridor.py
MIN_PROK_READ_PCT = 50.0      # Reject 18S / eukaryotic / plastid-dominated amplicons
MAX_RUNS_IN_TABLE = 2500      # Skip massive multi-site mega-cohorts (e.g., American Gut)
TARGET_PIPELINE = "5.0"
TARGET_EXP_TYPE = "amplicon"

# Problematic/mixed mega-studies that were captured in the first attempts and now skipped automatically
BLACKLIST_STUDIES = {
    "MGYS00000596",  # American Gut Project (29k mixed fecal/oral/skin/pet swabs)
    "MGYS00001577",  # Coastal NW Atlantic Ocean (marine)
    "MGYS00004651",  # Subtropical coastal wetland sediments (brackish outlier)
    "MGYS00005115",  # 18S rDNA drinking water
    "MGYS00000997",  # Fracking fluid + groundwater + soil mix
}

# Biome search configs: ordered list of (lineage, require_positive_keywords, max_pages)
BIOME_CONFIGS = {
    "human_gut": {
        "searches": [
            ("root:Host-associated:Human:Digestive system", False, 25),
        ],
        "positive_kw": [],
        "negative_kw": [
            "18s", "its", "fungal", "fungi", "eukaryot", "mycobiome",
            "oral", "saliva", "tongue", "plaque", "gingiv", "dental",
            "skin", "vagina", "respiratory", "lung", "nasal", "milk",
            "american gut", "biopsy", "gastric", "stomach", "esophag",
            "mouse", "mice", "murine", "pig", "porcine", "chicken", "bovine",
        ],
        "forbidden_biome_tags": [
            "oral", "skin", "reproductive", "respiratory", "soil",
            "aquatic", "wastewater", "marine", "mammals", "birds",
        ],
    },
    "wastewater": {
        "searches": [
            ("root:Engineered:Wastewater", False, 45),
        ],
        "positive_kw": [],
        "negative_kw": [
            "18s", "its", "fungal", "eukaryot", "alga",
            "acid mine", "petroleum", "crude oil", "fracking", "fracturing",
            "textile", "tannery", "pure culture", "mock community",
            "drinking water", "tap water", "soil",
        ],
        "forbidden_biome_tags": [
            "human", "soil", "marine", "freshwater", "mammals",
        ],
    },
    "freshwater": {
        "searches": [
            ("root:Environmental:Aquatic:Freshwater", False, 45),
        ],
        "positive_kw": [],
        "negative_kw": [
            "18s", "its", "fungal", "eukaryot", "diatom", "planktonic eukaryote",
            "marine", "ocean", "atlantic", "pacific", "baltic", "mediterranean",
            "sea ", "seawater", "coastal", "estuar", "brackish", "saline", "hypersaline",
            "mangrove", "coral", "wetland", "marsh", "peat",
            "soil", "fracking", "fracturing", "wastewater", "sewage", "wwtp",
            "hot spring", "hydrothermal", "acid mine", "drinking water", "tap water",
        ],
        "forbidden_biome_tags": [
            "marine", "soil", "wastewater", "human", "thermal", "hydrothermal",
        ],
    },
    "agricultural_soil": {
        "searches": [
            ("root:Environmental:Terrestrial:Soil:Agricultural", False, 30),
            # Fallback to general Soil only if strictly agricultural by title/abstract
            ("root:Environmental:Terrestrial:Soil", True, 45),
        ],
        "positive_kw": [
            "agricult", "cropland", "arable", "farmland", "tillage",
            "fertiliz", "maize", "wheat", "soybean", "rice", "paddy",
            "corn ", "barley", "oat ", "potato", "tomato", "rhizosphere",
            "crop ", "field soil", "pasture", "orchard", "vineyard", "ginseng",
        ],
        "negative_kw": [
            "18s", "its", "fungal", "fungi", "eukaryot", "mycorrhiz",
            "forest", "tundra", "arctic", "antarctic", "permafrost", "desert",
            "peat", "wetland", "marsh", "mangrove", "coastal", "marine",
            "mine", "mining", "oil spill", "petroleum", "fracking", "hydrocarbon",
            "urban", "landfill", "compost", "manure only", "bioreactor",
        ],
        "forbidden_biome_tags": [
            "aquatic", "freshwater", "marine", "wastewater", "human", "forest", "tundra",
        ],
    },
}

BAD_TAXA_PATTERN = re.compile(
    r"(uncultured|unclassified|ambiguous|metagenome|unknown|incertae_sedis|chloroplast|mitochondria)",
    re.IGNORECASE,
)


def extract_clean_genus(lineage: str):
    """Exact same Phylum|Genus parser used in 02_preprocess_corridor.py."""
    if not isinstance(lineage, str):
        return None
    if not (lineage.startswith("sk__Bacteria") or lineage.startswith("sk__Archaea")):
        return None
    if BAD_TAXA_PATTERN.search(lineage):
        return None
    parts = {
        p.split("__", 1)[0].strip(): p.split("__", 1)[1].strip()
        for p in lineage.split(";")
        if "__" in p
    }
    phylum = parts.get("p", "")
    genus = parts.get("g", "")
    if not genus or not phylum:
        return None
    return f"{phylum}|{genus}"


def audit_tsv_in_memory(tsv_text: str):
    """Run Script-02-identical QC in memory and extract diagnostic summary metrics."""
    df = pd.read_csv(io.StringIO(tsv_text), sep="\t")
    tax_col = df.columns[0]
    run_cols = [c for c in df.columns[1:] if pd.api.types.is_numeric_dtype(df[c])]
    if not run_cols:
        return None

    tax_series = df[tax_col].astype(str)
    total_reads_per_run = df[run_cols].sum(axis=0)
    is_prok = tax_series.str.startswith("sk__Bacteria") | tax_series.str.startswith("sk__Archaea")
    prok_reads_per_run = df.loc[is_prok, run_cols].sum(axis=0)
    valid_tot = total_reads_per_run > 0
    pct_prok = (
        float(np.median((prok_reads_per_run[valid_tot] / total_reads_per_run[valid_tot]) * 100.0))
        if valid_tot.any()
        else 0.0
    )

    df["clean_genus"] = tax_series.apply(extract_clean_genus)
    clean_df = df.dropna(subset=["clean_genus"]).groupby("clean_genus")[run_cols].sum()

    if clean_df.empty:
        return {
            "n_runs_total": len(run_cols),
            "n_runs_passing": 0,
            "pct_prok_reads": round(pct_prok, 1),
            "median_clean_reads": 0,
            "median_genera": 0,
            "top_5_genera": "",
        }

    clean_reads_per_run = clean_df.sum(axis=0)
    passing_cols = clean_reads_per_run[clean_reads_per_run >= MIN_CLEAN_GENUS_READS].index.tolist()

    if not passing_cols:
        return {
            "n_runs_total": len(run_cols),
            "n_runs_passing": 0,
            "pct_prok_reads": round(pct_prok, 1),
            "median_clean_reads": int(np.median(clean_reads_per_run)),
            "median_genera": int(np.median((clean_df > 0).sum(axis=0))),
            "top_5_genera": "",
        }

    pass_mat = clean_df[passing_cols]
    rel_mat = pass_mat.div(pass_mat.sum(axis=0), axis=1)
    mean_rel = rel_mat.mean(axis=1).sort_values(ascending=False)
    top5 = ", ".join(f"{g.split('|')[-1]} ({v * 100:.1f}%)" for g, v in mean_rel.head(5).items())

    return {
        "n_runs_total": len(run_cols),
        "n_runs_passing": len(passing_cols),
        "pct_prok_reads": round(pct_prok, 1),
        "median_clean_reads": int(np.median(pass_mat.sum(axis=0))),
        "median_genera": int(np.median((pass_mat > 0).sum(axis=0))),
        "top_5_genera": top5,
    }


def get_json(url: str, params: dict = None, retries: int = 3):
    for attempt in range(retries):
        try:
            r = requests.get(url, params=params, timeout=30)
            if r.status_code == 200:
                return r.json()
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(2 * (attempt + 1))
        except requests.RequestException:
            time.sleep(2 * (attempt + 1))
    return None


def find_ssu_tsv_download(study_id: str):
    """Find a v5.0 SSU taxonomic abundance TSV download link for a given MGnify study."""
    data = get_json(f"{API_BASE}/studies/{study_id}/downloads", params={"page_size": 100})
    if not data or "data" not in data:
        return None

    for item in data["data"]:
        attrs = item.get("attributes", {})
        rels = item.get("relationships", {})
        alias = attrs.get("alias", "")
        fmt = attrs.get("file-format", {}).get("name", "")
        desc = attrs.get("description", {}).get("label", "")
        pipe_ver = rels.get("pipeline", {}).get("data", {}).get("id", "")
        url = item.get("links", {}).get("self")

        if (
            fmt == "TSV"
            and pipe_ver == TARGET_PIPELINE
            and "SSU" in alias
            and "taxonomy_abundances" in alias
            and "phylum" not in alias.lower()
            and url
        ):
            return {"url": url, "alias": alias, "description": desc, "pipeline": pipe_ver}
    return None


def study_has_experiment_type(study_id: str, exp_type: str) -> bool:
    """Verify the study has >= MIN_QUALIFYING_RUNS analyses of the requested type under v5.0."""
    data = get_json(
        f"{API_BASE}/studies/{study_id}/analyses",
        params={"experiment_type": exp_type, "pipeline_version": TARGET_PIPELINE, "page_size": 1},
    )
    if not data:
        return False
    return data.get("meta", {}).get("pagination", {}).get("count", 0) >= MIN_QUALIFYING_RUNS


def extract_biome_tags(study_obj: dict) -> list:
    rels = study_obj.get("relationships", {})
    bdata = rels.get("biomes", {}).get("data", [])
    if isinstance(bdata, dict):
        bdata = [bdata]
    return [b.get("id", "") for b in bdata if b.get("id")]


def check_text_and_tags(study_obj: dict, cfg: dict, require_pos: bool):
    """Return (is_ok: bool, reason: str) based on MGnify biome tags, title, and abstract."""
    attrs = study_obj.get("attributes", {})
    title = (attrs.get("study-name") or "").strip()
    abstract = (attrs.get("study-abstract") or "").strip()
    combined = f"{title} {abstract}".lower()
    biome_tags = extract_biome_tags(study_obj)
    tags_lower = " | ".join(biome_tags).lower()

    for bad_tag in cfg["forbidden_biome_tags"]:
        if bad_tag in tags_lower:
            return False, f"forbidden biome tag '{bad_tag}' in {biome_tags}"

    for bad_kw in cfg["negative_kw"]:
        if bad_kw in combined:
            return False, f"excluded keyword '{bad_kw}'"

    if require_pos and cfg["positive_kw"]:
        if not any(pk in combined for pk in cfg["positive_kw"]):
            return False, "missing required positive agricultural keyword"

    return True, "ok"


def print_diagnostic_card(rec: dict):
    print("  " + "-" * 78)
    print(f"  [ACCEPTED] {rec['biome'].upper()} | {rec['study_id']} | BioProject: {rec['bioproject']}")
    print(f"    Title      : {rec['study_name']}")
    print(f"    Abstract   : {rec['abstract_snippet']}")
    print(f"    Biome Tags : {rec['biome_tags']}")
    print(
        f"    Runs QC    : {rec['n_runs_passing']}/{rec['n_runs_in_table']} runs pass "
        f"(>={MIN_CLEAN_GENUS_READS} clean reads) | Median reads: {rec['median_clean_reads']:,} "
        f"| Median genera: {rec['median_genera']} | Prok SSU: {rec['pct_prok_reads']:.1f}%"
    )
    print(f"    Top Genera : {rec['top_5_genera']}")
    print("  " + "-" * 78)


def download_biome_studies(biome_name: str, seen_studies: set):
    cfg = BIOME_CONFIGS[biome_name]
    print(f"\n{'=' * 80}")
    print(f"FETCHING BIOME: {biome_name.upper()} (target: {STUDIES_PER_BIOME} studies)")
    print(f"{'=' * 80}")

    collected = []
    skip_stats = {}

    def record_skip(reason_bucket: str):
        skip_stats[reason_bucket] = skip_stats.get(reason_bucket, 0) + 1

    for lineage, require_pos, max_pages in cfg["searches"]:
        if len(collected) >= STUDIES_PER_BIOME:
            break
        mode_str = "strict keyword fallback" if require_pos else "primary lineage"
        print(f"-> Querying {lineage} ({mode_str}, up to {max_pages} pages)...")

        page = 1
        while len(collected) < STUDIES_PER_BIOME and page <= max_pages:
            res = get_json(
                f"{API_BASE}/studies",
                params={"lineage": lineage, "page_size": 25, "page": page},
            )
            if not res or not res.get("data"):
                break

            for study in res["data"]:
                if len(collected) >= STUDIES_PER_BIOME:
                    break

                study_id = study["id"]
                if study_id in seen_studies or study_id in BLACKLIST_STUDIES:
                    record_skip("duplicate/blacklist")
                    continue

                attrs = study.get("attributes", {})
                n_samples = attrs.get("samples-count", 0) or 0
                if n_samples < MIN_QUALIFYING_RUNS:
                    record_skip("too_few_samples_meta")
                    continue
                if n_samples > MAX_RUNS_IN_TABLE:
                    record_skip("mega_cohort_skipped")
                    continue

                ok_meta, reason = check_text_and_tags(study, cfg, require_pos)
                if not ok_meta:
                    record_skip(reason.split("'")[0].strip())
                    continue

                dl_info = find_ssu_tsv_download(study_id)
                if not dl_info:
                    record_skip("no_v5_ssu_tsv")
                    continue

                if not study_has_experiment_type(study_id, TARGET_EXP_TYPE):
                    record_skip("not_enough_amplicon_v5")
                    continue

                # Download .tsv into memory and audit actual clean genus counts
                time.sleep(0.25)
                try:
                    resp = requests.get(dl_info["url"], timeout=90)
                except requests.RequestException:
                    record_skip("download_timeout")
                    continue

                if resp.status_code != 200 or not resp.text.strip():
                    record_skip("empty_tsv")
                    continue

                try:
                    audit = audit_tsv_in_memory(resp.text)
                except Exception:
                    record_skip("tsv_parse_error")
                    continue

                if not audit:
                    record_skip("no_numeric_runs")
                    continue

                if audit["n_runs_total"] > MAX_RUNS_IN_TABLE:
                    print(f"  [skip] {study_id}: {audit['n_runs_total']} runs exceeds cap ({MAX_RUNS_IN_TABLE})")
                    record_skip("mega_cohort_tsv")
                    continue

                if audit["pct_prok_reads"] < MIN_PROK_READ_PCT:
                    print(
                        f"  [skip] {study_id} ({attrs.get('bioproject', '')}): "
                        f"only {audit['pct_prok_reads']:.1f}% prokaryotic SSU reads (likely 18S/eukaryotic)"
                    )
                    record_skip("low_prok_fraction")
                    continue

                if audit["n_runs_passing"] < MIN_QUALIFYING_RUNS:
                    print(
                        f"  [skip] {study_id} ({attrs.get('bioproject', '')}): "
                        f"only {audit['n_runs_passing']}/{audit['n_runs_total']} runs pass "
                        f">={MIN_CLEAN_GENUS_READS} clean reads (median={audit['median_clean_reads']})"
                    )
                    record_skip("low_clean_read_depth")
                    continue

                # Study passed all biological & technical audits -> write to disk
                fname = f"{biome_name}__{study_id}.tsv"
                out_path = os.path.join(OUT_DIR, fname)
                with open(out_path, "w", encoding="utf-8") as f:
                    f.write(resp.text)

                title_clean = re.sub(r"\s+", " ", (attrs.get("study-name") or "").strip())
                abstract_raw = re.sub(r"\s+", " ", (attrs.get("study-abstract") or "").strip())
                abstract_snip = (abstract_raw[:220] + "...") if len(abstract_raw) > 220 else abstract_raw
                biome_tags_str = "; ".join(extract_biome_tags(study))

                seen_studies.add(study_id)
                rec = {
                    "biome": biome_name,
                    "study_id": study_id,
                    "bioproject": attrs.get("bioproject", ""),
                    "study_name": title_clean,
                    "pipeline_version": dl_info["pipeline"],
                    "experiment_type": TARGET_EXP_TYPE,
                    "n_runs_in_table": audit["n_runs_total"],
                    "n_runs_passing": audit["n_runs_passing"],
                    "median_clean_reads": audit["median_clean_reads"],
                    "median_genera": audit["median_genera"],
                    "pct_prok_reads": audit["pct_prok_reads"],
                    "biome_tags": biome_tags_str,
                    "top_5_genera": audit["top_5_genera"],
                    "abstract_snippet": abstract_snip,
                    "file_path": f"raw_tables/{fname}",
                }
                collected.append(rec)
                print_diagnostic_card(rec)

            page += 1
            time.sleep(0.25)

    print(f"  Summary for {biome_name}: collected {len(collected)}/{STUDIES_PER_BIOME} studies | skips={skip_stats}")
    return collected


def main():
    manifest = []
    seen_studies = set()
    for biome_name in BIOME_CONFIGS:
        manifest.extend(download_biome_studies(biome_name, seen_studies))

    manifest_df = pd.DataFrame(manifest)
    manifest_path = os.path.join(OUT_DIR, "study_manifest.tsv")
    manifest_df.to_csv(manifest_path, sep="\t", index=False)

    print("\n" + "=" * 80)
    print("FINAL DOWNLOAD & QUALITY AUDIT SUMMARY")
    print("=" * 80)
    if not manifest_df.empty:
        summary = manifest_df.groupby("biome").agg(
            n_studies=("study_id", "count"),
            total_passing_runs=("n_runs_passing", "sum"),
            min_passing_runs=("n_runs_passing", "min"),
            med_clean_reads=("median_clean_reads", "median"),
            med_genera=("median_genera", "median"),
            min_prok_pct=("pct_prok_reads", "min"),
        ).round(1)
        print(summary.to_string())
        print(f"\nManifest saved to: {manifest_path}")
    else:
        print("No studies collected. Check network connectivity or relax thresholds.")


if __name__ == "__main__":
    main()