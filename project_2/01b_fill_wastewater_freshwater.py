#!/usr/bin/env python3
"""
Incremental top-up for study_manifest.tsv:
  - Preserves all verified studies already downloaded in ./raw_tables/
  - Allows MGnify Pipeline 5.0 and 4.1 (both use MAPseq + SILVA 132 SSU taxonomy)
  - Combines biome lineage queries + text search queries for Wastewater and Freshwater
  - Prints explicit skip diagnostics and full verification cards for every accepted study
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
MANIFEST_PATH = os.path.join(OUT_DIR, "study_manifest.tsv")
API_BASE = "https://www.ebi.ac.uk/metagenomics/api/v1"

STUDIES_PER_BIOME = 5
MIN_CLEAN_GENUS_READS = 1500
MIN_PROK_READ_PCT = 50.0
MAX_RUNS_IN_TABLE = 2500
ALLOWED_PIPELINES = ("5.0", "4.1")  # Both use MAPseq + SILVA 132 SSU
TARGET_EXP_TYPE = "amplicon"

BLACKLIST_STUDIES = {
    "MGYS00000596",  # American Gut Project
    "MGYS00001577",  # Coastal NW Atlantic Ocean (marine)
    "MGYS00004651",  # Subtropical coastal wetland sediments
    "MGYS00005115",  # 18S rDNA drinking water
    "MGYS00000997",  # Fracking fluid + groundwater + soil mix
    "MGYS00005845",  # Lab enrichment culture KS
    "MGYS00005832",  # Lab enrichment culture BP
    "MGYS00006558",  # Too few passing runs
    "MGYS00005741",  # Too few passing runs
}

# Each search tuple: (query_params_dict, require_positive_kw, max_pages)
TOPUP_CONFIGS = {
    "wastewater": {
        "min_qualifying_runs": 8,
        "searches": [
            ({"lineage": "root:Engineered:Wastewater"}, False, 40),
            ({"search": "wastewater"}, True, 25),
            ({"search": "activated sludge"}, True, 20),
            ({"search": "sewage"}, True, 20),
            ({"search": "WWTP"}, True, 15),
        ],
        "positive_kw": [
            "wastewater", "wwtp", "sewage", "activated sludge", "municipal",
            "influent", "effluent", "aeration tank", "sludge", "sewer", "treatment plant",
        ],
        # Checked on title only (avoids false drops when abstracts mention downstream soil/rivers)
        "title_negative_kw": [
            "18s", "its", "fungal", "eukaryot", "acid mine", "petroleum", "crude oil",
            "fracking", "fracturing", "textile", "tannery", "pure culture", "mock",
            "drinking water", "tap water", "soil", "aquaculture", "fish farm", "landfill",
            "hospital patient", "gut", "fecal", "stool", "marine", "ocean", "river", "lake",
        ],
        # Strict technical disqualifiers checked on title + abstract
        "hard_negative_kw": [
            "18s rdna", "18s rrna", "its1", "its2", "fungal community", "mock community",
            "pure culture", "acid mine drainage",
        ],
        "forbidden_biome_tags": ["human", "soil", "marine", "mammals", "freshwater"],
    },
    "freshwater": {
        "min_qualifying_runs": 12,
        "searches": [
            ({"lineage": "root:Environmental:Aquatic:Freshwater"}, False, 45),
            ({"search": "freshwater lake"}, True, 20),
            ({"search": "river water"}, True, 20),
        ],
        "positive_kw": [
            "freshwater", "lake", "river", "stream", "pond", "reservoir", "watershed",
        ],
        "title_negative_kw": [
            "18s", "its", "fungal", "eukaryot", "diatom",
            "marine", "ocean", "atlantic", "pacific", "baltic", "mediterranean",
            "sea ", "seawater", "coastal", "estuar", "brackish", "saline", "hypersaline",
            "mangrove", "coral", "wetland", "marsh", "peat", "soil", "fracking",
            "wastewater", "sewage", "wwtp", "hot spring", "hydrothermal", "acid mine",
            "drinking water", "tap water", "enrichment", "co-culture", "culture ", "pure culture",
            "fish", "gut", "intestin", "aquaculture",
        ],
        "hard_negative_kw": [
            "18s rdna", "18s rrna", "its1", "its2", "mock community", "pure culture",
            "enrichment culture", "co-culture",
        ],
        "forbidden_biome_tags": ["marine", "soil", "wastewater", "human", "thermal", "hydrothermal", "host-associated"],
    },
}

BAD_TAXA_PATTERN = re.compile(
    r"(uncultured|unclassified|ambiguous|metagenome|unknown|incertae_sedis|chloroplast|mitochondria)",
    re.IGNORECASE,
)


def extract_clean_genus(lineage: str):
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
        return {"n_runs_total": len(run_cols), "n_runs_passing": 0, "pct_prok_reads": round(pct_prok, 1),
                "median_clean_reads": 0, "median_genera": 0, "top_5_genera": ""}

    clean_reads_per_run = clean_df.sum(axis=0)
    passing_cols = clean_reads_per_run[clean_reads_per_run >= MIN_CLEAN_GENUS_READS].index.tolist()
    if not passing_cols:
        return {"n_runs_total": len(run_cols), "n_runs_passing": 0, "pct_prok_reads": round(pct_prok, 1),
                "median_clean_reads": int(np.median(clean_reads_per_run)),
                "median_genera": int(np.median((clean_df > 0).sum(axis=0))), "top_5_genera": ""}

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
    """Find a v5.0 or v4.1 SSU taxonomic abundance TSV (prefers 5.0 over 4.1)."""
    data = get_json(f"{API_BASE}/studies/{study_id}/downloads", params={"page_size": 100})
    if not data or "data" not in data:
        return None

    candidates = {}
    for item in data["data"]:
        attrs = item.get("attributes", {})
        rels = item.get("relationships", {})
        alias = attrs.get("alias", "")
        al = alias.lower()
        fmt = attrs.get("file-format", {}).get("name", "")
        pipe_ver = rels.get("pipeline", {}).get("data", {}).get("id", "")
        url = item.get("links", {}).get("self")
        if (
            fmt == "TSV"
            and pipe_ver in ALLOWED_PIPELINES
            and "ssu" in al
            and ("taxonomy" in al or "abundances" in al)
            and "phylum" not in al
            and "lsu" not in al
            and url
        ):
            candidates[pipe_ver] = {"url": url, "alias": alias, "pipeline": pipe_ver}

    for pv in ALLOWED_PIPELINES:
        if pv in candidates:
            return candidates[pv]
    return None


def study_has_experiment_type(study_id: str, exp_type: str, pipe_ver: str, min_runs: int) -> bool:
    data = get_json(
        f"{API_BASE}/studies/{study_id}/analyses",
        params={"experiment_type": exp_type, "pipeline_version": pipe_ver, "page_size": 1},
    )
    if not data:
        return False
    return data.get("meta", {}).get("pagination", {}).get("count", 0) >= min_runs


def extract_biome_tags(study_obj: dict) -> list:
    bdata = study_obj.get("relationships", {}).get("biomes", {}).get("data", [])
    if isinstance(bdata, dict):
        bdata = [bdata]
    return [b.get("id", "") for b in bdata if b.get("id")]


def check_text_and_tags(study_obj: dict, cfg: dict, require_pos: bool):
    attrs = study_obj.get("attributes", {})
    title = (attrs.get("study-name") or "").lower()
    abstract = (attrs.get("study-abstract") or "").lower()
    combined = f"{title} {abstract}"
    tags = extract_biome_tags(study_obj)
    tags_lower = " | ".join(tags).lower()

    for bad_tag in cfg["forbidden_biome_tags"]:
        if bad_tag in tags_lower:
            return False, f"bad_tag:{bad_tag}"
    for bad_kw in cfg["title_negative_kw"]:
        if bad_kw in title:
            return False, f"title_neg:{bad_kw}"
    for hard_kw in cfg["hard_negative_kw"]:
        if hard_kw in combined:
            return False, f"hard_neg:{hard_kw}"
    if require_pos and cfg["positive_kw"]:
        if not any(pk in combined for pk in cfg["positive_kw"]):
            return False, "missing_pos_kw"
    return True, "ok"


def print_diagnostic_card(rec: dict):
    print("  " + "-" * 78)
    print(
        f"  [ACCEPTED] {rec['biome'].upper()} | {rec['study_id']} | "
        f"BioProject: {rec['bioproject']} | Pipeline: v{rec['pipeline_version']}"
    )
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


def main():
    existing = pd.read_csv(MANIFEST_PATH, sep="\t")
    seen_studies = set(existing["study_id"].tolist())
    new_rows = []

    for biome_name, cfg in TOPUP_CONFIGS.items():
        already = int((existing["biome"] == biome_name).sum())
        needed = STUDIES_PER_BIOME - already
        if needed <= 0:
            continue

        min_runs = cfg["min_qualifying_runs"]
        print(f"\n{'=' * 80}")
        print(f"TOPPING UP {biome_name.upper()}: have {already}, fetching {needed} more (v5.0/v4.1, min runs={min_runs})")
        print(f"{'=' * 80}")

        added = 0
        for q_params, require_pos, max_pages in cfg["searches"]:
            if added >= needed:
                break
            skip_counts = {}
            checked_this_pass = 0
            print(f"-> Query {q_params} (require_kw={require_pos}, up to {max_pages} pages)...")

            page = 1
            while added < needed and page <= max_pages:
                params = {**q_params, "page_size": 25, "page": page}
                res = get_json(f"{API_BASE}/studies", params=params)
                if not res or not res.get("data"):
                    break

                for study in res["data"]:
                    if added >= needed:
                        break
                    checked_this_pass += 1
                    study_id = study["id"]
                    if study_id in seen_studies or study_id in BLACKLIST_STUDIES:
                        skip_counts["seen/blacklist"] = skip_counts.get("seen/blacklist", 0) + 1
                        continue

                    attrs = study.get("attributes", {})
                    n_samples = attrs.get("samples-count", 0) or 0
                    if n_samples < min_runs or n_samples > MAX_RUNS_IN_TABLE:
                        skip_counts["sample_count"] = skip_counts.get("sample_count", 0) + 1
                        continue

                    ok_meta, reason = check_text_and_tags(study, cfg, require_pos)
                    if not ok_meta:
                        bucket = reason.split(":")[0]
                        skip_counts[bucket] = skip_counts.get(bucket, 0) + 1
                        continue

                    dl_info = find_ssu_tsv_download(study_id)
                    if not dl_info:
                        skip_counts["no_v5_or_v41_tsv"] = skip_counts.get("no_v5_or_v41_tsv", 0) + 1
                        continue

                    if not study_has_experiment_type(study_id, TARGET_EXP_TYPE, dl_info["pipeline"], min_runs):
                        skip_counts["not_amplicon"] = skip_counts.get("not_amplicon", 0) + 1
                        continue

                    time.sleep(0.2)
                    try:
                        resp = requests.get(dl_info["url"], timeout=90)
                    except requests.RequestException:
                        skip_counts["dl_timeout"] = skip_counts.get("dl_timeout", 0) + 1
                        continue
                    if resp.status_code != 200 or not resp.text.strip():
                        skip_counts["empty_tsv"] = skip_counts.get("empty_tsv", 0) + 1
                        continue

                    try:
                        audit = audit_tsv_in_memory(resp.text)
                    except Exception:
                        skip_counts["parse_err"] = skip_counts.get("parse_err", 0) + 1
                        continue

                    if not audit or audit["n_runs_total"] > MAX_RUNS_IN_TABLE:
                        skip_counts["run_cap"] = skip_counts.get("run_cap", 0) + 1
                        continue
                    if audit["pct_prok_reads"] < MIN_PROK_READ_PCT:
                        print(f"  [skip] {study_id}: {audit['pct_prok_reads']:.1f}% prok SSU (eukaryotic)")
                        skip_counts["low_prok"] = skip_counts.get("low_prok", 0) + 1
                        continue
                    if audit["n_runs_passing"] < min_runs:
                        print(
                            f"  [skip] {study_id} (v{dl_info['pipeline']}): "
                            f"{audit['n_runs_passing']}/{audit['n_runs_total']} runs pass "
                            f"(med={audit['median_clean_reads']} reads) | {attrs.get('study-name', '')[:60]}"
                        )
                        skip_counts["low_depth"] = skip_counts.get("low_depth", 0) + 1
                        continue

                    fname = f"{biome_name}__{study_id}.tsv"
                    out_path = os.path.join(OUT_DIR, fname)
                    with open(out_path, "w", encoding="utf-8") as f:
                        f.write(resp.text)

                    title_clean = re.sub(r"\s+", " ", (attrs.get("study-name") or "").strip())
                    abstract_raw = re.sub(r"\s+", " ", (attrs.get("study-abstract") or "").strip())
                    abstract_snip = (abstract_raw[:220] + "...") if len(abstract_raw) > 220 else abstract_raw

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
                        "biome_tags": "; ".join(extract_biome_tags(study)),
                        "top_5_genera": audit["top_5_genera"],
                        "abstract_snippet": abstract_snip,
                        "file_path": f"raw_tables/{fname}",
                    }
                    new_rows.append(rec)
                    added += 1
                    print_diagnostic_card(rec)

                page += 1
                time.sleep(0.2)

            print(f"   Pass done: scanned {checked_this_pass} studies | added so far: {added}/{needed} | skips={skip_counts}")

    final_df = pd.concat([existing, pd.DataFrame(new_rows)], ignore_index=True)
    final_df.to_csv(MANIFEST_PATH, sep="\t", index=False)

    print("\n" + "=" * 80)
    print("UPDATED MANIFEST SUMMARY")
    print("=" * 80)
    print(final_df.groupby("biome").agg(
        n_studies=("study_id", "count"),
        total_passing_runs=("n_runs_passing", "sum"),
        min_passing_runs=("n_runs_passing", "min"),
        med_clean_reads=("median_clean_reads", "median"),
        med_genera=("median_genera", "median"),
    ).round(1).to_string())


if __name__ == "__main__":
    main()