All scripts are executed locally with low memory consumption and computational demand (40 MB of storage total).

01_download_mgnify_corridor:
    Download and pre-audit lightweight MGnify v5.0 SSU taxonomic abundance tables (.tsv)
    for the 4-biome ecological corridor:
    Human Gut <-> Wastewater <-> Freshwater <-> Agricultural Soil

01b_fill_wastewater_freshwater:
    Incremental top-up for study_manifest.tsv:
  - Preserves all verified studies already downloaded in ./raw_tables/
  - Allows MGnify Pipeline 5.0 and 4.1 (both use MAPseq + SILVA 132 SSU taxonomy)
  - Combines biome lineage queries + text search queries for Wastewater and Freshwater
  - Prints explicit skip diagnostics and full verification cards for every accepted study

02_preprocess_corridor:
    Harmonize MGnify SSU tables to Genus level, apply depth QC & per-study balancing,
    and export Relative Abundance and CLR-transformed matrices for corridor analysis

03_corridor_bridge_metrics:
    Compute leak-free Microbial Ecological Corridor metrics on processed MGnify tables:
    1. Cross-study Aitchison & Bray-Curtis biome distances + variance partitioning (R^2)
    2. Cross-study k-NN similarity graph & shortest-path Bridge Betweenness Centrality
    3. Study-level permutation null test (1,000 shuffles) & Leave-One-Study-Out (LOSO) audit
    4. Generalist vs. Directional Bridge Marker partitioning & Wastewater Mediation score

04_validation_and_figures:
    Comprehensive leak-free validation & slide-ready figures for the
    4-Biome Microbial Ecological Corridor (Human Gut <-> Wastewater <-> Freshwater <-> Ag. Soil).

    Checks performed:
    1. Fisher's exact test & Odds Ratio for wastewater taxonomic mediation (5%, 10%, 20% prev)
    2. Generalist-exclusion sensitivity test across Aitchison, Bray-Curtis, and Jaccard
    3. Squared-distance (d^2) cross-study k-NN betweenness sweep (k = 5, 10, 15, 20) + study-level perms
    4. Asymmetric containment & NNLS source-sink biome mixing
    5. Study-colored PCoA diagnostic & 4-biome intersection/mediation figures