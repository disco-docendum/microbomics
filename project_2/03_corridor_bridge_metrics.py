#!/usr/bin/env python3
"""
Compute leak-free Microbial Ecological Corridor metrics on processed MGnify tables:
  1. Cross-study Aitchison & Bray-Curtis biome distances + variance partitioning (R^2)
  2. Cross-study k-NN similarity graph & shortest-path Bridge Betweenness Centrality
  3. Study-level permutation null test (1,000 shuffles) & Leave-One-Study-Out (LOSO) audit
  4. Generalist vs. Directional Bridge Marker partitioning & Wastewater Mediation score
"""

import os
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.spatial.distance import pdist, squareform
from matplotlib.patches import Ellipse

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROC_DIR = os.path.join(BASE_DIR, "processed")
OUT_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(OUT_DIR, exist_ok=True)

BIOME_ORDER = ["human_gut", "wastewater", "freshwater", "agricultural_soil"]
BIOME_LABELS = {
    "human_gut": "Human Gut",
    "wastewater": "Wastewater",
    "freshwater": "Freshwater",
    "agricultural_soil": "Ag. Soil",
}
BIOME_COLORS = {
    "human_gut": "#d95f02",
    "wastewater": "#7570b3",
    "freshwater": "#1b9e77",
    "agricultural_soil": "#a6761d",
}

KNN_K = 10
N_PERM = 1000
RANDOM_SEED = 42


def classical_pcoa(dist_mat: np.ndarray, n_components: int = 2):
    """Exact classical PCoA (principal coordinates) via double-centering in NumPy."""
    n = dist_mat.shape[0]
    D2 = dist_mat ** 2
    H = np.eye(n) - np.ones((n, n)) / n
    B = -0.5 * (H @ D2 @ H)
    eigvals, eigvecs = np.linalg.eigh(B)
    idx = np.argsort(eigvals)[::-1]
    eigvals = eigvals[idx]
    eigvecs = eigvecs[:, idx]

    pos_total = np.sum(eigvals[eigvals > 0])
    coords = eigvecs[:, :n_components] * np.sqrt(np.maximum(eigvals[:n_components], 0.0))
    var_exp = (np.maximum(eigvals[:n_components], 0.0) / pos_total) * 100.0
    return coords, var_exp


def permanova_r2(dist_mat: np.ndarray, groups: np.ndarray) -> float:
    """Computes PERMANOVA pseudo-R^2 (fraction of distance sum-of-squares explained by groups)."""
    n = len(groups)
    D2 = dist_mat ** 2
    ss_total = np.sum(D2) / (2.0 * n)
    ss_within = 0.0
    for g in np.unique(groups):
        idx = np.where(groups == g)[0]
        if len(idx) > 1:
            ss_within += np.sum(D2[np.ix_(idx, idx)]) / (2.0 * len(idx))
    return float((ss_total - ss_within) / ss_total)


def cross_study_biome_distances(dist_mat: np.ndarray, biomes: np.ndarray, studies: np.ndarray) -> pd.DataFrame:
    """Mean pairwise distance between biomes, strictly excluding same-study sample pairs."""
    mat = pd.DataFrame(index=BIOME_ORDER, columns=BIOME_ORDER, dtype=float)
    for b1 in BIOME_ORDER:
        i1 = np.where(biomes == b1)[0]
        for b2 in BIOME_ORDER:
            i2 = np.where(biomes == b2)[0]
            sub_d = dist_mat[np.ix_(i1, i2)]
            same_study = studies[i1, None] == studies[None, i2]
            valid = sub_d[~same_study]
            mat.loc[b1, b2] = float(np.mean(valid)) if len(valid) > 0 else np.nan
    return mat


def build_cross_study_knn_graph(dist_mat: np.ndarray, studies: np.ndarray, k: int = 10) -> nx.Graph:
    """
    Build an undirected weighted k-NN graph where edges strictly connect samples
    from DIFFERENT studies (prevents same-BioProject cliques from dominating paths).
    """
    n = dist_mat.shape[0]
    G = nx.Graph()
    G.add_nodes_from(range(n))

    for i in range(n):
        d_row = dist_mat[i].copy()
        d_row[studies == studies[i]] = np.inf  # Strictly cross-study neighbors
        neighbors = np.argsort(d_row)[:k]
        for j in neighbors:
            if np.isfinite(d_row[j]):
                w = float(d_row[j])
                if not G.has_edge(i, j) or w < G[i][j]["weight"]:
                    G.add_edge(i, j, weight=w)
    return G


def compute_corridor_bridge_scores(
    G: nx.Graph,
    dist_mat: np.ndarray,
    biomes: np.ndarray,
    studies: np.ndarray,
):
    """
    Computes two complementary bridge metrics for a given biome labeling:
        1. Endpoint-to-Endpoint Betweenness: fraction of shortest paths in the cross-study
        k-NN graph between Human Gut and Ag. Soil that pass through each intermediate biome.
        2. Continuous Geometric Bridge Index (Triangle Excess):
        For each intermediate biome M between endpoints A (human_gut) and B (agricultural_soil):
        Bridge_Gain(M) = d(A, B) - 0.5 * (d(A, M) + d(M, B))
        Positive values indicate M sits strictly closer to both endpoints than they are to each other.
    """
    # 1. Geometric Bridge Index on cross-study biome distances
    bdist = cross_study_biome_distances(dist_mat, biomes, studies)
    d_gut_soil = bdist.loc["human_gut", "agricultural_soil"]
    d_gut_fw = bdist.loc["human_gut", "freshwater"]

    geo_ww_to_fw = d_gut_fw - 0.5 * (bdist.loc["human_gut", "wastewater"] + bdist.loc["wastewater", "freshwater"])
    geo_ww_to_soil = d_gut_soil - 0.5 * (bdist.loc["human_gut", "wastewater"] + bdist.loc["wastewater", "agricultural_soil"])
    geo_fw_to_soil = d_gut_soil - 0.5 * (bdist.loc["human_gut", "freshwater"] + bdist.loc["freshwater", "agricultural_soil"])

    # 2. Cross-study k-NN Subset Betweenness Centrality (Gut <-> Ag. Soil paths)
    gut_nodes = np.where(biomes == "human_gut")[0].tolist()
    soil_nodes = np.where(biomes == "agricultural_soil")[0].tolist()

    btwn = nx.betweenness_centrality_subset(
        G, sources=gut_nodes, targets=soil_nodes, normalized=True, weight="weight"
    )
    mean_btwn = {
        b: float(np.mean([btwn[i] for i in np.where(biomes == b)[0]]))
        for b in BIOME_ORDER
    }

    # Combined transitional bridge score (wastewater + freshwater mean subset betweenness)
    transitional_btwn = 0.5 * (mean_btwn["wastewater"] + mean_btwn["freshwater"])

    return {
        "bdist": bdist,
        "btwn_by_biome": mean_btwn,
        "transitional_btwn": transitional_btwn,
        "geo_ww_gut_fw": float(geo_ww_to_fw),
        "geo_ww_gut_soil": float(geo_ww_to_soil),
        "geo_fw_gut_soil": float(geo_fw_to_soil),
    }


def study_level_permutation_test(G, dist_mat, meta_df, obs_metrics, n_perm=1000, seed=42):
    """
    Leak-free null test: permutes biome labels at the WHOLE-STUDY level (preserving
    within-study sample correlation) and recomputes bridge centrality & geometric gain.
    """
    rng = np.random.default_rng(seed)
    study_table = meta_df[["study_id", "biome"]].drop_duplicates().reset_index(drop=True)
    study_ids = study_table["study_id"].values
    orig_study_biomes = study_table["biome"].values
    sample_studies = meta_df["study_id"].values

    null_trans_btwn = np.zeros(n_perm)
    null_ww_btwn = np.zeros(n_perm)
    null_geo_ww_fw = np.zeros(n_perm)

    for p in range(n_perm):
        perm_study_biomes = rng.permutation(orig_study_biomes)
        s2b = dict(zip(study_ids, perm_study_biomes))
        perm_biomes = np.array([s2b[s] for s in sample_studies])
        res = compute_corridor_bridge_scores(G, dist_mat, perm_biomes, sample_studies)
        null_trans_btwn[p] = res["transitional_btwn"]
        null_ww_btwn[p] = res["btwn_by_biome"]["wastewater"]
        null_geo_ww_fw[p] = res["geo_ww_gut_fw"]

    p_trans = (np.sum(null_trans_btwn >= obs_metrics["transitional_btwn"]) + 1) / (n_perm + 1)
    p_ww = (np.sum(null_ww_btwn >= obs_metrics["btwn_by_biome"]["wastewater"]) + 1) / (n_perm + 1)
    p_geo = (np.sum(null_geo_ww_fw >= obs_metrics["geo_ww_gut_fw"]) + 1) / (n_perm + 1)

    return {
        "null_trans_btwn": null_trans_btwn,
        "null_ww_btwn": null_ww_btwn,
        "null_geo_ww_fw": null_geo_ww_fw,
        "p_trans_btwn": float(p_trans),
        "p_ww_btwn": float(p_ww),
        "p_geo_ww_fw": float(p_geo),
    }


def partition_taxa_and_mediation(rel_df: pd.DataFrame, meta_df: pd.DataFrame, prev_thresh: float = 0.10):
    """
    Partition genera into:
    - Ubiquitous Generalist: present in >= prev_thresh of samples in ALL 4 biomes,
    with low relative-abundance fold difference (max/min biome mean < 10x).
    - Corridor Bridge Marker: shared across 2 or 3 adjacent biomes along the
    Gut -> Wastewater -> Freshwater -> Ag. Soil gradient, OR present in >= 3 biomes
    with peak abundance specifically in Wastewater or Freshwater.
    - Biome Specialist: present above threshold in only 1 biome.
    - Rare / Disjunct: below threshold or non-adjacent sharing.
    Also computes Wastewater Mediation of Gut <-> Freshwater and Gut <-> Soil overlap.
    """
    biomes = meta_df["biome"].values
    prev_by_biome = pd.DataFrame(index=rel_df.columns, columns=BIOME_ORDER, dtype=float)
    mean_by_biome = pd.DataFrame(index=rel_df.columns, columns=BIOME_ORDER, dtype=float)

    for b in BIOME_ORDER:
        sub = rel_df.loc[biomes == b]
        prev_by_biome[b] = (sub > 0).mean(axis=0)
        mean_by_biome[b] = sub.mean(axis=0)

    present = prev_by_biome >= prev_thresh
    rows = []

    adjacent_sets = [
        {"human_gut", "wastewater"},
        {"wastewater", "freshwater"},
        {"freshwater", "agricultural_soil"},
        {"human_gut", "wastewater", "freshwater"},
        {"wastewater", "freshwater", "agricultural_soil"},
    ]

    for genus in rel_df.columns:
        active_biomes = {b for b in BIOME_ORDER if present.loc[genus, b]}
        means = mean_by_biome.loc[genus]
        peak_biome = means.idxmax()
        min_pos = max(means.min(), 1e-7)
        fold_range = float(means.max() / min_pos)

        # Calculate corridor enrichment ratio: transitional mean vs endpoint mean
        trans_mean = 0.5 * (means["wastewater"] + means["freshwater"])
        end_mean = 0.5 * (means["human_gut"] + means["agricultural_soil"])
        bridge_enrichment = float(np.log2((trans_mean + 1e-6) / (end_mean + 1e-6)))

        if len(active_biomes) == 4:
            if peak_biome in ("wastewater", "freshwater") and bridge_enrichment > 1.0:
                category = "Transitional-Peaking Bridge"
            elif fold_range < 10.0:
                category = "Ubiquitous Generalist"
            else:
                category = "Ubiquitous (Biome-Skewed)"
        elif active_biomes in adjacent_sets:
            category = "Directional Corridor Bridge"
        elif len(active_biomes) == 1:
            category = f"Specialist ({BIOME_LABELS[next(iter(active_biomes))]})"
        elif len(active_biomes) == 0:
            category = "Rare (<10% prev)"
        else:
            category = "Disjunct / Non-Adjacent"

        rows.append({
            "genus": genus,
            "category": category,
            "n_active_biomes": len(active_biomes),
            "peak_biome": peak_biome,
            "bridge_log2_enrichment": round(bridge_enrichment, 3),
            "prev_human_gut": round(prev_by_biome.loc[genus, "human_gut"], 3),
            "prev_wastewater": round(prev_by_biome.loc[genus, "wastewater"], 3),
            "prev_freshwater": round(prev_by_biome.loc[genus, "freshwater"], 3),
            "prev_agricultural_soil": round(prev_by_biome.loc[genus, "agricultural_soil"], 3),
            "mean_human_gut": round(means["human_gut"], 6),
            "mean_wastewater": round(means["wastewater"], 6),
            "mean_freshwater": round(means["freshwater"], 6),
            "mean_agricultural_soil": round(means["agricultural_soil"], 6),
        })

    taxa_df = pd.DataFrame(rows)

    # Mediation metrics: what % of Gut <-> Freshwater shared taxa are also in Wastewater?
    gut_fw_shared = present["human_gut"] & present["freshwater"]
    gut_fw_via_ww = gut_fw_shared & present["wastewater"]
    med_gut_fw_by_ww = float(gut_fw_via_ww.sum() / max(1, gut_fw_shared.sum())) * 100.0

    # Control: what % of ALL genera present in Freshwater are in Wastewater? (Baseline overlap)
    base_fw_in_ww = float((present["freshwater"] & present["wastewater"]).sum() / max(1, present["freshwater"].sum())) * 100.0

    gut_soil_shared = present["human_gut"] & present["agricultural_soil"]
    gut_soil_via_ww_or_fw = gut_soil_shared & (present["wastewater"] | present["freshwater"])
    med_gut_soil = float(gut_soil_via_ww_or_fw.sum() / max(1, gut_soil_shared.sum())) * 100.0

    mediation_summary = {
        "n_gut_fw_shared": int(gut_fw_shared.sum()),
        "n_gut_fw_mediated_by_ww": int(gut_fw_via_ww.sum()),
        "pct_gut_fw_mediated_by_ww": round(med_gut_fw_by_ww, 2),
        "baseline_pct_fw_in_ww": round(base_fw_in_ww, 2),
        "n_gut_soil_shared": int(gut_soil_shared.sum()),
        "pct_gut_soil_mediated_by_trans": round(med_gut_soil, 2),
    }
    return taxa_df, mediation_summary


def draw_ellipse(x, y, ax, color, n_std=1.8):
    if len(x) < 3:
        return
    cov = np.cov(x, y)
    vals, vecs = np.linalg.eigh(cov)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]
    theta = np.degrees(np.arctan2(*vecs[:, 0][::-1]))
    w, h = 2 * n_std * np.sqrt(np.maximum(vals, 1e-8))
    ell = Ellipse(
        xy=(np.mean(x), np.mean(y)), width=w, height=h, angle=theta,
        edgecolor=color, facecolor=color, alpha=0.14, lw=1.6, ls="--", zorder=1
    )
    ax.add_patch(ell)


def main():
    print("[1/5] Loading processed corridor tables...")
    meta = pd.read_csv(os.path.join(PROC_DIR, "sample_metadata.tsv"), sep="\t")
    if "sample_id" not in meta.columns and "index" in meta.columns:
        meta = meta.rename(columns={"index": "sample_id"})
    clr_df = pd.read_csv(os.path.join(PROC_DIR, "genus_clr.tsv"), sep="\t", index_col=0).loc[meta["sample_id"]]
    rel_df = pd.read_csv(os.path.join(PROC_DIR, "genus_rel_abundance.tsv"), sep="\t", index_col=0).loc[meta["sample_id"]]

    biomes = meta["biome"].values
    studies = meta["study_id"].values
    print(f"      Loaded {len(meta)} samples across {meta['study_id'].nunique()} studies and {clr_df.shape[1]} genera.")

    print("[2/5] Computing Aitchison and Bray-Curtis distances and variance partitioning...")
    D_aitch = squareform(pdist(clr_df.values, metric="euclidean"))
    D_bray = squareform(pdist(rel_df.values, metric="braycurtis"))

    r2_biome_aitch = permanova_r2(D_aitch, biomes)
    r2_study_aitch = permanova_r2(D_aitch, studies)
    r2_biome_bray = permanova_r2(D_bray, biomes)

    bdist_aitch = cross_study_biome_distances(D_aitch, biomes, studies)
    bdist_bray = cross_study_biome_distances(D_bray, biomes, studies)
    bdist_aitch.to_csv(os.path.join(OUT_DIR, "cross_study_aitchison_distances.tsv"), sep="\t")
    bdist_bray.to_csv(os.path.join(OUT_DIR, "cross_study_braycurtis_distances.tsv"), sep="\t")

    print(f"      Aitchison PERMANOVA R^2 -> Biome: {r2_biome_aitch:.3f} | Study: {r2_study_aitch:.3f}")
    print(f"      Bray-Curtis PERMANOVA R^2 -> Biome: {r2_biome_bray:.3f}")

    print("[3/5] Building Cross-Study k-NN Corridor Graph and running 1,000 Study-Level Permutations...")
    G_knn = build_cross_study_knn_graph(D_aitch, studies, k=KNN_K)
    obs = compute_corridor_bridge_scores(G_knn, D_aitch, biomes, studies)
    perm = study_level_permutation_test(G_knn, D_aitch, meta, obs, n_perm=N_PERM, seed=RANDOM_SEED)

    # Leave-One-Study-Out (LOSO) sensitivity audit
    loso_rows = []
    for drop_s in sorted(meta["study_id"].unique()):
        keep = studies != drop_s
        sub_D = D_aitch[np.ix_(keep, keep)]
        sub_b = biomes[keep]
        sub_s = studies[keep]
        sub_G = build_cross_study_knn_graph(sub_D, sub_s, k=KNN_K)
        res_loso = compute_corridor_bridge_scores(sub_G, sub_D, sub_b, sub_s)
        drop_biome = meta.loc[meta["study_id"] == drop_s, "biome"].iloc[0]
        loso_rows.append({
            "dropped_study": drop_s,
            "dropped_biome": drop_biome,
            "ww_betweenness": round(res_loso["btwn_by_biome"]["wastewater"], 5),
            "fw_betweenness": round(res_loso["btwn_by_biome"]["freshwater"], 5),
            "geo_ww_gut_fw_gain": round(res_loso["geo_ww_gut_fw"], 3),
        })
    loso_df = pd.DataFrame(loso_rows)
    loso_df.to_csv(os.path.join(OUT_DIR, "loso_sensitivity_audit.tsv"), sep="\t", index=False)

    print("[4/5] Partitioning Ubiquitous Generalists vs. Directional Corridor Markers...")
    taxa_df, med = partition_taxa_and_mediation(rel_df, meta, prev_thresh=0.10)
    taxa_df.to_csv(os.path.join(OUT_DIR, "taxa_corridor_classification.tsv"), sep="\t", index=False)

    print("\n" + "=" * 74)
    print("  CORRIDOR BRIDGE SUMMARY (Cross-Study Aitchison Space)")
    print("=" * 74)
    print("  1. Gut <-> Ag. Soil Shortest-Path Betweenness Centrality:")
    for b in BIOME_ORDER:
        print(f"       {BIOME_LABELS[b]:14s}: {obs['btwn_by_biome'][b]:.5f}")
    print(f"     -> Transitional Bridge (WW + FW) Study-Level Perm p = {perm['p_trans_btwn']:.4f}")
    print(f"     -> Wastewater Alone Study-Level Perm              p = {perm['p_ww_btwn']:.4f}")
    print("  2. Geometric Bridge Gain (d_endpoints - mean distance through bridge):")
    print(f"       Wastewater bridging Gut <-> Freshwater : {obs['geo_ww_gut_fw']:+.2f} (perm p = {perm['p_geo_ww_fw']:.4f})")
    print(f"       Wastewater bridging Gut <-> Ag. Soil   : {obs['geo_ww_gut_soil']:+.2f}")
    print(f"       Freshwater bridging Gut <-> Ag. Soil   : {obs['geo_fw_gut_soil']:+.2f}")
    print("  3. Taxonomic Mediation (>=10% biome prevalence):")
    print(f"       Gut <-> Freshwater shared genera       : {med['n_gut_fw_shared']}")
    print(f"       Mediated via Wastewater                : {med['n_gut_fw_mediated_by_ww']} ({med['pct_gut_fw_mediated_by_ww']:.1f}% vs. {med['baseline_pct_fw_in_ww']:.1f}% FW baseline)")
    print(f"       Gut <-> Ag. Soil mediated via WW/FW    : {med['pct_gut_soil_mediated_by_trans']:.1f}% (n={med['n_gut_soil_shared']})")
    print("=" * 74)

    print("\n[5/5] Generating publication-ready figures in ./results/ ...")
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.size"] = 10.5

    # --- FIGURE 1: Aitchison PCoA with Corridor Trajectory ---
    coords, var_exp = classical_pcoa(D_aitch, n_components=2)
    meta["PC1"] = coords[:, 0]
    meta["PC2"] = coords[:, 1]
    meta.to_csv(os.path.join(OUT_DIR, "pcoa_sample_coordinates.tsv"), sep="\t", index=False)

    fig, ax = plt.subplots(figsize=(8.8, 6.5))
    centroids = {}
    for b in BIOME_ORDER:
        sub = meta[meta["biome"] == b]
        c = BIOME_COLORS[b]
        draw_ellipse(sub["PC1"].values, sub["PC2"].values, ax, c)
        ax.scatter(
            sub["PC1"], sub["PC2"], c=c, s=42, alpha=0.78,
            edgecolors="black", linewidth=0.5, label=f"{BIOME_LABELS[b]} (n={len(sub)})", zorder=3
        )
        centroids[b] = (sub["PC1"].mean(), sub["PC2"].mean())

    # Overlay hypothesized corridor trajectory connecting biome centroids
    cx = [centroids[b][0] for b in BIOME_ORDER]
    cy = [centroids[b][1] for b in BIOME_ORDER]
    ax.plot(cx, cy, color="black", lw=2.2, ls="-", zorder=4, label="Corridor Centroid Path")
    for b in BIOME_ORDER:
        ax.scatter(*centroids[b], c=BIOME_COLORS[b], s=180, marker="D", edgecolors="black", lw=1.6, zorder=5)

    ax.set_xlabel(f"PC1 ({var_exp[0]:.1f}% variance explained)", fontweight="bold")
    ax.set_ylabel(f"PC2 ({var_exp[1]:.1f}% variance explained)", fontweight="bold")
    ax.set_title(
        f"Aitchison PCoA Across the 4-Biome Ecological Corridor\n"
        f"(PERMANOVA $R^2_{{biome}}$ = {r2_biome_aitch:.2f}, $R^2_{{study}}$ = {r2_study_aitch:.2f})",
        fontweight="bold", pad=10
    )
    ax.legend(frameon=True, loc="best")
    sns.despine(ax=ax)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "Fig1_Corridor_PCoA.pdf"), dpi=300)
    plt.close()

    # --- FIGURE 2: Cross-Study Distance Matrix & Study-Level Permutation Null ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))

    disp_mat = bdist_aitch.copy()
    disp_mat.index = [BIOME_LABELS[b] for b in disp_mat.index]
    disp_mat.columns = [BIOME_LABELS[b] for b in disp_mat.columns]
    sns.heatmap(
        disp_mat, annot=True, fmt=".1f", cmap="YlGnBu_r", linewidths=0.8,
        cbar_kws={"label": "Mean Cross-Study Aitchison Distance"}, ax=ax1
    )
    ax1.set_title("A. Cross-Study Pairwise Biome Distance", fontweight="bold", pad=10)

    ax2.hist(perm["null_trans_btwn"], bins=30, color="#bdbdbd", edgecolor="white", alpha=0.85,
             label="Study-Level Null (1,000 perms)")
    ax2.axvline(obs["transitional_btwn"], color="#d95f02", lw=2.6, ls="--",
                label=f"Observed WW+FW Bridge ({obs['transitional_btwn']:.4f}\np = {perm['p_trans_btwn']:.4f})")
    ax2.set_xlabel("Mean Transitional Betweenness Centrality (Gut ↔ Soil Paths)", fontweight="bold")
    ax2.set_ylabel("Permutation Count", fontweight="bold")
    ax2.set_title("B. Leak-Free Study-Level Permutation Audit", fontweight="bold", pad=10)
    ax2.legend(loc="best", frameon=True)
    sns.despine(ax=ax2)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "Fig2_Distance_And_Permutation_Null.pdf"), dpi=300)
    plt.close()

    # --- FIGURE 3: Top Directional Corridor Bridge Genera Heatmap ---
    bridge_taxa = taxa_df[
        taxa_df["category"].isin(["Directional Corridor Bridge", "Transitional-Peaking Bridge"])
    ].sort_values(by="bridge_log2_enrichment", ascending=False).head(20)

    if not bridge_taxa.empty:
        hm = bridge_taxa.set_index("genus")[
            ["prev_human_gut", "prev_wastewater", "prev_freshwater", "prev_agricultural_soil"]
        ]
        hm.columns = [BIOME_LABELS[b] for b in BIOME_ORDER]
        fig, ax = plt.subplots(figsize=(8.5, 7.0))
        sns.heatmap(
            hm * 100.0, annot=True, fmt=".0f", cmap="magma_r", linewidths=0.5,
            cbar_kws={"label": "Sample Prevalence (%)"}, ax=ax
        )
        ax.set_title("Top 20 Corridor Bridge Genera (Prevalence Across Gradient)", fontweight="bold", pad=10)
        ax.set_ylabel("Phylum | Genus", fontweight="bold")
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, "Fig3_Top_Bridge_Genera.pdf"), dpi=300)
        plt.close()

    print("Done! All tables and PDFs saved in ./results/")


if __name__ == "__main__":
    main()