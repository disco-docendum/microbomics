#!/usr/bin/env python3
"""
Comprehensive leak-free validation and presentation figures for the
4-Biome Microbial Ecological Corridor (Human Gut <-> Wastewater <-> Freshwater <-> Ag. Soil)

Checks performed:
1. Fisher's exact test & Odds Ratio for wastewater taxonomic mediation (5%, 10%, 20% prev)
2. Generalist-exclusion sensitivity test across Aitchison, Bray-Curtis, and Jaccard
3. Squared-distance (d^2) cross-study k-NN betweenness sweep (k = 5, 10, 15, 20) + study-level perms
4. Asymmetric containment and NNLS source-sink biome mixing
5. Study-colored PCoA diagnostic and 4-biome intersection/mediation figures
"""

import os
import itertools
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.spatial.distance import pdist, squareform
from scipy.stats import fisher_exact
from scipy.optimize import nnls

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

N_PERM = 1000
RANDOM_SEED = 42


def classical_pcoa(dist_mat: np.ndarray, n_components: int = 2):
    n = dist_mat.shape[0]
    D2 = dist_mat ** 2
    H = np.eye(n) - np.ones((n, n)) / n
    B = -0.5 * (H @ D2 @ H)
    eigvals, eigvecs = np.linalg.eigh(B)
    idx = np.argsort(eigvals)[::-1]
    eigvals, eigvecs = eigvals[idx], eigvecs[:, idx]
    pos_total = np.sum(eigvals[eigvals > 0])
    coords = eigvecs[:, :n_components] * np.sqrt(np.maximum(eigvals[:n_components], 0.0))
    var_exp = (np.maximum(eigvals[:n_components], 0.0) / pos_total) * 100.0
    return coords, var_exp


def cross_study_biome_distances(dist_mat: np.ndarray, biomes: np.ndarray, studies: np.ndarray) -> pd.DataFrame:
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


def compute_bridge_gains(bdist: pd.DataFrame) -> dict:
    d_gs = bdist.loc["human_gut", "agricultural_soil"]
    d_gf = bdist.loc["human_gut", "freshwater"]
    return {
    "d_gut_soil": float(d_gs),
    "d_gut_ww": float(bdist.loc["human_gut", "wastewater"]),
    "d_ww_fw": float(bdist.loc["wastewater", "freshwater"]),
    "d_ww_soil": float(bdist.loc["wastewater", "agricultural_soil"]),
    "ww_gain_gut_fw": float(d_gf - 0.5 * (bdist.loc["human_gut", "wastewater"] + bdist.loc["wastewater", "freshwater"])),
    "ww_gain_gut_soil": float(d_gs - 0.5 * (bdist.loc["human_gut", "wastewater"] + bdist.loc["wastewater", "agricultural_soil"])),
    "fw_gain_gut_soil": float(d_gs - 0.5 * (bdist.loc["human_gut", "freshwater"] + bdist.loc["freshwater", "agricultural_soil"])),
    }


def build_squared_knn_graph(dist_mat: np.ndarray, studies: np.ndarray, k: int = 10) -> nx.Graph:
    """
    Cross-study k-NN graph with SQUARED edge weights (d^2).
    Using d^2 penalizes long direct jumps across distant biomes so shortest paths
    genuinely reflect manifold stepping-stone corridors rather than Euclidean shortcuts.
    """
    n = dist_mat.shape[0]
    G = nx.Graph()
    G.add_nodes_from(range(n))
    for i in range(n):
        d_row = dist_mat[i].copy()
        d_row[studies == studies[i]] = np.inf
        for j in np.argsort(d_row)[:k]:
            if np.isfinite(d_row[j]):
                w = float(d_row[j] ** 2)
                if not G.has_edge(i, j) or w < G[i][j]["weight"]:
                    G.add_edge(i, j, weight=w)
    return G


def subset_betweenness_by_biome(G: nx.Graph, biomes: np.ndarray) -> dict:
    gut_nodes = np.where(biomes == "human_gut")[0].tolist()
    soil_nodes = np.where(biomes == "agricultural_soil")[0].tolist()
    btwn = nx.betweenness_centrality_subset(
        G, sources=gut_nodes, targets=soil_nodes, normalized=True, weight="weight"
    )
    return {
        b: float(np.mean([btwn[i] for i in np.where(biomes == b)[0]]))
        for b in BIOME_ORDER
    }


def study_level_perm_test_d2(G: nx.Graph, dist_mat: np.ndarray, meta: pd.DataFrame, n_perm: int = 1000, seed: int = 42):
    rng = np.random.default_rng(seed)
    study_df = meta[["study_id", "biome"]].drop_duplicates().reset_index(drop=True)
    s_ids = study_df["study_id"].values
    orig_b = study_df["biome"].values
    sample_studies = meta["study_id"].values
    obs_biomes = meta["biome"].values

    obs_btwn = subset_betweenness_by_biome(G, obs_biomes)
    obs_trans = 0.5 * (obs_btwn["wastewater"] + obs_btwn["freshwater"])
    obs_gains = compute_bridge_gains(cross_study_biome_distances(dist_mat, obs_biomes, sample_studies))

    null_ww_b = np.zeros(n_perm)
    null_trans_b = np.zeros(n_perm)
    null_ww_gain_gs = np.zeros(n_perm)

    for p in range(n_perm):
        perm_map = dict(zip(s_ids, rng.permutation(orig_b)))
        p_biomes = np.array([perm_map[s] for s in sample_studies])
        pb = subset_betweenness_by_biome(G, p_biomes)
        null_ww_b[p] = pb["wastewater"]
        null_trans_b[p] = 0.5 * (pb["wastewater"] + pb["freshwater"])
        pg = compute_bridge_gains(cross_study_biome_distances(dist_mat, p_biomes, sample_studies))
        null_ww_gain_gs[p] = pg["ww_gain_gut_soil"]

    return {
        "obs_btwn": obs_btwn,
        "obs_trans": obs_trans,
        "obs_ww_gain_gs": obs_gains["ww_gain_gut_soil"],
        "p_ww_btwn": float((np.sum(null_ww_b >= obs_btwn["wastewater"]) + 1) / (n_perm + 1)),
        "p_trans_btwn": float((np.sum(null_trans_b >= obs_trans) + 1) / (n_perm + 1)),
        "p_ww_gain_gs": float((np.sum(null_ww_gain_gs >= obs_gains["ww_gain_gut_soil"]) + 1) / (n_perm + 1)),
        "null_ww_gain_gs": null_ww_gain_gs,
    }


def fisher_mediation_audit(rel_df: pd.DataFrame, biomes: np.ndarray, thresholds=(0.05, 0.10, 0.20)):
    """Formal one-sided Fisher's exact tests for Wastewater & Transitional mediation."""
    rows = []
    for thr in thresholds:
        prev = pd.DataFrame({
            b: (rel_df.loc[biomes == b] > 0).mean(axis=0) for b in BIOME_ORDER
        })
        pres = prev >= thr

        # Test 1: Among Freshwater genera, are Gut-shared genera enriched in Wastewater?
        fw = pres["freshwater"]
        a = int((fw & pres["human_gut"] & pres["wastewater"]).sum())
        b = int((fw & pres["human_gut"] & ~pres["wastewater"]).sum())
        c = int((fw & ~pres["human_gut"] & pres["wastewater"]).sum())
        d = int((fw & ~pres["human_gut"] & ~pres["wastewater"]).sum())
        or_fw, p_fw = fisher_exact([[a, b], [c, d]], alternative="greater")

        # Test 2: Among Ag. Soil genera, are Gut-shared genera enriched in Wastewater OR Freshwater?
        soil = pres["agricultural_soil"]
        trans = pres["wastewater"] | pres["freshwater"]
        a2 = int((soil & pres["human_gut"] & trans).sum())
        b2 = int((soil & pres["human_gut"] & ~trans).sum())
        c2 = int((soil & ~pres["human_gut"] & trans).sum())
        d2 = int((soil & ~pres["human_gut"] & ~trans).sum())
        or_soil, p_soil = fisher_exact([[a2, b2], [c2, d2]], alternative="greater")

        rows.append({
            "prev_threshold": thr,
            "gut_fw_shared": a + b,
            "gut_fw_via_ww": a,
            "pct_gut_fw_via_ww": round(100.0 * a / max(1, a + b), 1),
            "baseline_fw_in_ww_pct": round(100.0 * (a + c) / max(1, a + b + c + d), 1),
            "fisher_OR_gut_fw": round(float(or_fw), 2),
            "fisher_p_gut_fw": p_fw,
            "gut_soil_shared": a2 + b2,
            "gut_soil_via_trans": a2,
            "pct_gut_soil_via_trans": round(100.0 * a2 / max(1, a2 + b2), 1),
            "baseline_soil_in_trans_pct": round(100.0 * (a2 + c2) / max(1, a2 + b2 + c2 + d2), 1),
            "fisher_OR_gut_soil": round(float(or_soil), 2),
            "fisher_p_gut_soil": p_soil,
        })
    return pd.DataFrame(rows)


def compute_4biome_intersections(rel_df: pd.DataFrame, biomes: np.ndarray, thr: float = 0.10):
    """Exact counts of genera in all 15 non-empty biome presence intersections."""
    prev = pd.DataFrame({b: (rel_df.loc[biomes == b] > 0).mean(axis=0) for b in BIOME_ORDER})
    pres = prev >= thr

    adjacent_combos = {
        ("human_gut", "wastewater"),
        ("wastewater", "freshwater"),
        ("freshwater", "agricultural_soil"),
        ("human_gut", "wastewater", "freshwater"),
        ("wastewater", "freshwater", "agricultural_soil"),
    }
    non_adjacent_combos = {
        ("human_gut", "freshwater"),
        ("human_gut", "agricultural_soil"),
        ("wastewater", "agricultural_soil"),
        ("human_gut", "wastewater", "agricultural_soil"),
        ("human_gut", "freshwater", "agricultural_soil"),
    }

    records = []
    for r in range(1, 5):
        for combo in itertools.combinations(BIOME_ORDER, r):
            in_mask = np.ones(len(pres), dtype=bool)
            for b in BIOME_ORDER:
                in_mask &= pres[b].values if b in combo else ~pres[b].values
            count = int(in_mask.sum())
            if r == 1:
                ctype = "Biome Specialist"
            elif r == 4:
                ctype = "All 4 Biomes (Core/Ubiquitous)"
            elif combo in adjacent_combos:
                ctype = "Adjacent Corridor Step"
            else:
                ctype = "Non-Adjacent Jump"
            label = " ∩ ".join(BIOME_LABELS[b] for b in combo)
            records.append({"intersection": label, "k_biomes": r, "type": ctype, "n_genera": count})

    return pd.DataFrame(records).sort_values(by="n_genera", ascending=False)


def main():
    print("[1/5] Loading processed corridor matrices...")
    meta = pd.read_csv(os.path.join(PROC_DIR, "sample_metadata.tsv"), sep="\t")
    if "sample_id" not in meta.columns and "index" in meta.columns:
        meta = meta.rename(columns={"index": "sample_id"})

    clr_df = pd.read_csv(os.path.join(PROC_DIR, "genus_clr.tsv"), sep="\t", index_col=0).loc[meta["sample_id"]]
    rel_df = pd.read_csv(os.path.join(PROC_DIR, "genus_rel_abundance.tsv"), sep="\t", index_col=0).loc[meta["sample_id"]]
    biomes = meta["biome"].values
    studies = meta["study_id"].values

    # Check read-depth correlation with PC1 to verify whether CLR artifact is fixed
    D_aitch = squareform(pdist(clr_df.values, metric="euclidean"))
    coords, var_exp = classical_pcoa(D_aitch, n_components=2)
    meta["PC1"], meta["PC2"] = coords[:, 0], coords[:, 1]
    r_depth = float(np.corrcoef(meta["PC1"], np.log10(meta["assigned_reads"]))[0, 1])
    print(f"      Samples: {len(meta)} | Studies: {meta['study_id'].nunique()} | Genera: {clr_df.shape[1]}")
    print(f"      Diagnostic check: r(PC1, log10_reads) = {r_depth:+.3f}")

    # ------------------------------------------------------------------
    # CHECK 1: Formal Fisher's Exact Test across prevalence thresholds
    # ------------------------------------------------------------------
    print("\n[2/5] Running Fisher's Exact Tests for Wastewater & Transitional Mediation...")
    fisher_df = fisher_mediation_audit(rel_df, biomes, thresholds=(0.05, 0.10, 0.20))
    fisher_df.to_csv(os.path.join(OUT_DIR, "validation_fisher_mediation.tsv"), sep="\t", index=False)
    print(fisher_df[[
        "prev_threshold", "pct_gut_fw_via_ww", "baseline_fw_in_ww_pct",
        "fisher_OR_gut_fw", "fisher_p_gut_fw", "fisher_OR_gut_soil", "fisher_p_gut_soil"
    ]].to_string(index=False))

    # ------------------------------------------------------------------
    # CHECK 2: Generalist-Exclusion & Multi-Metric Sensitivity Audit
    # ------------------------------------------------------------------
    print("\n[3/5] Running Generalist-Exclusion & Multi-Metric (Aitchison / Bray-Curtis / Jaccard) Audit...")
    prev_10 = pd.DataFrame({b: (rel_df.loc[biomes == b] > 0).mean(axis=0) for b in BIOME_ORDER}) >= 0.10
    mean_by_b = pd.DataFrame({b: rel_df.loc[biomes == b].mean(axis=0) for b in BIOME_ORDER})
    fold_range = mean_by_b.max(axis=1) / np.maximum(mean_by_b.min(axis=1), 1e-7)
    is_ubiq_gen = (prev_10.sum(axis=1) == 4) & (fold_range < 10.0)
    is_all4 = (prev_10.sum(axis=1) == 4)

    sens_rows = []
    for subset_name, mask in [
        ("All Genera", np.ones(clr_df.shape[1], dtype=bool)),
        ("Exclude Ubiquitous Generalists", ~is_ubiq_gen.values),
        ("Exclude All 4-Biome Core Genera", ~is_all4.values),
    ]:
        sub_clr = clr_df.loc[:, mask].values
        sub_rel = rel_df.loc[:, mask].values
        # Re-close relative abundance for Bray-Curtis & binary for Jaccard
        row_sums = sub_rel.sum(axis=1, keepdims=True)
        sub_rel_closed = np.divide(sub_rel, np.maximum(row_sums, 1e-12))
        sub_bin = (sub_rel > 0).astype(int)

        for mname, D_m in [
            ("Aitchison", squareform(pdist(sub_clr, metric="euclidean"))),
            ("Bray-Curtis", squareform(pdist(sub_rel_closed, metric="braycurtis"))),
            ("Jaccard", squareform(pdist(sub_bin, metric="jaccard"))),
        ]:
            bdist = cross_study_biome_distances(D_m, biomes, studies)
            gains = compute_bridge_gains(bdist)
            sens_rows.append({
                "feature_set": subset_name,
                "n_genera": int(mask.sum()),
                "metric": mname,
                "ww_gain_gut_fw": round(gains["ww_gain_gut_fw"], 4),
                "ww_gain_gut_soil": round(gains["ww_gain_gut_soil"], 4),
                "fw_gain_gut_soil": round(gains["fw_gain_gut_soil"], 4),
                "d_gut_soil": round(gains["d_gut_soil"], 4),
            })

    sens_df = pd.DataFrame(sens_rows)
    sens_df.to_csv(os.path.join(OUT_DIR, "validation_generalist_and_metrics.tsv"), sep="\t", index=False)
    print(sens_df.to_string(index=False))

    # ------------------------------------------------------------------
    # CHECK 3: Squared-Distance (d^2) k-NN Sweep & Study-Level Permutation
    # ------------------------------------------------------------------
    print("\n[4/5] Running Squared-Distance (d^2) k-NN Betweenness Sweep (k = 5, 10, 15, 20)...")
    k_rows = []
    perm_k10 = None
    for k_val in (5, 10, 15, 20):
        G_sq = build_squared_knn_graph(D_aitch, studies, k=k_val)
        btwn = subset_betweenness_by_biome(G_sq, biomes)
        row = {
            "k": k_val,
            "btwn_human_gut": round(btwn["human_gut"], 5),
            "btwn_wastewater": round(btwn["wastewater"], 5),
            "btwn_freshwater": round(btwn["freshwater"], 5),
            "btwn_ag_soil": round(btwn["agricultural_soil"], 5),
        }
        if k_val == 10:
            perm_k10 = study_level_perm_test_d2(G_sq, D_aitch, meta, n_perm=N_PERM, seed=RANDOM_SEED)
            row["p_ww_btwn_study_perm"] = round(perm_k10["p_ww_btwn"], 4)
            row["p_trans_btwn_study_perm"] = round(perm_k10["p_trans_btwn"], 4)
            row["p_ww_gain_gut_soil_perm"] = round(perm_k10["p_ww_gain_gs"], 4)
        k_rows.append(row)

    k_df = pd.DataFrame(k_rows)
    k_df.to_csv(os.path.join(OUT_DIR, "validation_knn_d2_sweep.tsv"), sep="\t", index=False)
    print(k_df.to_string(index=False))

    # ------------------------------------------------------------------
    # CHECK 4: Asymmetric Containment & NNLS Source-Sink Mixing
    # ------------------------------------------------------------------
    cont_mat = pd.DataFrame(index=BIOME_ORDER, columns=BIOME_ORDER, dtype=float)
    nnls_mat = pd.DataFrame(0.0, index=BIOME_ORDER, columns=BIOME_ORDER)
    for b1 in BIOME_ORDER:
        s1 = set(prev_10.index[prev_10[b1]])
        for b2 in BIOME_ORDER:
            s2 = set(prev_10.index[prev_10[b2]])
            # Fraction of b1's genera found in b2: |b1 ∩ b2| / |b1|
            cont_mat.loc[b1, b2] = round(100.0 * len(s1 & s2) / max(1, len(s1)), 1)

        # NNLS: model b1's mean genus profile as a non-negative mixture of the other 3 biomes
        sources = [b for b in BIOME_ORDER if b != b1]
        coef, _ = nnls(mean_by_b[sources].values, mean_by_b[b1].values)
        coef_pct = 100.0 * coef / max(1e-12, coef.sum())
        for s_b, val in zip(sources, coef_pct):
            nnls_mat.loc[b1, s_b] = round(float(val), 1)

    cont_mat.to_csv(os.path.join(OUT_DIR, "validation_asymmetric_containment.tsv"), sep="\t")
    nnls_mat.to_csv(os.path.join(OUT_DIR, "validation_nnls_source_sink.tsv"), sep="\t")
    print("\nAsymmetric Taxonomic Containment (% of Row biome genera found in Column biome):")
    print(cont_mat.to_string())
    print("\nNNLS Source-Sink Profile Mixing (% contribution of Column biome to Row biome):")
    print(nnls_mat.to_string())

    # ------------------------------------------------------------------
    # FIGURES: Study-Colored PCoA + 4-Biome Overlap & Mediation Summary
    # ------------------------------------------------------------------
    print("\n[5/5] Generating Fig4_Study_Diagnostics.pdf and Fig5_Mediation_And_Overlap.pdf ...")
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.size"] = 10

    # --- FIGURE 4: Study-Colored PCoA Diagnostic & Study-Level Null for WW Bridge Gain ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.8))
    markers = ["o", "s", "^", "D", "v", "P"]

    for b in BIOME_ORDER:
        sub_b = meta[meta["biome"] == b]
        b_studies = sorted(sub_b["study_id"].unique())
        for idx_s, sid in enumerate(b_studies):
            sub_s = sub_b[sub_b["study_id"] == sid]
            ax1.scatter(
                sub_s["PC1"], sub_s["PC2"],
                c=BIOME_COLORS[b], marker=markers[idx_s % len(markers)],
                s=48, alpha=0.82, edgecolors="black", lw=0.5,
                label=f"{BIOME_LABELS[b]}: {sid} (n={len(sub_s)})"
            )
    ax1.set_xlabel(f"PC1 ({var_exp[0]:.1f}% var | r_depth={r_depth:+.2f})", fontweight="bold")
    ax1.set_ylabel(f"PC2 ({var_exp[1]:.1f}% var)", fontweight="bold")
    ax1.set_title("A. Study-Resolved Aitchison PCoA (Batch & Edge-Case Audit)", fontweight="bold")
    ax1.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8, frameon=True)
    sns.despine(ax=ax1)

    ax2.hist(perm_k10["null_ww_gain_gs"], bins=28, color="#bdbdbd", edgecolor="white", alpha=0.88,
             label="Study-Level Null (1,000 perms)")
    ax2.axvline(perm_k10["obs_ww_gain_gs"], color="#7570b3", lw=2.6, ls="--",
                label=f"Observed WW Gain (+{perm_k10['obs_ww_gain_gs']:.2f})\nStudy-perm p = {perm_k10['p_ww_gain_gs']:.4f}")
    ax2.set_xlabel("Wastewater Geometric Bridge Gain (Gut ↔ Ag. Soil)", fontweight="bold")
    ax2.set_ylabel("Permutation Count", fontweight="bold")
    ax2.set_title("B. Study-Level Permutation Test: Wastewater Bridge Gain", fontweight="bold")
    ax2.legend(loc="best", frameon=True)
    sns.despine(ax=ax2)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "Fig4_Study_Diagnostics.pdf"), dpi=300, bbox_inches="tight")
    plt.close()

    # --- FIGURE 5: 4-Biome Intersections (Adjacent vs Non-Adjacent) and Asymmetric Containment ---
    inter_df = compute_4biome_intersections(rel_df, biomes, thr=0.10)
    inter_df.to_csv(os.path.join(OUT_DIR, "validation_4biome_intersections.tsv"), sep="\t", index=False)

    # Focus bar plot on multi-biome intersections (2, 3, or 4 biomes)
    multi = inter_df[inter_df["k_biomes"] >= 2].sort_values(by="n_genera", ascending=True)
    type_palette = {
        "Adjacent Corridor Step": "#1b9e77",
        "Non-Adjacent Jump": "#d95f02",
        "All 4 Biomes (Core/Ubiquitous)": "#7570b3",
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.8))
    bar_colors = [type_palette[t] for t in multi["type"]]
    ax1.barh(multi["intersection"], multi["n_genera"], color=bar_colors, edgecolor="black", lw=0.7)
    for idx_r, (_, row) in enumerate(multi.iterrows()):
        ax1.text(row["n_genera"] + 0.6, idx_r, str(row["n_genera"]), va="center", fontsize=9, fontweight="bold")
    ax1.set_xlabel("Number of Shared Genera (>=10% Biome Prevalence)", fontweight="bold")
    ax1.set_title("A. Multi-Biome Sharing: Adjacent Corridor Steps vs. Jumps", fontweight="bold")
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=c, edgecolor="black") for c in type_palette.values()]
    ax1.legend(handles, type_palette.keys(), loc="lower right", frameon=True, fontsize=8.8)
    sns.despine(ax=ax1)

    disp_cont = cont_mat.copy()
    disp_cont.index = [BIOME_LABELS[b] for b in BIOME_ORDER]
    disp_cont.columns = [BIOME_LABELS[b] for b in BIOME_ORDER]
    sns.heatmap(
        disp_cont, annot=True, fmt=".1f", cmap="YlOrRd", linewidths=0.8,
        cbar_kws={"label": "% of Row Biome Genera Present in Column Biome"}, ax=ax2
    )
    ax2.set_title("B. Asymmetric Taxonomic Containment Across Corridor", fontweight="bold")
    ax2.set_xlabel("Target / Receiver Biome", fontweight="bold")
    ax2.set_ylabel("Source Biome", fontweight="bold")

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "Fig5_Mediation_And_Overlap.pdf"), dpi=300, bbox_inches="tight")
    plt.close()

    print("Done! All validation tables and figures saved in ./results/")


if __name__ == "__main__":
    main()
