#!/usr/bin/env python3
"""224px OC-UPGMA: K_micro=5000, oracle K at 4 levels, 5 seeds."""
import json, os, time, numpy as np, pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import pdist

BASE = "<CRESCO8_ROOT>/PFS/ltmp/C5_EVALUATION"
EMB = f"{BASE}/224px_resolution_control/cls_embeddings_224px.npy"
PATHS = f"{BASE}/00_embeddings/dinov3_7b_ssl_v2.3_512px/paths.json"
CSV = f"{BASE}/00_embeddings/metadata/species_order_mapping_dual_taxonomy.csv"
OUT = f"{BASE}/224px_resolution_control/eval_224px_oc_upgma_v1.json"

SEEDS = [42, 123, 456, 789, 2024]
K_MICRO = 5000
ORACLE_K = {"order": 68, "family": 252, "genus": 982, "species": 2540}

print("Loading embeddings...", flush=True)
t0 = time.time()
emb = np.load(EMB)
assert emb.shape == (391374, 4096)
norms = np.linalg.norm(emb[:1000], axis=1)
assert np.allclose(norms, 1.0, atol=0.01), f"Not L2-normalized, mean norm={norms.mean():.4f}"

with open(PATHS) as f:
    paths = json.load(f)
species_labels = np.array([os.path.basename(os.path.dirname(p)) for p in paths])

mapping = pd.read_csv(CSV)
sp2order = dict(zip(mapping["Species"], mapping["Order_BetancurR2017"]))
sp2family = dict(zip(mapping["Species"], mapping["Family_Updated"]))
sp2genus = dict(zip(mapping["Species"], mapping["Genus"]))

gt = {
    "order":   np.array([sp2order.get(s, "UNK") for s in species_labels]),
    "family":  np.array([sp2family.get(s, "UNK") for s in species_labels]),
    "genus":   np.array([sp2genus.get(s, "UNK") for s in species_labels]),
    "species": species_labels,
}
print(f"Loaded in {time.time()-t0:.1f}s", flush=True)

results = {level: {"nmis": [], "aris": []} for level in ORACLE_K}

for seed in SEEDS:
    t1 = time.time()
    print(f"\n--- seed={seed} ---", flush=True)

    km = MiniBatchKMeans(n_clusters=K_MICRO, random_state=seed, batch_size=10000,
                         n_init=3, max_iter=300, init="k-means++")
    micro = km.fit_predict(emb)
    centroids = km.cluster_centers_
    print(f"  Overclustering: {time.time()-t1:.0f}s", flush=True)

    t2 = time.time()
    dists = pdist(centroids, metric="cosine")
    Z = linkage(dists, method="average")
    print(f"  Linkage: {time.time()-t2:.0f}s", flush=True)

    for level, K in ORACLE_K.items():
        cut = fcluster(Z, t=K, criterion="maxclust")
        pred = cut[micro]
        nmi = float(normalized_mutual_info_score(gt[level], pred, average_method="arithmetic"))
        ari = float(adjusted_rand_score(gt[level], pred))
        results[level]["nmis"].append(nmi)
        results[level]["aris"].append(ari)
        print(f"  {level:8s} K={K:5d} NMI={nmi:.4f} ARI={ari:.4f}", flush=True)

    print(f"  seed total: {time.time()-t1:.0f}s", flush=True)

output = {"experiment": "224px OC-UPGMA", "K_micro": K_MICRO, "seeds": SEEDS}
for level, K in ORACLE_K.items():
    n, a = results[level]["nmis"], results[level]["aris"]
    output[level] = {
        "K": K,
        "nmi_mean": float(np.mean(n)), "nmi_std": float(np.std(n)),
        "ari_mean": float(np.mean(a)), "ari_std": float(np.std(a)),
        "nmi_seeds": n, "ari_seeds": a,
    }
output["total_time_s"] = time.time() - t0

with open(OUT, "w") as f:
    json.dump(output, f, indent=2)

print(f"\nSaved to {OUT}", flush=True)
print(f"\n{'Level':10s} {'NMI':>14s} {'ARI':>14s}")
for level in ["order", "family", "genus", "species"]:
    d = output[level]
    print(f"{level:10s} {d['nmi_mean']:.4f}±{d['nmi_std']:.4f}  {d['ari_mean']:.4f}±{d['ari_std']:.4f}")
print(f"Total: {(time.time()-t0)/60:.1f} min", flush=True)