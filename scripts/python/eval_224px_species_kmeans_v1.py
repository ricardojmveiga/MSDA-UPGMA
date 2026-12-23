#!/usr/bin/env python3
"""224px Species K-Means: K=2540, 5 seeds, NMI/ARI."""
import json, os, time, numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score

BASE = "<CRESCO8_ROOT>/PFS/ltmp/C5_EVALUATION"
EMB = f"{BASE}/224px_resolution_control/cls_embeddings_224px.npy"
PATHS = f"{BASE}/00_embeddings/dinov3_7b_ssl_v2.3_512px/paths.json"
OUT = f"{BASE}/224px_resolution_control/eval_224px_species_kmeans_v1.json"

SEEDS = [42, 123, 456, 789, 2024]
K = 2540

print("Loading embeddings...", flush=True)
t0 = time.time()
emb = np.load(EMB)
assert emb.shape == (391374, 4096), f"Bad shape: {emb.shape}"
print(f"  Loaded in {time.time()-t0:.1f}s", flush=True)

with open(PATHS) as f:
    paths = json.load(f)
gt = np.array([os.path.basename(os.path.dirname(p)) for p in paths])
assert len(gt) == emb.shape[0]
print(f"  {len(set(gt))} species", flush=True)

nmis, aris = [], []
for seed in SEEDS:
    t1 = time.time()
    km = MiniBatchKMeans(n_clusters=K, random_state=seed, batch_size=10000,
                         n_init=10, max_iter=300, init="k-means++")
    pred = km.fit_predict(emb)
    nmi = float(normalized_mutual_info_score(gt, pred, average_method="arithmetic"))
    ari = float(adjusted_rand_score(gt, pred))
    nmis.append(nmi)
    aris.append(ari)
    print(f"  seed={seed}: NMI={nmi:.4f} ARI={ari:.4f} ({time.time()-t1:.0f}s)", flush=True)

result = {
    "experiment": "224px Species K-Means",
    "K": K, "seeds": SEEDS,
    "nmi_mean": float(np.mean(nmis)), "nmi_std": float(np.std(nmis)),
    "ari_mean": float(np.mean(aris)), "ari_std": float(np.std(aris)),
    "nmi_seeds": nmis, "ari_seeds": aris,
    "total_time_s": time.time() - t0,
}

with open(OUT, "w") as f:
    json.dump(result, f, indent=2)
print(f"\nSaved to {OUT}", flush=True)
print(f"NMI={np.mean(nmis):.4f}±{np.std(nmis):.4f}  ARI={np.mean(aris):.4f}±{np.std(aris):.4f}", flush=True)
print(f"Total: {(time.time()-t0)/60:.1f} min", flush=True)