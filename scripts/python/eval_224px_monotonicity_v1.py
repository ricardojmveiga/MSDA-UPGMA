#!/usr/bin/env python3
"""224px Monotonicity: bootstrap + permutation test on species centroids."""
import json, os, time, gc, numpy as np, pandas as pd
from collections import defaultdict

BASE = "<CRESCO8_ROOT>/PFS/ltmp/C5_EVALUATION"
EMB = f"{BASE}/224px_resolution_control/cls_embeddings_224px.npy"
PATHS = f"{BASE}/00_embeddings/dinov3_7b_ssl_v2.3_512px/paths.json"
CSV = f"{BASE}/00_embeddings/metadata/species_order_mapping_dual_taxonomy.csv"
OUT = f"{BASE}/224px_resolution_control/eval_224px_monotonicity_v1.json"

N_BOOT = 10000
N_PERM = 10000
GROUP_NAMES = ["same_genus", "same_family", "same_order", "diff_order"]

def cohens_d(g1, g2):
    n1, n2 = len(g1), len(g2)
    if n1 < 2 or n2 < 2:
        return 0.0
    m1, m2 = np.mean(g1), np.mean(g2)
    s1, s2 = np.var(g1, ddof=1), np.var(g2, ddof=1)
    sp = np.sqrt(((n1-1)*s1 + (n2-1)*s2) / (n1+n2-2))
    return float((m2-m1)/sp) if sp > 0 else 0.0

# === LOAD ===
print("Loading embeddings...", flush=True)
t0 = time.time()
emb = np.load(EMB)
assert emb.shape == (391374, 4096)

with open(PATHS) as f:
    paths = json.load(f)
species_labels = [os.path.basename(os.path.dirname(p)) for p in paths]

mapping = pd.read_csv(CSV)
known_species = set(mapping["Species"].tolist())
taxonomy = {row["Species"]: {"genus": row["Genus"], "family": row["Family_Updated"],
            "order": row["Order_BetancurR2017"]} for _, row in mapping.iterrows()}

# === SPECIES CENTROIDS ===
print("Computing species centroids...", flush=True)
t1 = time.time()
sp_idx = defaultdict(list)
for i, sp in enumerate(species_labels):
    if sp in known_species:
        sp_idx[sp].append(i)

sp_names = sorted(sp_idx.keys())
n_sp = len(sp_names)
centroids = np.zeros((n_sp, 4096), dtype=np.float32)
for i, sp in enumerate(sp_names):
    c = emb[sp_idx[sp]].mean(axis=0)
    norm = np.linalg.norm(c)
    centroids[i] = c / norm if norm > 0 else c
print(f"  {n_sp} species centroids in {time.time()-t1:.1f}s", flush=True)

# Free image embeddings
del emb; gc.collect()
print("  Image embeddings freed.", flush=True)

# === TAXONOMY IDs ===
genus_map, family_map, order_map = {}, {}, {}
genus_ids = np.zeros(n_sp, dtype=np.int32)
family_ids = np.zeros(n_sp, dtype=np.int32)
order_ids = np.zeros(n_sp, dtype=np.int32)
for i, sp in enumerate(sp_names):
    t = taxonomy[sp]
    g, fam, o = t["genus"], t["family"], t["order"]
    if g not in genus_map: genus_map[g] = len(genus_map)
    if fam not in family_map: family_map[fam] = len(family_map)
    if o not in order_map: order_map[o] = len(order_map)
    genus_ids[i] = genus_map[g]
    family_ids[i] = family_map[fam]
    order_ids[i] = order_map[o]

# === PAIRWISE COSINE DISTANCES ===
print("Computing pairwise cosine similarity...", flush=True)
t2 = time.time()
sim = centroids @ centroids.T
np.clip(sim, -1.0, 1.0, out=sim)
triu_i, triu_j = np.triu_indices(n_sp, k=1)
all_dists = (1.0 - sim[triu_i, triu_j]).astype(np.float32)
del sim; gc.collect()
n_pairs = len(all_dists)
print(f"  {n_pairs:,} pairs in {time.time()-t2:.1f}s", flush=True)

# === CLASSIFY PAIRS ===
same_g = genus_ids[triu_i] == genus_ids[triu_j]
same_f = family_ids[triu_i] == family_ids[triu_j]
same_o = order_ids[triu_i] == order_ids[triu_j]

group_arr = np.full(n_pairs, 3, dtype=np.int8)
group_arr[same_o & ~same_f] = 2
group_arr[same_f & ~same_g] = 1
group_arr[same_g] = 0

group_dists = {g: all_dists[group_arr == g] for g in range(4)}
for g in range(4):
    print(f"  {GROUP_NAMES[g]:15s}: {len(group_dists[g]):,} pairs", flush=True)

obs_means = [float(np.mean(group_dists[g])) for g in range(4)]
obs_mono = all(obs_means[i] < obs_means[i+1] for i in range(3))
print(f"\nObserved means: {[f'{m:.4f}' for m in obs_means]}", flush=True)
print(f"Monotonic: {obs_mono}", flush=True)

cd_vals = {}
for b, name in enumerate(["G→F", "F→O", "O→D"]):
    cd_vals[name] = cohens_d(group_dists[b], group_dists[b+1])
    print(f"Cohen's d ({name}): {cd_vals[name]:.4f}", flush=True)

# === BOOTSTRAP ===
print(f"\nBootstrap ({N_BOOT:,} resamples)...", flush=True)
rng = np.random.default_rng(42)
t3 = time.time()
n_mono_boot = 0
boot_means = np.zeros((N_BOOT, 4), dtype=np.float32)

for b in range(N_BOOT):
    if (b+1) % 2000 == 0:
        el = time.time()-t3
        print(f"  {b+1}/{N_BOOT} ({el:.0f}s, ETA {el/(b+1)*(N_BOOT-b-1):.0f}s)", flush=True)
    for g in range(4):
        n_g = len(group_dists[g])
        boot_means[b, g] = np.mean(group_dists[g][rng.integers(0, n_g, size=n_g)])
    if all(boot_means[b, i] < boot_means[b, i+1] for i in range(3)):
        n_mono_boot += 1

boot_pct = n_mono_boot / N_BOOT * 100
print(f"Bootstrap: {n_mono_boot}/{N_BOOT} ({boot_pct:.2f}%) in {time.time()-t3:.0f}s", flush=True)

ci = {}
for g in range(4):
    arr = boot_means[:, g]
    ci[GROUP_NAMES[g]] = {
        "observed": obs_means[g],
        "ci_lo": float(np.percentile(arr, 2.5)),
        "ci_hi": float(np.percentile(arr, 97.5)),
    }

cis_nonoverlap = all(ci[GROUP_NAMES[g]]["ci_hi"] < ci[GROUP_NAMES[g+1]]["ci_lo"] for g in range(3))
print(f"CIs non-overlapping: {cis_nonoverlap}", flush=True)

# === PERMUTATION TEST (batched for performance) ===
BATCH_SIZE = 100
n_batches = (N_PERM + BATCH_SIZE - 1) // BATCH_SIZE
print(f"\nPermutation test ({N_PERM:,}, batch_size={BATCH_SIZE})...", flush=True)
t4 = time.time()
n_mono_perm = 0
perm_diffs = np.zeros(N_PERM, dtype=np.float32)

done = 0
for batch_idx in range(n_batches):
    bs = min(BATCH_SIZE, N_PERM - done)

    # Generate batched permutations: (bs, n_sp) each
    pg_batch = np.array([rng.permutation(genus_ids) for _ in range(bs)])
    pf_batch = np.array([rng.permutation(family_ids) for _ in range(bs)])
    po_batch = np.array([rng.permutation(order_ids) for _ in range(bs)])

    # Vectorized boolean comparisons: (bs, n_pairs) each
    p_sg = pg_batch[:, triu_i] == pg_batch[:, triu_j]  # (bs, n_pairs)
    p_sf = pf_batch[:, triu_i] == pf_batch[:, triu_j]
    p_so = po_batch[:, triu_i] == po_batch[:, triu_j]

    del pg_batch, pf_batch, po_batch

    # Classify: 0=same_genus, 1=same_family, 2=same_order, 3=diff_order
    p_lab = np.full((bs, n_pairs), 3, dtype=np.int8)
    p_lab[p_so & ~p_sf] = 2
    p_lab[p_sf & ~p_sg] = 1
    p_lab[p_sg] = 0

    del p_sg, p_sf, p_so

    # Compute means per group for each permutation
    for k in range(bs):
        p_means = np.array([np.mean(all_dists[p_lab[k] == g]) if np.any(p_lab[k] == g) else 0.0
                            for g in range(4)])
        if all(p_means[i] < p_means[i+1] for i in range(3)):
            n_mono_perm += 1
        perm_diffs[done + k] = p_means[3] - p_means[0]

    del p_lab
    done += bs

    if (batch_idx + 1) % 10 == 0 or done == N_PERM:
        el = time.time() - t4
        eta = el / done * (N_PERM - done) if done > 0 else 0
        print(f"  {done}/{N_PERM} ({el:.0f}s, ETA {eta:.0f}s)", flush=True)

obs_diff = obs_means[3] - obs_means[0]
p_mono = (n_mono_perm + 1) / (N_PERM + 1)
p_diff = (np.sum(perm_diffs >= obs_diff) + 1) / (N_PERM + 1)
z_score = (obs_diff - float(np.mean(perm_diffs))) / float(np.std(perm_diffs)) if float(np.std(perm_diffs)) > 0 else float("inf")

print(f"Permutation done in {time.time()-t4:.0f}s", flush=True)
print(f"p_mono={p_mono:.6f}  p_diff={p_diff:.6f}  Z={z_score:.2f}", flush=True)
print(f"(512px ref: p_diff=0.0001, Z=165.19)", flush=True)

# === SAVE ===
result = {
    "experiment": "224px Monotonicity",
    "n_species": n_sp, "n_pairs": int(n_pairs),
    "observed": {"means": {GROUP_NAMES[g]: obs_means[g] for g in range(4)},
                 "monotonic": bool(obs_mono), "cohens_d": cd_vals},
    "bootstrap": {"n": N_BOOT, "n_mono": n_mono_boot, "pct": boot_pct,
                  "cis_nonoverlap": cis_nonoverlap, "ci": ci},
    "permutation": {"n": N_PERM, "n_mono": n_mono_perm,
                    "p_mono": float(p_mono), "p_diff": float(p_diff),
                    "obs_diff": float(obs_diff), "z_score": float(z_score)},
    "total_time_s": time.time() - t0,
}

with open(OUT, "w") as f:
    json.dump(result, f, indent=2)
print(f"\nSaved to {OUT}", flush=True)
print(f"Total: {(time.time()-t0)/60:.1f} min", flush=True)
