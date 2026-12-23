# INP Calculation Walkthrough
## Step-by-Step Calculation for BioCLIP

**Method:** BioCLIP K-Means clustering

---

## Formula Recap

For each fine cluster f:
```
Ï_f = max_c |C_f â© C_c| / |C_f|
```

Overall INP:
```
INP = (1/K_fine) Ã Î£ Ï_f
```

---

## Level Pair 1: Order â Family

### Setup
- **Coarse level:** Order (50 clusters)
- **Fine level:** Family (255 clusters)
- **Question:** How well are the 255 family clusters nested within 50 order clusters?

### Calculation Process

For each of the **255 family clusters**:

1. **Get all samples in family cluster f**
2. **Find which order clusters these samples belong to**
3. **Count how many samples are in each order cluster**
4. **Compute Ï_f = (max count) / (total samples in family f)**

### Example: Family Cluster #42

Let's say family cluster #42 has 1,000 samples:

| Order Cluster | Sample Count | Percentage |
|---------------|--------------|------------|
| Order 5 | 680 | 68.0% |
| Order 12 | 200 | 20.0% |
| Order 18 | 90 | 9.0% |
| Order 31 | 30 | 3.0% |
| **Total** | **1,000** | **100%** |

**Nesting purity:**
```
Ï_42 = max(680, 200, 90, 30) / 1,000 = 680 / 1,000 = 0.68
```

This means 68% of family #42 is nested within its dominant order (Order 5), but 32% "leaks" into other orders.

### Repeat for All 255 Families

After computing Ï_f for all 255 family clusters:

```
Family 1:   Ï_1 = 0.92
Family 2:   Ï_2 = 1.00  â Perfect nesting
Family 3:   Ï_3 = 0.45
Family 4:   Ï_4 = 0.78
...
Family 253: Ï_253 = 0.54
Family 254: Ï_254 = 0.61
Family 255: Ï_255 = 0.73
```

### Final INP Calculation

```
INP(OrderâFamily) = (1/255) Ã (Ï_1 + Ï_2 + ... + Ï_255)
                  = mean(Ï_1, Ï_2, ..., Ï_255)
                  = 0.675
```

### Statistics

- **Mean purity:** 67.5%
- **Perfect clusters (Ï=1.0):** 2 out of 255 (0.8%)
- **Violated clusters (Ï<1.0):** 253 out of 255 (99.2%)
- **Min purity:** 0.173 (worst family cluster is only 17.3% nested)
- **Std purity:** 0.230

---

## Level Pair 2: Family â Genus

### Setup
- **Coarse level:** Family (255 clusters)
- **Fine level:** Genus (982 clusters)
- **Question:** How well are the 982 genus clusters nested within 255 family clusters?

### Calculation Process

For each of the **982 genus clusters**:

1. **Get all samples in genus cluster g**
2. **Find which family clusters these samples belong to**
3. **Count how many samples are in each family cluster**
4. **Compute Ï_g = (max count) / (total samples in genus g)**

### Example: Genus Cluster #567

Let's say genus cluster #567 has 400 samples:

| Family Cluster | Sample Count | Percentage |
|----------------|--------------|------------|
| Family 89 | 250 | 62.5% |
| Family 102 | 80 | 20.0% |
| Family 143 | 45 | 11.25% |
| Family 178 | 25 | 6.25% |
| **Total** | **400** | **100%** |

**Nesting purity:**
```
Ï_567 = max(250, 80, 45, 25) / 400 = 250 / 400 = 0.625
```

This means 62.5% of genus #567 is nested within its dominant family (Family 89), but 37.5% "leaks" into other families.

### Repeat for All 982 Genera

After computing Ï_g for all 982 genus clusters:

```
Genus 1:   Ï_1 = 0.88
Genus 2:   Ï_2 = 0.56
Genus 3:   Ï_3 = 1.00  â Perfect nesting
...
Genus 980: Ï_980 = 0.49
Genus 981: Ï_981 = 0.71
Genus 982: Ï_982 = 0.63
```

### Final INP Calculation

```
INP(FamilyâGenus) = (1/982) Ã (Ï_1 + Ï_2 + ... + Ï_982)
                  = mean(Ï_1, Ï_2, ..., Ï_982)
                  = 0.619
```

### Statistics

- **Mean purity:** 61.9%
- **Perfect clusters (Ï=1.0):** 8 out of 982 (0.8%)
- **Violated clusters (Ï<1.0):** 974 out of 982 (99.2%)
- **Min purity:** 0.127 (worst genus cluster is only 12.7% nested)
- **Std purity:** 0.227

---

## Level Pair 3: Genus â Species

### Setup
- **Coarse level:** Genus (982 clusters)
- **Fine level:** Species (2,540 clusters)
- **Question:** How well are the 2,540 species clusters nested within 982 genus clusters?

### Calculation Process

For each of the **2,540 species clusters**:

1. **Get all samples in species cluster s**
2. **Find which genus clusters these samples belong to**
3. **Count how many samples are in each genus cluster**
4. **Compute Ï_s = (max count) / (total samples in species s)**

### Example: Species Cluster #1234

Let's say species cluster #1234 has 150 samples:

| Genus Cluster | Sample Count | Percentage |
|---------------|--------------|------------|
| Genus 456 | 90 | 60.0% |
| Genus 521 | 35 | 23.3% |
| Genus 689 | 15 | 10.0% |
| Genus 734 | 10 | 6.7% |
| **Total** | **150** | **100%** |

**Nesting purity:**
```
Ï_1234 = max(90, 35, 15, 10) / 150 = 90 / 150 = 0.60
```

This means 60% of species #1234 is nested within its dominant genus (Genus 456), but 40% "leaks" into other genera.

### Repeat for All 2,540 Species

After computing Ï_s for all 2,540 species clusters:

```
Species 1:    Ï_1 = 0.75
Species 2:    Ï_2 = 1.00  â Perfect nesting
Species 3:    Ï_3 = 0.48
...
Species 2538: Ï_2538 = 0.52
Species 2539: Ï_2539 = 0.67
Species 2540: Ï_2540 = 0.59
```

### Final INP Calculation

```
INP(GenusâSpecies) = (1/2540) Ã (Ï_1 + Ï_2 + ... + Ï_2540)
                   = mean(Ï_1, Ï_2, ..., Ï_2540)
                   = 0.592
```

### Statistics

- **Mean purity:** 59.2%
- **Perfect clusters (Ï=1.0):** 63 out of 2,540 (2.5%)
- **Violated clusters (Ï<1.0):** 2,477 out of 2,540 (97.5%)
- **Min purity:** 0.119 (worst species cluster is only 11.9% nested)
- **Std purity:** 0.232

---

## Overall Mean INP

The overall INP is the average across all three level pairs:

```
Mean INP = (INP_OrderâFamily + INP_FamilyâGenus + INP_GenusâSpecies) / 3
         = (0.675 + 0.619 + 0.592) / 3
         = 1.886 / 3
         = 0.629
         = 62.9%
```

---

## Summary Table

| Level Pair | K_coarse | K_fine | INP | Perfect | Violated | Min Ï |
|------------|----------|--------|-----|---------|----------|-------|
| Order â Family | 50 | 255 | **0.675** | 2 (0.8%) | 253 (99.2%) | 0.173 |
| Family â Genus | 255 | 982 | **0.619** | 8 (0.8%) | 974 (99.2%) | 0.127 |
| Genus â Species | 982 | 2,540 | **0.592** | 63 (2.5%) | 2,477 (97.5%) | 0.119 |
| **OVERALL** | - | - | **0.629** | 73/3,777 (1.9%) | 3,704/3,777 (98.1%) | 0.119 |

---

## Key Insights

### Why is INP so low?

1. **K-Means clusters each level independently**
   - Order clustering: K-Means(embeddings, K=50)
   - Family clustering: K-Means(embeddings, K=255)
   - Genus clustering: K-Means(embeddings, K=982)
   - Species clustering: K-Means(embeddings, K=2,540)

2. **No hierarchical constraint**
   - Nothing prevents a genus cluster from spanning multiple family clusters
   - Each level finds its own optimal partition, ignoring the coarser levels

3. **Biological reality is violated**
   - In true taxonomy: Every genus belongs to exactly ONE family
   - In K-Means clustering: A genus cluster can contain samples from multiple families

### What does INP = 0.629 mean?

On average, only **62.9%** of a fine cluster's samples are nested within its dominant coarse cluster. The remaining **37.1%** leak into other coarse clusters, violating hierarchical structure.

### Comparison to C5-AutoHier

| Method | INP | Constraint |
|--------|-----|------------|
| **BioCLIP K-Means** | 0.629 | None (independent clustering) |
| **C5-AutoHier** | 1.000 | Perfect (top-down partitioning) |

C5-AutoHier guarantees INP = 1.0 by construction through hierarchical divisive clustering.

---

## Actual Calculation Code

The calculation was performed by [compute_inp_correct.py](compute_inp_correct.py):

```python
def compute_inter_level_inp(coarse_labels, fine_labels):
    purities = []

    for fine_cluster in unique(fine_labels):
        # Get samples in this fine cluster
        fine_mask = (fine_labels == fine_cluster)
        fine_size = sum(fine_mask)

        # Get coarse labels for these samples
        coarse_of_fine = coarse_labels[fine_mask]

        # Find dominant coarse cluster
        counts = Counter(coarse_of_fine)
        max_count = counts.most_common(1)[0][1]

        # Nesting purity
        pi_f = max_count / fine_size
        purities.append(pi_f)

    # INP = average nesting purity
    return mean(purities)
```

Results saved in: [bioclip_inp_correct.json](results/bioclip_inp_correct.json)
