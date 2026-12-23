# Ensemble Fish Dataset - Taxonomic Level Report (v2 - Dual Taxonomy)

**Dataset:** Ensemble Fishes Dataset (C5-AutoHier)
**Authoritative sources:** `species_order_mapping_dual_taxonomy.csv`, `species_taxonomy_table.csv`, `paths.json`
**Supersedes:** `DATASET_TAXONOMY_REPORT.md`

---

## Canonical Counts

| Level | K (PRIMARY - Betancur-R 2017) | K (secondary - ECoF 2026) | Notes |
|-------|-------------------------------|---------------------------|-------|
| **Order** | **68** | 62 | Perciformes polyphyly resolved |
| **Family** | **252** | 252 | 3 universal synonymies applied |
| **Genus** | **982** | 982 | Unchanged |
| **Species** | **2,540** | 2,540 | Unchanged |

**Total images:** 391,374

**Why two systems?** Modern molecular phylogenetics has resolved the polyphyly of the traditional order Perciformes, but two competing classification systems coexist. We report Betancur-R 2017 (K=68, finer splitting, adopted by NCBI/FToL) as primary and ECoF 2026 (K=62, broader lumping, nomenclatural authority) as supplementary robustness check. See `PERCIFORMES_RECLASSIFICATION_AUDIT.md` for full details.

---

## Image Distribution per Taxonomic Level

### Betancur-R 2017 (PRIMARY, K_order=68)

| Level   | K      | Min | Median | Mean    | Max     | IR           | Gini  | Effective K | Eff. % |
|---------|--------|-----|--------|---------|---------|--------------|-------|-------------|--------|
| Order   | 68     | 20  | 572.5  | 5,756   | 60,317  | 3,016x       | 0.801 | 18.0        | 26.4%  |
| Family  | 252    | 10  | 133    | 1,553   | 51,435  | 5,144x       | 0.870 | 34.7        | 13.8%  |
| Genus   | 982    | 10  | 64     | 399     | 25,626  | 2,563x       | 0.805 | 174.4       | 17.8%  |
| Species | 2,540  | 10  | 46     | 154     | 15,379  | 1,538x       | 0.721 | 542.0       | 21.3%  |

### ECoF 2026 (secondary, K_order=62)

| Level   | K      | Min | Median | Mean    | Max      | IR           | Gini  | Effective K | Eff. % |
|---------|--------|-----|--------|---------|----------|--------------|-------|-------------|--------|
| Order   | 62     | 20  | 572.5  | 6,312   | 148,785  | 7,439x       | 0.845 | 11.0        | 17.7%  |

*Family/Genus/Species are identical to Betancur-R (only order level differs).*

### System Comparison

| Level   | K    | Gini  | Effective K | Eff. % | Largest Order (images) |
|---------|------|-------|-------------|--------|------------------------|
| **Betancur-R** | **68** | **0.801** | **18.0** | **26.4%** | **Spariformes (15.4%)** |
| ECoF    | 62   | 0.845 | 11.0        | 17.7%  | Acanthuriformes (38.0%) |

- **IR** = Imbalance Ratio (max / min images per class)
- **Gini** = Gini coefficient (0 = perfectly balanced, 1 = maximally imbalanced)
- **Effective K** = exp(Shannon entropy) of the image distribution
- **Eff. %** = Effective K / K × 100

Betancur-R provides better taxonomic resolution with 26.4% effective utilization vs ECoF's 17.7%.

---

## Species per Higher Taxon

### Betancur-R 2017 (PRIMARY)

| Level  | Min | Median | Mean  | Max  | Singletons |
|--------|-----|--------|-------|------|------------|
| Order  | 1   | 9      | 37.4  | 274  | 10         |
| Family | 1   | 2      | 10.1  | 274  | 89         |
| Genus  | 1   | 1      | 2.6   | 67   | 582        |

- 582 of 982 genera (59.3%) contain only 1 species
- 89 of 252 families (35.3%) contain only 1 species (was 90/255)
- The largest order (Labriformes) has 274 species (10.8%) - vs. Perciformes 1,727 (68.0%) originally

### ECoF 2026

| Level  | Min | Median | Mean  | Max  | Singletons |
|--------|-----|--------|-------|------|------------|
| Order  | 1   | 9      | 41.0  | 470  | 9          |

---

## Top 10 Orders by Image Count

### Betancur-R 2017 (PRIMARY)

| # | Order | Images | % of Total | Species |
|---|-------|--------|------------|---------|
| 1 | Spariformes | 60,317 | 15.4% | 73 |
| 2 | Blenniiformes | 55,853 | 14.3% | 257 |
| 3 | Lutjaniformes | 42,368 | 10.8% | 97 |
| 4 | Labriformes | 36,534 | 9.3% | 274 |
| 5 | Acanthuriformes | 30,894 | 7.9% | 191 |
| 6 | Perciformes | 24,877 | 6.4% | 163 |
| 7 | Tetraodontiformes | 18,828 | 4.8% | 146 |
| 8 | Carangiformes | 15,654 | 4.0% | 64 |
| 9 | Chaetodontiformes | 14,625 | 3.7% | 98 |
| 10 | Centrarchiformes | 9,369 | 2.4% | 64 |

*Top 10 account for 309,319 images (79.0%). Remaining 58 orders share 82,055 images (21.0%).*

### ECoF 2026 (secondary)

| # | Order | Images | % of Total | Species |
|---|-------|--------|------------|---------|
| 1 | Acanthuriformes | 148,785 | 38.0% | 470 |
| 2 | Blenniiformes | 55,853 | 14.3% | 257 |
| 3 | Labriformes | 36,534 | 9.3% | 274 |
| 4 | Perciformes | 25,545 | 6.5% | 175 |
| 5 | Tetraodontiformes | 18,828 | 4.8% | 146 |

---

## Top 5 Families by Image Count (Updated, K=252)

| Family | Images | % of Total | Species | Change from Original |
|--------|--------|------------|---------|---------------------|
| Pomacentridae | 51,435 | 13.1% | 154 | - |
| Sparidae | 44,028 | 11.2% | 32 | - |
| Lutjanidae | 38,483 | 9.8% | 61 | +5,050 (absorbed Caesionidae) |
| Labridae | 36,534 | 9.3% | 274 | +6,077 (absorbed Scaridae + Odacidae) |
| Serranidae | 23,307 | 6.0% | 151 | - |

---

## Top 5 Genera by Image Count (Unchanged)

| Genus | Images | % of Total |
|-------|--------|------------|
| Lutjanus | 25,626 | 6.5% |
| Diplodus | 19,964 | 5.1% |
| Dascyllus | 17,424 | 4.5% |
| Lethrinus | 12,877 | 3.3% |
| Chaetodon | 12,806 | 3.3% |

## Top 5 Species by Image Count (Unchanged)

| Species | Images | % of Total |
|---------|--------|------------|
| Dascyllus reticulatus | 15,379 | 3.9% |
| Lutjanus campechanus | 15,261 | 3.9% |
| Diplodus vulgaris | 14,727 | 3.8% |
| Rhincodon typus | 7,839 | 2.0% |
| Amphiprion clarkii | 7,649 | 2.0% |

---

## Family Synonymies Applied

| Original Family | Merged Into | Species | Images Moved |
|-----------------|-------------|---------|-------------|
| Scaridae → Labridae | Scarinae (subfamily) | 54 | ~6,035 |
| Caesionidae → Lutjanidae | Caesioninae (subfamily) | 11 | ~5,050 |
| Odacidae → Labridae | Odacini (tribe) | 1 | ~42 |

**Authority:** All (ECoF 2026, WoRMS, FToL, Hughes et al. 2023)

---

## Synonym Resolution Notes

See `species_name_corrections.json` for full details. Summary:

- **1 species name error:** Chromis enchrysur**a** (folder) → Chromis enchrysur**us** (accepted). No genus/family/order impact.
- **5 synonym pairs:** Dataset uses accepted name, taxonomy pickle had synonym (Centrolabrus/Symphodus, Helostoma spelling, Mobula/Manta, Oxycheilinus, Scolopsis gender).
- **4 genus reassignments:** Antennarius→Antennatus, Caranx→Carangoides, Chaetodon→Roa, Urobatis→Urolophus. No K_genus impact.

---

## Data Sources

- **species_order_mapping_dual_taxonomy.csv** - Ground truth with dual-taxonomy order assignments (2,540 × 7 cols)
- **species_taxonomy_table.csv** - Original taxonomy from `taxonomy_lookup.pkl` (reference)
- **dual_taxonomy_audit.json** - Machine-readable K values and audit metadata
- **PERCIFORMES_RECLASSIFICATION_AUDIT.md** - Full reclassification rationale and family-to-order tables
- **TAXONOMY_VALIDATION_REPORT.md** - 8-check validation of original taxonomy
- **species_name_corrections.json** - Species name errata and synonym pairs
- **Image folder:** `<CRESCO8_ROOT>/PFS/ltmp/ensemble_dataset_rjmv/images/` (unchanged)

All counts verified: **2,540 species, 982 genera, 252 families (updated), 68/62 orders (Betancur-R/ECoF), 391,374 images.**
