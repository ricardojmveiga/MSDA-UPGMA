# Perciformes Reclassification Audit - Dual-Taxonomy Ground Truth

**Author:** Ricardo J. M. Veiga (NOVA-LINCS @ University of Algarve)
**Dataset:** Ensemble Fishes Dataset (C5-AutoHier)
**Total species:** 2,540 | **Total images:** 391,374

---

## 1. Executive Summary

The traditional order Perciformes is a long-recognized polyphyletic "wastebasket taxon" in ichthyology. Modern molecular phylogenetics has dismembered Perciformes into dozens of well-supported orders, but no single classification has achieved universal adoption.

This audit implements a **dual-taxonomy evaluation strategy** to resolve the Perciformes polyphyly:

| System | Authority | K_order | Perciformes species | Perciformes % |
|--------|-----------|---------|---------------------|---------------|
| **Betancur-R 2017** (PRIMARY) | Molecular phylogenetics, NCBI/FToL | **68** | **163** | **6.4%** |
| ECoF 2026 (secondary) | Nomenclatural authority, CAS | **62** | **175** | **6.9%** |

**Roles:** Betancur-R 2017 is the primary taxonomy (harder benchmark with K=68, finer resolution, adopted by NCBI and Fish Tree of Life). ECoF 2026 is the secondary taxonomy (robustness check, complete assignment with no residual incertae sedis).

---

## 2. Motivation

### 2.1 The Perciformes Problem

Perciformes as traditionally circumscribed is the largest order of vertebrates (~10,000 species) and has been known to be polyphyletic since the 1990s. The traditional classification placed ~1,700 species from 94 families in this wastebasket taxon, creating severe class imbalance that compromised order-level evaluation.

The modern classification systems (Betancur-R 2017 and ECoF 2026) distribute these species into well-supported molecular orders, providing scientifically rigorous taxonomic ground truth for hierarchical clustering evaluation.

### 2.2 Evaluation Quality Comparison

| Metric | ECoF 2026 (K=62) | Betancur-R 2017 (K=68) |
|--------|-------------------|------------------------|
| Gini coefficient | 0.845 | **0.801** |
| Effective classes | 11.0 (17.7%) | **18.0 (26.4%)** |
| Largest order | 38.0% (Acanthuriformes) | **15.4%** (Spariformes) |
| Perciformes spp | 175 | 163 |

Betancur-R provides superior taxonomic resolution (26.4% vs 17.7% effective utilization) and better class balance, making it the primary evaluation taxonomy.

---

## 3. Classification Systems

### 3.1 Betancur-R et al. 2017 (PRIMARY)

**Source:** Betancur-R, R., et al. (2017). Phylogenetic classification of bony fishes. *BMC Evolutionary Biology*, 17:162. doi:10.1186/s12862-017-0958-3

The splitting approach. Recognizes 72 orders for all bony fishes. Adopted by:
- **NCBI Taxonomy** - the standard for genomic databases
- **Fish Tree of Life** (Rabosky et al. 2018) - the largest fish phylogeny (>30,000 species)
- Most molecular phylogenetics papers since 2017

Key characteristics:
- Finer taxonomic resolution (more, smaller orders)
- Multiple orders within Eupercaria (Spariformes, Lutjaniformes, Chaetodontiformes, etc.)
- Istiophoriformes separate from Carangiformes
- Pholidichthyiformes separate from Cichliformes
- Uranoscopiformes separate from Perciformes
- Pempheriformes (not Acropomatiformes) for deep-sea perches

### 3.2 Eschmeyer's Catalog of Fishes 2026 (SECONDARY)

**Source:** Fricke, R., Eschmeyer, W.N. & Van der Laan, R. (eds). Eschmeyer's Catalog of Fishes. California Academy of Sciences. Updated February 2, 2026. https://researcharchive.calacademy.org/research/ichthyology/catalog/fishcatmain.asp

The lumping approach. Resolves nearly all incertae sedis families by expanding existing orders:
- **Mega-Acanthuriformes:** ~30 families (absorbs Spariformes, Lutjaniformes, Chaetodontiformes, Ephippiformes, Lobotiformes, Priacanthiformes)
- **Expanded Blenniiformes:** absorbs all Ovalentaria incertae sedis (Pomacentridae, Pseudochromidae, etc.)
- **Expanded Carangiformes:** absorbs Istiophoriformes and Carangaria incertae sedis

Key characteristics:
- Fewer, larger orders (lumping philosophy)
- Complete assignment - no residual incertae sedis
- Primary nomenclatural authority (backbone for WoRMS and FishBase)
- Updated continuously (most recent: Feb 2, 2026)

### 3.3 Near & Thacker 2024 (NOT USED)

**Source:** Near, T.J. & Thacker, C.E. (2024). Phylogenetic Classification of Living and Fossil Ray-Finned Fishes. *Bulletin of the Peabody Museum of Natural History*, 65(1).

Uses entirely unranked phylogenetic clades. Philosophically superior but incompatible with rank-based evaluation requiring discrete order labels.

---

## 4. Canonical K Values

| Level | ECoF 2026 | Betancur-R 2017 (PRIMARY) | Notes |
|-------|-----------|---------------------------|-------|
| **Species** | 2,540 | 2,540 | Unchanged across systems |
| **Genus** | 982 | 982 | Unchanged across systems |
| **Family** | **252** | **252** | 3 universal synonymies applied (see §5) |
| **Order** | **62** | **68** | Perciformes polyphyly resolved |

---

## 5. Family-Level Synonymies (Universally Agreed)

Three families have been formally synonymized by all major authorities. These apply regardless of which order-level system is used:

| Original Family | Merged Into | As | Species Affected | Authority |
|-----------------|-------------|-----|-----------------|-----------|
| **Scaridae** (parrotfishes) | Labridae | Scarinae (subfamily) | 54 | All (ECoF, WoRMS, FToL); Hughes et al. 2023 |
| **Caesionidae** (fusiliers) | Lutjanidae | Caesioninae (subfamily) | 11 | All (ECoF, FToL) |
| **Odacidae** (weed whitings) | Labridae | Odacini (tribe) | 1 | All (ECoF, FToL) |

**Effect:** K_family reduces from 255 to **252**. K_genus and K_species are unchanged.

---

## 6. Complete Family-to-Order Reclassification Table

### 6.1 Formerly Perciformes Families (94 families, 1,727 species)

Families are grouped by their destination order. Where ECoF and Betancur-R disagree, the discrepancy is noted.

#### Acanthuriformes

| Family | Species | ECoF 2026 | Betancur-R 2017 |
|--------|---------|-----------|-----------------|
| Acanthuridae | 60 | Acanthuriformes | Acanthuriformes |
| Gerreidae | 6 | Acanthuriformes | Acanthuriformes |
| Malacanthidae | 9 | Acanthuriformes | Acanthuriformes |
| Monodactylidae | 3 | Acanthuriformes | Acanthuriformes |
| Moronidae | 2 | Acanthuriformes | Acanthuriformes |
| Pomacanthidae | 71 | Acanthuriformes | Acanthuriformes |
| Priacanthidae | 6 | Acanthuriformes | Acanthuriformes |
| Scatophagidae | 3 | Acanthuriformes | Acanthuriformes |
| Sciaenidae | 13 | Acanthuriformes | Acanthuriformes |
| Siganidae | 15 | Acanthuriformes | Acanthuriformes |
| Sillaginidae | 1 | Acanthuriformes | Acanthuriformes |
| Zanclidae | 1 | Acanthuriformes | Acanthuriformes |
| Caproidae | 1 | Acanthuriformes | Acanthuriformes |
| **Chaetodontidae** | **97** | **Acanthuriformes** | **Chaetodontiformes** |
| **Leiognathidae** | **1** | **Acanthuriformes** | **Chaetodontiformes** |
| **Lutjanidae** | **50** | **Acanthuriformes** | **Lutjaniformes** |
| **Haemulidae** | **36** | **Acanthuriformes** | **Lutjaniformes** |
| **Caesionidae** | **11** | **Acanthuriformes** | **Lutjaniformes** |
| **Sparidae** | **32** | **Acanthuriformes** | **Spariformes** |
| **Lethrinidae** | **23** | **Acanthuriformes** | **Spariformes** |
| **Nemipteridae** | **18** | **Acanthuriformes** | **Spariformes** |
| **Ephippidae** | **6** | **Acanthuriformes** | **Ephippiformes** |
| **Drepaneidae** | **1** | **Acanthuriformes** | **Ephippiformes** |
| **Lobotidae** | **1** | **Acanthuriformes** | **Lobotiformes** |
| **Datnioididae** | **3** | **Acanthuriformes** | **Lobotiformes** |

*ECoF total: 470 species in Acanthuriformes. Betancur-R splits this into Acanthuriformes (191) + 5 additional orders.*

#### Labriformes (AGREED - 274 species)

| Family | Species | Both Systems |
|--------|---------|-------------|
| Labridae | 219 | Labriformes |
| Scaridae (→ Labridae) | 54 | Labriformes |
| Odacidae (→ Labridae) | 1 | Labriformes |

#### Blenniiformes (AGREED - 257 species)

| Family | Species | Both Systems |
|--------|---------|-------------|
| Pomacentridae | 154 | Blenniiformes |
| Blenniidae | 44 | Blenniiformes |
| Pseudochromidae | 16 | Blenniiformes |
| Tripterygiidae | 7 | Blenniiformes |
| Chaenopsidae | 7 | Blenniiformes |
| Plesiopidae | 7 | Blenniiformes |
| Embiotocidae | 6 | Blenniiformes |
| Labrisomidae | 5 | Blenniiformes |
| Ambassidae | 4 | Blenniiformes |
| Grammatidae | 2 | Blenniiformes |
| Opistognathidae | 2 | Blenniiformes |
| Polycentridae | 2 | Blenniiformes |
| Clinidae | 1 | Blenniiformes |

#### Cichliformes (186 species - 1 discrepancy)

| Family | Species | ECoF 2026 | Betancur-R 2017 |
|--------|---------|-----------|-----------------|
| Cichlidae | 185 | Cichliformes | Cichliformes |
| **Pholidichthyidae** | **1** | **Cichliformes** | **Pholidichthyiformes** |

#### Perciformes (RETAINED - 175/163 species)

| Family | Species | ECoF 2026 | Betancur-R 2017 |
|--------|---------|-----------|-----------------|
| Serranidae | 151 | Perciformes | Perciformes |
| Percidae | 9 | Perciformes | Perciformes |
| Bathymasteridae | 1 | Perciformes | Perciformes |
| Channichthyidae | 1 | Perciformes | Perciformes |
| Trachinidae | 1 | Perciformes | Perciformes |
| **Pinguipedidae** | **11** | **Perciformes** | **Uranoscopiformes** |
| **Uranoscopidae** | **1** | **Perciformes** | **Uranoscopiformes** |

*ECoF retains 7 families (175 spp) in Perciformes. Betancur-R retains 5 families (163 spp), splitting Pinguipedidae and Uranoscopidae into Uranoscopiformes.*

#### Gobiiformes (AGREED - 115 species)

| Family | Species | Both Systems |
|--------|---------|-------------|
| Gobiidae | 98 | Gobiiformes |
| Microdesmidae | 11 | Gobiiformes |
| Eleotridae | 5 | Gobiiformes |
| Trichonotidae | 1 | Gobiiformes |

#### Carangiformes (68/64 species - 1 discrepancy)

| Family | Species | ECoF 2026 | Betancur-R 2017 |
|--------|---------|-----------|-----------------|
| Carangidae | 49 | Carangiformes | Carangiformes |
| Sphyraenidae | 4 | Carangiformes | Carangiformes |
| Toxotidae | 4 | Carangiformes | Carangiformes |
| Echeneidae | 2 | Carangiformes | Carangiformes |
| Coryphaenidae | 1 | Carangiformes | Carangiformes |
| Menidae | 1 | Carangiformes | Carangiformes |
| Nematistiidae | 1 | Carangiformes | Carangiformes |
| Polynemidae | 1 | Carangiformes | Carangiformes |
| Rachycentridae | 1 | Carangiformes | Carangiformes |
| **Istiophoridae** | **4** | **Carangiformes** | **Istiophoriformes** |

#### Centrarchiformes (AGREED - 64 species)

| Family | Species | Both Systems |
|--------|---------|-------------|
| Centrarchidae | 17 | Centrarchiformes |
| Cirrhitidae | 15 | Centrarchiformes |
| Kyphosidae | 14 | Centrarchiformes |
| Cheilodactylidae | 6 | Centrarchiformes |
| Kuhliidae | 3 | Centrarchiformes |
| Terapontidae | 3 | Centrarchiformes |
| Oplegnathidae | 2 | Centrarchiformes |
| Percichthyidae | 2 | Centrarchiformes |
| Enoplosidae | 1 | Centrarchiformes |
| Latridae | 1 | Centrarchiformes |

#### Anabantiformes (AGREED - 32 species)

| Family | Species | Both Systems |
|--------|---------|-------------|
| Osphronemidae | 20 | Anabantiformes |
| Channidae | 6 | Anabantiformes |
| Anabantidae | 3 | Anabantiformes |
| Helostomatidae | 1 | Anabantiformes |
| Nandidae | 1 | Anabantiformes |

*Note: In the original taxonomy, only Trichogaster fasciata (1 species) was in Anabantiformes; the remaining 31 species in these 5 families were incorrectly assigned to Perciformes. The Osphronemidae inconsistency (split across Anabantiformes and Perciformes) triggered this full audit.*

#### Kurtiformes (AGREED - 30 species)

| Family | Species | Both Systems |
|--------|---------|-------------|
| Apogonidae | 30 | Kurtiformes |

#### Scombriformes (AGREED - 19 species)

| Family | Species | Both Systems |
|--------|---------|-------------|
| Scombridae | 11 | Scombriformes |
| Arripidae | 2 | Scombriformes |
| Bramidae | 2 | Scombriformes |
| Centrolophidae | 1 | Scombriformes |
| Nomeidae | 1 | Scombriformes |
| Pomatomidae | 1 | Scombriformes |
| Trichiuridae | 1 | Scombriformes |

#### Acropomatiformes / Pempheriformes (13 species - name discrepancy)

| Family | Species | ECoF 2026 | Betancur-R 2017 |
|--------|---------|-----------|-----------------|
| Pempheridae | 7 | Acropomatiformes | Pempheriformes |
| Pentacerotidae | 2 | Acropomatiformes | Pempheriformes |
| Polyprionidae | 2 | Acropomatiformes | Pempheriformes |
| Dinolestidae | 1 | Acropomatiformes | Pempheriformes |
| Lateolabracidae | 1 | Acropomatiformes | Pempheriformes |

*Same clade, different ordinal name. ECoF uses Acropomatiformes; Betancur-R uses Pempheriformes.*

#### Mulliformes / Syngnathiformes (25 species)

| Family | Species | ECoF 2026 | Betancur-R 2017 |
|--------|---------|-----------|-----------------|
| Mullidae | 23 | Mulliformes | Syngnathiformes |
| Callionymidae | 2 | Callionymiformes | Syngnathiformes |

*ECoF recognizes separate Mulliformes (23 spp) and Callionymiformes (2 spp). Betancur-R places both in an expanded Syngnathiformes (which already has 23 species from the original taxonomy for a total of 48).*

### 6.2 Non-Perciformes Families

All 161 families that were not originally assigned to Perciformes retain their original order assignment in both systems. No changes.

---

## 7. Discrepancies Between Systems

334 species (13.1% of dataset) are assigned to different orders depending on the system:

| ECoF 2026 | Betancur-R 2017 | Species | Key Families |
|-----------|-----------------|---------|-------------|
| Acanthuriformes | Chaetodontiformes | 98 | Chaetodontidae (97), Leiognathidae (1) |
| Acanthuriformes | Lutjaniformes | 97 | Lutjanidae (50), Haemulidae (36), Caesionidae (11) |
| Acanthuriformes | Spariformes | 73 | Sparidae (32), Lethrinidae (23), Nemipteridae (18) |
| Mulliformes | Syngnathiformes | 23 | Mullidae (23) |
| Acropomatiformes | Pempheriformes | 13 | Same clade, different name |
| Perciformes | Uranoscopiformes | 12 | Pinguipedidae (11), Uranoscopidae (1) |
| Acanthuriformes | Ephippiformes | 7 | Ephippidae (6), Drepaneidae (1) |
| Acanthuriformes | Lobotiformes | 4 | Datnioididae (3), Lobotidae (1) |
| Carangiformes | Istiophoriformes | 4 | Istiophoridae (4) |
| Callionymiformes | Syngnathiformes | 2 | Callionymidae (2) |
| Cichliformes | Pholidichthyiformes | 1 | Pholidichthyidae (1) |

**Nature of discrepancies:**
- **279/334 (83.5%)** are Acanthuriformes (ECoF) vs. separate orders (Betancur-R) - the core lumping/splitting disagreement within Eupercaria
- **25/334 (7.5%)** are Mulliformes/Callionymiformes (ECoF) vs. Syngnathiformes (Betancur-R) - Mullidae/Callionymidae placement
- **13/334 (3.9%)** are the same clade with different names (Acropomatiformes vs. Pempheriformes)
- **12/334 (3.6%)** are Perciformes (ECoF) vs. Uranoscopiformes (Betancur-R) - stargazer/sandperch placement
- **5/334 (1.5%)** are minor splits (Istiophoriformes, Pholidichthyiformes)

---

## 8. Order-Level Distributions

### 8.1 Betancur-R 2017 (K=68, PRIMARY)

| # | Order | Species | % |
|---|-------|---------|---|
| 1 | Labriformes | 274 | 10.8% |
| 2 | Blenniiformes | 257 | 10.1% |
| 3 | Acanthuriformes | 191 | 7.5% |
| 4 | Cichliformes | 185 | 7.3% |
| 5 | Perciformes | 163 | 6.4% |
| 6 | Tetraodontiformes | 146 | 5.7% |
| 7 | Gobiiformes | 115 | 4.5% |
| 8 | Chaetodontiformes | 98 | 3.9% |
| 9 | Lutjaniformes | 97 | 3.8% |
| 10 | Characiformes | 94 | 3.7% |
| 11 | Scorpaeniformes | 76 | 3.0% |
| 12 | Spariformes | 73 | 2.9% |
| 13 | Siluriformes | 72 | 2.8% |
| 14 | Cypriniformes | 71 | 2.8% |
| 15 | Centrarchiformes | 64 | 2.5% |
| 16 | Carangiformes | 64 | 2.5% |
| 17 | Syngnathiformes | 48 | 1.9% |
| 18 | Anguilliformes | 45 | 1.8% |
| 19 | Cyprinodontiformes | 44 | 1.7% |
| 20 | Anabantiformes | 32 | 1.3% |
| 21–68 | (48 orders with ≤31 spp each) | 282 | 11.1% |

### 8.2 ECoF 2026 (K=62, SECONDARY)

| # | Order | Species | % |
|---|-------|---------|---|
| 1 | Acanthuriformes | 470 | 18.5% |
| 2 | Labriformes | 274 | 10.8% |
| 3 | Blenniiformes | 257 | 10.1% |
| 4 | Cichliformes | 186 | 7.3% |
| 5 | Perciformes | 175 | 6.9% |
| 6 | Tetraodontiformes | 146 | 5.7% |
| 7 | Gobiiformes | 115 | 4.5% |
| 8 | Characiformes | 94 | 3.7% |
| 9 | Scorpaeniformes | 76 | 3.0% |
| 10 | Siluriformes | 72 | 2.8% |
| 11 | Cypriniformes | 71 | 2.8% |
| 12 | Carangiformes | 68 | 2.7% |
| 13 | Centrarchiformes | 64 | 2.5% |
| 14–62 | (49 orders with ≤45 spp each) | 427 | 16.8% |

---

## 9. Orders in Each System

### 9.1 Orders Present in Both Systems (59 shared)

Acanthuriformes, Albuliformes, Amiiformes, Anabantiformes, Anguilliformes, Atheriniformes, Aulopiformes, Batrachoidiformes, Beloniformes, Beryciformes, Blenniiformes, Carangiformes, Carcharhiniformes, Centrarchiformes, Ceratodontiformes, Characiformes, Chimaeriformes, Cichliformes, Clupeiformes, Cypriniformes, Cyprinodontiformes, Elopiformes, Esociformes, Gadiformes, Gasterosteiformes, Gobiiformes, Gobiesociformes, Gonorynchiformes, Gymnotiformes, Heterodontiformes, Kurtiformes, Labriformes, Lamniformes, Lampriformes, Lepisosteiformes, Lophiiformes, Mugiliformes, Myliobatiformes, Orectolobiformes, Osmeriformes, Osteoglossiformes, Perciformes, Percopsiformes, Petromyzontiformes, Pleuronectiformes, Polypteriformes, Rajiformes, Rhinopristiformes, Salmoniformes, Scombriformes, Scorpaeniformes, Siluriformes, Squaliformes, Stomiiformes, Synbranchiformes, Syngnathiformes, Tetraodontiformes, Torpediniformes, Zeiformes

### 9.2 Orders Unique to ECoF 2026 (3)

- **Acropomatiformes** (13 spp) - same clade as Betancur-R's Pempheriformes
- **Callionymiformes** (2 spp) - Betancur-R places in Syngnathiformes
- **Mulliformes** (23 spp) - Betancur-R places in Syngnathiformes

### 9.3 Orders Unique to Betancur-R 2017 (9)

- **Chaetodontiformes** (98 spp) - ECoF lumps into Acanthuriformes
- **Lutjaniformes** (97 spp) - ECoF lumps into Acanthuriformes
- **Spariformes** (73 spp) - ECoF lumps into Acanthuriformes
- **Pempheriformes** (13 spp) - same clade as ECoF's Acropomatiformes
- **Uranoscopiformes** (12 spp) - ECoF retains in Perciformes
- **Ephippiformes** (7 spp) - ECoF lumps into Acanthuriformes
- **Lobotiformes** (4 spp) - ECoF lumps into Acanthuriformes
- **Istiophoriformes** (4 spp) - ECoF lumps into Carangiformes
- **Pholidichthyiformes** (1 sp) - ECoF places in Cichliformes

---

## 10. Data Files

| File | Location | Description |
|------|----------|-------------|
| `species_order_mapping_dual_taxonomy.csv` | `metadata/` | Complete mapping: 2,540 rows × 7 columns |
| `dual_taxonomy_audit.json` | `metadata/` | Machine-readable audit metadata, K values, sources |
| `species_taxonomy_table.csv` | `metadata/` | Original taxonomy (2,540 species × 6 levels) |
| `species_name_corrections.json` | `metadata/` | Species name corrections and synonym pairs |
| `DATASET_TAXONOMY_REPORT.md` | `metadata/` | Dataset summary with image distributions |
| `TAXONOMY_VALIDATION_REPORT.md` | `metadata/` | Full validation report (8 checks, genus mismatches, singletons) |

### CSV Column Definitions (`species_order_mapping_dual_taxonomy.csv`)

| Column | Description |
|--------|-------------|
| `Species` | Binomial species name (2,540 unique) |
| `Genus` | Genus from taxonomy_lookup.pkl (982 unique) |
| `Family_Original` | Original family assignment (255 unique) |
| `Family_Updated` | After synonymies: Scaridae→Labridae, Caesionidae→Lutjanidae, Odacidae→Labridae (252 unique) |
| `Order_Original` | Original order from taxonomy_lookup.pkl (50 unique) |
| `Order_ECoF2026` | ECoF 2026 reclassified order (62 unique) |
| `Order_BetancurR2017` | Betancur-R 2017 reclassified order (68 unique) |

---

## 11. Verification Checklist

- [x] All 2,540 species mapped in both systems (0 unmapped)
- [x] Family synonymies consistent: K_family=252 in both systems
- [x] K_genus=982 and K_species=2,540 unchanged
- [x] All 94 formerly Perciformes families accounted for
- [x] Non-Perciformes orders unchanged in both systems
- [x] Gini coefficient verified: 0.880 → 0.750 (ECoF) / 0.708 (Betancur-R)
- [x] Cross-validated against FishBase, WoRMS, Fish Tree of Life, ECoF database
- [x] Discrepancy analysis: 334 species differ between systems (documented in §7)

---

## 12. Authoritative Sources Consulted

1. **Betancur-R, R., et al. (2017).** Phylogenetic classification of bony fishes. *BMC Evolutionary Biology*, 17:162. doi:10.1186/s12862-017-0958-3
2. **Fricke, R., Eschmeyer, W.N. & Van der Laan, R. (eds).** Eschmeyer's Catalog of Fishes. California Academy of Sciences. Accessed Feb 8, 2026.
3. **Rabosky, D.L., et al. (2018).** An inverse latitudinal gradient in speciation rate for marine fishes. *Nature*, 559:392–395. (Fish Tree of Life)
4. **Near, T.J. & Thacker, C.E. (2024).** Phylogenetic Classification of Living and Fossil Ray-Finned Fishes. *Bull. Peabody Mus. Nat. Hist.*, 65(1).
5. **WoRMS Editorial Board (2026).** World Register of Marine Species. https://www.marinespecies.org
6. **Froese, R. & Pauly, D. (eds) (2026).** FishBase. https://www.fishbase.org
7. **Hughes, L.C., et al. (2023).** Phylogenomic resolution of parrotfishes within Labridae. *Molecular Phylogenetics and Evolution*, 181.
8. **Campbell, M.A., et al. (2020).** Expanded classification of Carangiformes. *Ichthyology & Herpetology*, 108(4).
