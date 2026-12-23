#!/usr/bin/env python3
"""
validate_taxonomy.py - Comprehensive Taxonomy Validation for Fish Dataset

Performs 8 validation checks on the species taxonomy table:
1. Binomial Name Validation
2. Genus Consistency (species name vs Genus column)
3. Family-Genus Consistency
4. Order-Family Consistency
5. Duplicate Detection (Levenshtein distance 1-2)
6. Singleton Analysis
7. Cross-reference with Image Folders
8. Known Problematic / Synonymized Genera

Author: Ricardo J. M. Veiga (NOVA-LINCS @ University of Algarve)
"""

import csv
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from itertools import combinations
from pathlib import Path


METADATA_DIR = "<CRESCO8_ROOT>/PFS/ltmp/C5_EVALUATION/00_embeddings/metadata"
TAXONOMY_CSV = os.path.join(METADATA_DIR, "species_taxonomy_table.csv")
IMAGE_DIR = "<CRESCO8_ROOT>/PFS/ltmp/ensemble_dataset_rjmv/images"
OUTPUT_JSON = os.path.join(METADATA_DIR, "taxonomy_validation_report.json")
OUTPUT_MD = os.path.join(METADATA_DIR, "TAXONOMY_VALIDATION_REPORT.md")


def levenshtein_distance(s1, s2):
    if len(s1) < len(s2):
        return levenshtein_distance(s2, s1)
    if len(s2) == 0:
        return len(s1)
    prev_row = list(range(len(s2) + 1))
    for i, c1 in enumerate(s1):
        curr_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = prev_row[j + 1] + 1
            deletions = curr_row[j] + 1
            substitutions = prev_row[j] + (0 if c1 == c2 else 1)
            curr_row.append(min(insertions, deletions, substitutions))
        prev_row = curr_row
    return prev_row[-1]


def load_taxonomy(csv_path):
    rows = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            cleaned = {k.strip(): v.strip() for k, v in row.items()}
            rows.append(cleaned)
    return rows


def load_image_folders(image_dir):
    if not os.path.isdir(image_dir):
        print("WARNING: Image directory not found: {}".format(image_dir))
        return []
    return sorted([d for d in os.listdir(image_dir) if os.path.isdir(os.path.join(image_dir, d))])


def check_binomial_names(rows):
    results = {
        "total_species": len(rows), "valid_binomial": 0, "issues": [],
        "more_than_2_words": [], "starts_lowercase": [],
        "special_characters": [], "has_digits": [],
        "single_word": [], "empty_names": [],
    }
    for i, row in enumerate(rows):
        species = row.get("Species", "")
        issues_for_this = []
        if not species.strip():
            results["empty_names"].append({"row": i + 2, "species": species})
            results["issues"].append({"row": i + 2, "species": species, "issue": "empty name"})
            continue
        words = species.split()
        if len(words) == 1:
            results["single_word"].append({"row": i + 2, "species": species})
            issues_for_this.append("single word (not binomial)")
        if len(words) > 2:
            results["more_than_2_words"].append({"row": i + 2, "species": species, "word_count": len(words)})
            issues_for_this.append("has {} words (expected 2)".format(len(words)))
        if species[0].islower():
            results["starts_lowercase"].append({"row": i + 2, "species": species})
            issues_for_this.append("starts with lowercase")
        if re.search(r"[^a-zA-Z\s\-]", species):
            found_chars = re.findall(r"[^a-zA-Z\s\-]", species)
            results["special_characters"].append({"row": i + 2, "species": species, "characters": list(set(found_chars))})
            issues_for_this.append("special characters: {}".format(set(found_chars)))
        if re.search(r"\d", species):
            results["has_digits"].append({"row": i + 2, "species": species})
            issues_for_this.append("contains digits")
        if issues_for_this:
            results["issues"].append({"row": i + 2, "species": species, "issues": issues_for_this})
        else:
            results["valid_binomial"] += 1
    results["issue_count"] = len(results["issues"])
    return results


def check_genus_consistency(rows):
    results = {"total_checked": len(rows), "consistent": 0, "mismatches": []}
    for i, row in enumerate(rows):
        species = row.get("Species", "")
        genus_col = row.get("Genus", "")
        words = species.split()
        if len(words) < 1:
            continue
        genus_from_name = words[0]
        if genus_from_name == genus_col:
            results["consistent"] += 1
        else:
            results["mismatches"].append({"row": i + 2, "species": species, "genus_from_name": genus_from_name, "genus_column": genus_col})
    results["mismatch_count"] = len(results["mismatches"])
    return results


def check_family_genus_consistency(rows):
    genus_families = defaultdict(set)
    genus_species = defaultdict(list)
    for row in rows:
        genus = row.get("Genus", "")
        family = row.get("Family", "")
        species = row.get("Species", "")
        genus_families[genus].add(family)
        genus_species[genus].append(species)
    inconsistencies = []
    for genus, families in sorted(genus_families.items()):
        if len(families) > 1:
            inconsistencies.append({"genus": genus, "families": sorted(list(families)), "species_in_genus": genus_species[genus]})
    return {"total_genera": len(genus_families), "consistent_genera": len(genus_families) - len(inconsistencies), "inconsistent_genera": len(inconsistencies), "inconsistencies": inconsistencies}


def check_order_family_consistency(rows):
    family_orders = defaultdict(set)
    family_genera = defaultdict(set)
    for row in rows:
        family = row.get("Family", "")
        order = row.get("Order", "")
        genus = row.get("Genus", "")
        family_orders[family].add(order)
        family_genera[family].add(genus)
    inconsistencies = []
    for family, orders in sorted(family_orders.items()):
        if len(orders) > 1:
            inconsistencies.append({"family": family, "orders": sorted(list(orders)), "genera_in_family": sorted(list(family_genera[family]))})
    return {"total_families": len(family_orders), "consistent_families": len(family_orders) - len(inconsistencies), "inconsistent_families": len(inconsistencies), "inconsistencies": inconsistencies}


def check_duplicates(rows):
    species_names = [row.get("Species", "") for row in rows]
    species_set = set(species_names)
    results = {"exact_duplicates": [], "near_duplicates_dist1": [], "near_duplicates_dist2": [], "total_species": len(species_names), "unique_species": len(species_set)}
    name_counts = Counter(species_names)
    for name, count in name_counts.items():
        if count > 1:
            results["exact_duplicates"].append({"species": name, "count": count})
    genus_species = defaultdict(list)
    for name in species_names:
        parts = name.split()
        if len(parts) >= 2:
            genus_species[parts[0]].append(name)
        else:
            genus_species["_UNKNOWN_"].append(name)
    seen_pairs = set()
    for genus, names in genus_species.items():
        if len(names) < 2:
            continue
        for n1, n2 in combinations(sorted(set(names)), 2):
            pair_key = (min(n1, n2), max(n1, n2))
            if pair_key in seen_pairs:
                continue
            seen_pairs.add(pair_key)
            dist = levenshtein_distance(n1, n2)
            if dist == 1:
                results["near_duplicates_dist1"].append({"species_1": n1, "species_2": n2, "distance": dist})
            elif dist == 2:
                results["near_duplicates_dist2"].append({"species_1": n1, "species_2": n2, "distance": dist})
    genera = sorted(genus_species.keys())
    print("       Cross-genus comparison: {} genera to check...".format(len(genera)))
    for i in range(len(genera)):
        for j in range(i + 1, len(genera)):
            g1, g2 = genera[i], genera[j]
            gdist = levenshtein_distance(g1, g2)
            if 0 < gdist <= 2:
                for n1 in genus_species[g1]:
                    for n2 in genus_species[g2]:
                        pair_key = (min(n1, n2), max(n1, n2))
                        if pair_key in seen_pairs:
                            continue
                        seen_pairs.add(pair_key)
                        dist = levenshtein_distance(n1, n2)
                        if dist == 1:
                            results["near_duplicates_dist1"].append({"species_1": n1, "species_2": n2, "distance": dist, "cross_genus": True})
                        elif dist == 2:
                            results["near_duplicates_dist2"].append({"species_1": n1, "species_2": n2, "distance": dist, "cross_genus": True})
    results["exact_duplicate_count"] = len(results["exact_duplicates"])
    results["near_duplicate_dist1_count"] = len(results["near_duplicates_dist1"])
    results["near_duplicate_dist2_count"] = len(results["near_duplicates_dist2"])
    return results


def check_singletons(rows):
    genus_counts = Counter()
    family_counts = Counter()
    order_counts = Counter()
    genus_species_map = defaultdict(list)
    family_species_map = defaultdict(list)
    order_species_map = defaultdict(list)
    for row in rows:
        genus = row.get("Genus", "")
        family = row.get("Family", "")
        order = row.get("Order", "")
        species = row.get("Species", "")
        genus_counts[genus] += 1
        family_counts[family] += 1
        order_counts[order] += 1
        genus_species_map[genus].append(species)
        family_species_map[family].append(species)
        order_species_map[order].append(species)
    singleton_genera = sorted([{"genus": g, "species": genus_species_map[g]} for g, c in genus_counts.items() if c == 1], key=lambda x: x["genus"])
    singleton_families = sorted([{"family": f, "species": family_species_map[f]} for f, c in family_counts.items() if c == 1], key=lambda x: x["family"])
    singleton_orders = sorted([{"order": o, "species": order_species_map[o]} for o, c in order_counts.items() if c == 1], key=lambda x: x["order"])
    genus_sizes = sorted(genus_counts.values(), reverse=True)
    family_sizes = sorted(family_counts.values(), reverse=True)
    order_sizes = sorted(order_counts.values(), reverse=True)
    return {
        "total_genera": len(genus_counts), "total_families": len(family_counts), "total_orders": len(order_counts),
        "singleton_genera_count": len(singleton_genera), "singleton_genera": singleton_genera,
        "singleton_families_count": len(singleton_families), "singleton_families": singleton_families,
        "singleton_orders_count": len(singleton_orders), "singleton_orders": singleton_orders,
        "genus_size_distribution": {"max": max(genus_sizes) if genus_sizes else 0, "min": min(genus_sizes) if genus_sizes else 0, "mean": round(sum(genus_sizes) / len(genus_sizes), 2) if genus_sizes else 0, "median": genus_sizes[len(genus_sizes) // 2] if genus_sizes else 0, "top_10": [{"genus": g, "count": c} for g, c in genus_counts.most_common(10)]},
        "family_size_distribution": {"max": max(family_sizes) if family_sizes else 0, "min": min(family_sizes) if family_sizes else 0, "mean": round(sum(family_sizes) / len(family_sizes), 2) if family_sizes else 0, "median": family_sizes[len(family_sizes) // 2] if family_sizes else 0, "top_10": [{"family": f, "count": c} for f, c in family_counts.most_common(10)]},
        "order_size_distribution": {"max": max(order_sizes) if order_sizes else 0, "min": min(order_sizes) if order_sizes else 0, "mean": round(sum(order_sizes) / len(order_sizes), 2) if order_sizes else 0, "median": order_sizes[len(order_sizes) // 2] if order_sizes else 0, "top_10": [{"order": o, "count": c} for o, c in order_counts.most_common(10)]},
    }


def check_folder_crossref(rows, image_folders):
    csv_species = set(row.get("Species", "") for row in rows)
    folder_species = set(image_folders)
    return {
        "csv_species_count": len(csv_species), "folder_species_count": len(folder_species),
        "matched_count": len(csv_species & folder_species),
        "in_csv_not_folders": sorted(csv_species - folder_species),
        "in_csv_not_folders_count": len(csv_species - folder_species),
        "in_folders_not_csv": sorted(folder_species - csv_species),
        "in_folders_not_csv_count": len(folder_species - csv_species),
    }


def check_known_problematic_genera(rows):
    known_issues = {
        "Antennatus": "Sometimes merged with Antennarius (frogfishes). Check if species correctly assigned.",
        "Carangoides": "Some species historically placed in Caranx. Check Caranx/Carangoides boundary.",
        "Roa": "Split from Chaetodon by Kuiter (2004). Check if Roa species still listed under Chaetodon.",
        "Urolophus": "Urobatis sometimes synonymized with Urolophus. Check round stingrays.",
        "Sebastes": "Very large genus (~110 spp); frequently revised. Some species moved to/from Helicolenus.",
        "Cirrhilabrus": "Rapidly growing genus with many recent descriptions. Check for outdated names.",
        "Trimma": "Very speciose goby genus; many undescribed species. Names may be outdated.",
        "Apogon": "Major revision by Mabuchi et al. (2014) split into multiple genera (Ostorhinchus, Pristiapogon, etc.).",
        "Eviota": "Highly speciose goby genus (~120 spp); frequent taxonomic changes.",
        "Gobius": "Historically a catch-all genus; many species moved to other genera.",
        "Haplochromis": "Massive African cichlid genus; many species reassigned to Astatotilapia, Pundamilia, etc.",
        "Tilapia": "Polyphyletic; many species moved to Coptodon, Oreochromis, Sarotherodon.",
        "Chromis": "Large genus; some species moved to Azurina, Dascyllus boundary unclear.",
        "Epinephelus": "Very large genus; some split into Hyporthodus, Mycteroperca revised.",
        "Lutjanus": "Large genus with ongoing revisions. Some species moved to Ocyurus.",
        "Halichoeres": "Very speciose wrasse genus; some splits proposed.",
        "Pomacentrus": "Large damselfish genus; some species moved to Neopomacentrus.",
        "Synodus": "Lizardfish genus with cryptic species complexes.",
        "Atherinomorus": "Sometimes merged with Hypoatherina.",
        "Paracheilinus": "Flasher wrasses -- recent splits from Cirrhilabrus.",
        "Cheilinus": "Wrasses -- Oxycheilinus split off.",
        "Bodianus": "Hogfishes -- some species moved to/from Choerodon.",
        "Pterois": "Lionfishes -- Dendrochirus boundary debated.",
        "Sardinella": "Clupeids -- frequent taxonomic revisions.",
        "Ostorhinchus": "Split from Apogon by Mabuchi et al. (2014). Check if any still listed as Apogon.",
        "Pristiapogon": "Split from Apogon by Mabuchi et al. (2014).",
        "Neopomacentrus": "Split from Pomacentrus. Check boundary species.",
        "Oxycheilinus": "Split from Cheilinus. Check boundary species.",
        "Hyporthodus": "Split from Epinephelus for deep-water groupers.",
    }
    dataset_genera = set(row.get("Genus", "") for row in rows)
    flagged = []
    for genus in sorted(dataset_genera):
        if genus in known_issues:
            species_in_genus = [row.get("Species", "") for row in rows if row.get("Genus", "") == genus]
            flagged.append({"genus": genus, "note": known_issues[genus], "species_count": len(species_in_genus), "species": species_in_genus})
    return {"known_issues_checked": len(known_issues), "flagged_genera_count": len(flagged), "flagged_genera": flagged, "genera_not_in_dataset": sorted([g for g in known_issues.keys() if g not in dataset_genera])}


def compute_summary(rows):
    genera = set(row.get("Genus", "") for row in rows)
    families = set(row.get("Family", "") for row in rows)
    orders = set(row.get("Order", "") for row in rows)
    classes = set(row.get("Class", "") for row in rows)
    phyla = set(row.get("Phylum", "") for row in rows)
    return {
        "total_species": len(rows), "total_genera": len(genera), "total_families": len(families),
        "total_orders": len(orders), "total_classes": len(classes), "total_phyla": len(phyla),
        "classes": sorted(list(classes)), "phyla": sorted(list(phyla)),
        "avg_species_per_genus": round(len(rows) / len(genera), 2) if genera else 0,
        "avg_species_per_family": round(len(rows) / len(families), 2) if families else 0,
        "avg_species_per_order": round(len(rows) / len(orders), 2) if orders else 0,
        "avg_genera_per_family": round(len(genera) / len(families), 2) if families else 0,
        "avg_families_per_order": round(len(families) / len(orders), 2) if orders else 0,
    }


def generate_markdown_report(report):
    lines = []
    lines.append("# Fish Taxonomy Validation Report")
    lines.append("")
    lines.append("**Generated**: {}".format(report['metadata']['timestamp']))
    lines.append("**Input CSV**: `{}`".format(report['metadata']['input_csv']))
    lines.append("**Image Directory**: `{}`".format(report['metadata']['image_dir']))
    lines.append("**Runtime**: {:.1f}s".format(report['metadata']['runtime_seconds']))
    lines.append("")
    s = report["summary"]
    lines.append("## Dataset Summary")
    lines.append("")
    lines.append("| Level | Count |")
    lines.append("|-------|-------|")
    lines.append("| Species | {} |".format(s['total_species']))
    lines.append("| Genera | {} |".format(s['total_genera']))
    lines.append("| Families | {} |".format(s['total_families']))
    lines.append("| Orders | {} |".format(s['total_orders']))
    lines.append("| Classes | {} |".format(s['total_classes']))
    lines.append("| Phyla | {} |".format(s['total_phyla']))
    lines.append("")
    lines.append("- Avg species/genus: {}".format(s['avg_species_per_genus']))
    lines.append("- Avg species/family: {}".format(s['avg_species_per_family']))
    lines.append("- Avg species/order: {}".format(s['avg_species_per_order']))
    lines.append("- Avg genera/family: {}".format(s['avg_genera_per_family']))
    lines.append("- Avg families/order: {}".format(s['avg_families_per_order']))
    lines.append("")
    bn = report["check_1_binomial_names"]
    lines.append("## Check 1: Binomial Name Validation")
    lines.append("")
    lines.append("- **Valid binomial names**: {} / {}".format(bn['valid_binomial'], bn['total_species']))
    lines.append("- **Issues found**: {}".format(bn['issue_count']))
    lines.append("")
    if bn["more_than_2_words"]:
        lines.append("### Names with >2 words ({})".format(len(bn['more_than_2_words'])))
        lines.append("")
        for item in bn["more_than_2_words"]:
            lines.append("- Row {}: `{}` ({} words)".format(item['row'], item['species'], item['word_count']))
        lines.append("")
    if bn["starts_lowercase"]:
        lines.append("### Names starting with lowercase ({})".format(len(bn['starts_lowercase'])))
        lines.append("")
        for item in bn["starts_lowercase"]:
            lines.append("- Row {}: `{}`".format(item['row'], item['species']))
        lines.append("")
    if bn["special_characters"]:
        lines.append("### Names with special characters ({})".format(len(bn['special_characters'])))
        lines.append("")
        for item in bn["special_characters"]:
            lines.append("- Row {}: `{}` (chars: {})".format(item['row'], item['species'], item['characters']))
        lines.append("")
    if bn["has_digits"]:
        lines.append("### Names with digits ({})".format(len(bn['has_digits'])))
        lines.append("")
        for item in bn["has_digits"]:
            lines.append("- Row {}: `{}`".format(item['row'], item['species']))
        lines.append("")
    if bn["issue_count"] == 0:
        lines.append("All species names follow standard binomial nomenclature.")
        lines.append("")
    gc = report["check_2_genus_consistency"]
    lines.append("## Check 2: Genus Consistency (Species Name vs Genus Column)")
    lines.append("")
    lines.append("- **Consistent**: {} / {}".format(gc['consistent'], gc['total_checked']))
    lines.append("- **Mismatches**: {}".format(gc['mismatch_count']))
    lines.append("")
    if gc["mismatches"]:
        lines.append("| Row | Species | Genus from Name | Genus Column |")
        lines.append("|-----|---------|-----------------|--------------|")
        for m in gc["mismatches"]:
            lines.append("| {} | {} | {} | {} |".format(m['row'], m['species'], m['genus_from_name'], m['genus_column']))
        lines.append("")
    fg = report["check_3_family_genus"]
    lines.append("## Check 3: Family-Genus Consistency")
    lines.append("")
    lines.append("- **Total genera**: {}".format(fg['total_genera']))
    lines.append("- **Consistent genera**: {}".format(fg['consistent_genera']))
    lines.append("- **Inconsistent genera**: {}".format(fg['inconsistent_genera']))
    lines.append("")
    if fg["inconsistencies"]:
        for inc in fg["inconsistencies"]:
            lines.append("### Genus `{}` -> Families: {}".format(inc['genus'], inc['families']))
            lines.append("")
            for sp in inc["species_in_genus"]:
                lines.append("- `{}`".format(sp))
            lines.append("")
    else:
        lines.append("All genera are consistently assigned to a single family.")
        lines.append("")
    of = report["check_4_order_family"]
    lines.append("## Check 4: Order-Family Consistency")
    lines.append("")
    lines.append("- **Total families**: {}".format(of['total_families']))
    lines.append("- **Consistent families**: {}".format(of['consistent_families']))
    lines.append("- **Inconsistent families**: {}".format(of['inconsistent_families']))
    lines.append("")
    if of["inconsistencies"]:
        for inc in of["inconsistencies"]:
            lines.append("### Family `{}` -> Orders: {}".format(inc['family'], inc['orders']))
            lines.append("")
            lines.append("Genera: {}".format(', '.join(inc['genera_in_family'])))
            lines.append("")
    else:
        lines.append("All families are consistently assigned to a single order.")
        lines.append("")
    dd = report["check_5_duplicates"]
    lines.append("## Check 5: Duplicate Detection")
    lines.append("")
    lines.append("- **Total species**: {}".format(dd['total_species']))
    lines.append("- **Unique species**: {}".format(dd['unique_species']))
    lines.append("- **Exact duplicates**: {}".format(dd['exact_duplicate_count']))
    lines.append("- **Near-duplicates (distance=1)**: {}".format(dd['near_duplicate_dist1_count']))
    lines.append("- **Near-duplicates (distance=2)**: {}".format(dd['near_duplicate_dist2_count']))
    lines.append("")
    if dd["exact_duplicates"]:
        lines.append("### Exact Duplicates")
        lines.append("")
        for d in dd["exact_duplicates"]:
            lines.append("- `{}` (appears {} times)".format(d['species'], d['count']))
        lines.append("")
    if dd["near_duplicates_dist1"]:
        lines.append("### Near-Duplicates (Levenshtein Distance = 1)")
        lines.append("")
        for d in dd["near_duplicates_dist1"]:
            cross = " [CROSS-GENUS]" if d.get("cross_genus") else ""
            lines.append("- `{}` <-> `{}`{}".format(d['species_1'], d['species_2'], cross))
        lines.append("")
    if dd["near_duplicates_dist2"]:
        lines.append("### Near-Duplicates (Levenshtein Distance = 2)")
        lines.append("")
        for d in dd["near_duplicates_dist2"]:
            cross = " [CROSS-GENUS]" if d.get("cross_genus") else ""
            lines.append("- `{}` <-> `{}`{}".format(d['species_1'], d['species_2'], cross))
        lines.append("")
    sa = report["check_6_singletons"]
    lines.append("## Check 6: Singleton Analysis")
    lines.append("")
    lines.append("- **Singleton genera** (1 species): {} / {}".format(sa['singleton_genera_count'], sa['total_genera']))
    lines.append("- **Singleton families** (1 species): {} / {}".format(sa['singleton_families_count'], sa['total_families']))
    lines.append("- **Singleton orders** (1 species): {} / {}".format(sa['singleton_orders_count'], sa['total_orders']))
    lines.append("")
    lines.append("### Top 10 Genera by Species Count")
    lines.append("")
    lines.append("| Genus | Species Count |")
    lines.append("|-------|---------------|")
    for item in sa["genus_size_distribution"]["top_10"]:
        lines.append("| {} | {} |".format(item['genus'], item['count']))
    lines.append("")
    lines.append("### Top 10 Families by Species Count")
    lines.append("")
    lines.append("| Family | Species Count |")
    lines.append("|--------|---------------|")
    for item in sa["family_size_distribution"]["top_10"]:
        lines.append("| {} | {} |".format(item['family'], item['count']))
    lines.append("")
    lines.append("### Top 10 Orders by Species Count")
    lines.append("")
    lines.append("| Order | Species Count |")
    lines.append("|-------|---------------|")
    for item in sa["order_size_distribution"]["top_10"]:
        lines.append("| {} | {} |".format(item['order'], item['count']))
    lines.append("")
    lines.append("### Singleton Genera (complete list)")
    lines.append("")
    lines.append("<details>")
    lines.append("<summary>Click to expand ({} genera)</summary>".format(sa['singleton_genera_count']))
    lines.append("")
    for item in sa["singleton_genera"]:
        lines.append("- {}: `{}`".format(item['genus'], item['species'][0]))
    lines.append("")
    lines.append("</details>")
    lines.append("")
    if sa["singleton_families"]:
        lines.append("### Singleton Families (complete list)")
        lines.append("")
        for item in sa["singleton_families"]:
            lines.append("- {}: `{}`".format(item['family'], item['species'][0]))
        lines.append("")
    if sa["singleton_orders"]:
        lines.append("### Singleton Orders (complete list)")
        lines.append("")
        for item in sa["singleton_orders"]:
            lines.append("- {}: `{}`".format(item['order'], item['species'][0]))
        lines.append("")
    fc = report["check_7_folder_crossref"]
    lines.append("## Check 7: Image Folder Cross-Reference")
    lines.append("")
    lines.append("- **Species in CSV**: {}".format(fc['csv_species_count']))
    lines.append("- **Species folders**: {}".format(fc['folder_species_count']))
    lines.append("- **Matched**: {}".format(fc['matched_count']))
    lines.append("- **In CSV but no folder**: {}".format(fc['in_csv_not_folders_count']))
    lines.append("- **In folders but not CSV**: {}".format(fc['in_folders_not_csv_count']))
    lines.append("")
    if fc["in_csv_not_folders"]:
        lines.append("### Species in CSV without Image Folder")
        lines.append("")
        for sp in fc["in_csv_not_folders"]:
            lines.append("- `{}`".format(sp))
        lines.append("")
    if fc["in_folders_not_csv"]:
        lines.append("### Species Folders without CSV Entry")
        lines.append("")
        for sp in fc["in_folders_not_csv"]:
            lines.append("- `{}`".format(sp))
        lines.append("")
    pg = report["check_8_known_problematic_genera"]
    lines.append("## Check 8: Known Problematic / Synonymized Genera")
    lines.append("")
    lines.append("- **Known issues checked**: {}".format(pg['known_issues_checked']))
    lines.append("- **Flagged genera in dataset**: {}".format(pg['flagged_genera_count']))
    lines.append("")
    if pg["flagged_genera"]:
        for fg_item in pg["flagged_genera"]:
            lines.append("### `{}` ({} species)".format(fg_item['genus'], fg_item['species_count']))
            lines.append("")
            lines.append("**Note**: {}".format(fg_item['note']))
            lines.append("")
            for sp in fg_item["species"]:
                lines.append("- `{}`".format(sp))
            lines.append("")
    if pg["genera_not_in_dataset"]:
        lines.append("### Known Problematic Genera NOT in Dataset")
        lines.append("")
        lines.append("{}".format(', '.join(pg['genera_not_in_dataset'])))
        lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## Overall Validation Verdict")
    lines.append("")
    issues_total = (bn["issue_count"] + gc["mismatch_count"] + fg["inconsistent_genera"] + of["inconsistent_families"] + dd["exact_duplicate_count"] + fc["in_csv_not_folders_count"] + fc["in_folders_not_csv_count"])
    if issues_total == 0:
        lines.append("**PASS** -- No critical issues found in taxonomy dataset.")
    else:
        lines.append("**REVIEW NEEDED** -- {} issue(s) found across all checks.".format(issues_total))
        lines.append("")
        lines.append("Summary of issues:")
        if bn["issue_count"] > 0:
            lines.append("- Binomial name issues: {}".format(bn['issue_count']))
        if gc["mismatch_count"] > 0:
            lines.append("- Genus mismatches: {}".format(gc['mismatch_count']))
        if fg["inconsistent_genera"] > 0:
            lines.append("- Family-Genus inconsistencies: {}".format(fg['inconsistent_genera']))
        if of["inconsistent_families"] > 0:
            lines.append("- Order-Family inconsistencies: {}".format(of['inconsistent_families']))
        if dd["exact_duplicate_count"] > 0:
            lines.append("- Exact duplicates: {}".format(dd['exact_duplicate_count']))
        if fc["in_csv_not_folders_count"] > 0:
            lines.append("- Species in CSV without folder: {}".format(fc['in_csv_not_folders_count']))
        if fc["in_folders_not_csv_count"] > 0:
            lines.append("- Folders without CSV entry: {}".format(fc['in_folders_not_csv_count']))
    lines.append("")
    return "\n".join(lines)


def main():
    print("=" * 72)
    print("Fish Taxonomy Validation Script")
    print("=" * 72)
    print("Timestamp: {}".format(datetime.now().isoformat()))
    print("Input CSV:  {}".format(TAXONOMY_CSV))
    print("Image Dir:  {}".format(IMAGE_DIR))
    print()
    t0 = time.time()
    print("[1/9] Loading taxonomy CSV...")
    rows = load_taxonomy(TAXONOMY_CSV)
    print("       Loaded {} species".format(len(rows)))
    print("[2/9] Loading image folders...")
    image_folders = load_image_folders(IMAGE_DIR)
    print("       Found {} species folders".format(len(image_folders)))
    print("[3/9] Check 1: Binomial name validation...")
    check1 = check_binomial_names(rows)
    print("       Valid: {}, Issues: {}".format(check1['valid_binomial'], check1['issue_count']))
    print("[4/9] Check 2: Genus consistency...")
    check2 = check_genus_consistency(rows)
    print("       Consistent: {}, Mismatches: {}".format(check2['consistent'], check2['mismatch_count']))
    print("[5/9] Check 3: Family-Genus consistency...")
    check3 = check_family_genus_consistency(rows)
    print("       Inconsistent genera: {}".format(check3['inconsistent_genera']))
    print("[6/9] Check 4: Order-Family consistency...")
    check4 = check_order_family_consistency(rows)
    print("       Inconsistent families: {}".format(check4['inconsistent_families']))
    print("[7/9] Check 5: Duplicate detection (Levenshtein)...")
    check5 = check_duplicates(rows)
    print("       Exact: {}, Dist-1: {}, Dist-2: {}".format(check5['exact_duplicate_count'], check5['near_duplicate_dist1_count'], check5['near_duplicate_dist2_count']))
    print("[8/9] Check 6: Singleton analysis...")
    check6 = check_singletons(rows)
    print("       Singleton genera: {}/{}, families: {}/{}, orders: {}/{}".format(check6['singleton_genera_count'], check6['total_genera'], check6['singleton_families_count'], check6['total_families'], check6['singleton_orders_count'], check6['total_orders']))
    print("[8b/9] Check 7: Image folder cross-reference...")
    check7 = check_folder_crossref(rows, image_folders)
    print("       Matched: {}, CSV-only: {}, Folder-only: {}".format(check7['matched_count'], check7['in_csv_not_folders_count'], check7['in_folders_not_csv_count']))
    print("[9/9] Check 8: Known problematic genera...")
    check8 = check_known_problematic_genera(rows)
    print("       Flagged: {}".format(check8['flagged_genera_count']))
    summary = compute_summary(rows)
    elapsed = time.time() - t0
    report = {
        "metadata": {"timestamp": datetime.now().isoformat(), "input_csv": TAXONOMY_CSV, "image_dir": IMAGE_DIR, "runtime_seconds": round(elapsed, 2), "script": os.path.abspath(__file__)},
        "summary": summary,
        "check_1_binomial_names": check1, "check_2_genus_consistency": check2,
        "check_3_family_genus": check3, "check_4_order_family": check4,
        "check_5_duplicates": check5, "check_6_singletons": check6,
        "check_7_folder_crossref": check7, "check_8_known_problematic_genera": check8,
    }
    print()
    print("Saving JSON report: {}".format(OUTPUT_JSON))
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print("Saving Markdown report: {}".format(OUTPUT_MD))
    md_content = generate_markdown_report(report)
    with open(OUTPUT_MD, "w", encoding="utf-8") as f:
        f.write(md_content)
    print()
    print("Done in {:.1f}s".format(elapsed))
    print("JSON: {}".format(OUTPUT_JSON))
    print("  MD: {}".format(OUTPUT_MD))


if __name__ == "__main__":
    main()
