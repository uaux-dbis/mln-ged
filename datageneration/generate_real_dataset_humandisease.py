import csv
import json
import random
from pathlib import Path
from collections import defaultdict
from itertools import combinations

from mln_config import RANDOM_SEED, SAMPLES_PER_BUDGET


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_FILE = Path("DSG_network_from_OMIM.csv")

OUTPUT_DIR = Path("real_mlns/original/multiplex_uncoupled_human_diseasome_connected")

NODE_BUDGETS = [5, 10, 15, 25]

DATASET_NAME = "human_diseasome"

GENOTYPE_LAYER = "genotype"
PHENOTYPE_LAYER = "phenotype"


import random
from collections import defaultdict


def sample_multiplex_nodes(budget, genotype_edges, phenotype_edges, rng):

    def sample_layer(edges, budget):
        edges = sorted(edges)

        if not edges:
            return set()

        adjacency = defaultdict(list)

        for u, v in edges:
            adjacency[u].append(v)
            adjacency[v].append(u)

        selected = set()
        remaining_edges = set(edges)

        while len(selected) < budget and remaining_edges:

            # Handle undirected edges independent of tuple ordering
            candidates = [
                (u, v, edge)
                for u in sorted(selected)
                for v in adjacency[u]
                if v not in selected
                for edge in sorted(remaining_edges)
                if set(edge) == {u, v}
            ]

            if candidates:
                u, v, edge = rng.choice(candidates)
                selected.add(v)
                remaining_edges.discard(edge)

            else:
                # Start a new connected component
                edge = rng.choice(sorted(remaining_edges))
                u, v = edge

                if len(selected) + 2 > budget:
                    remaining_edges.discard(edge)
                    continue

                selected.update([u, v])
                remaining_edges.discard(edge)

        return selected

    genotype_nodes = sample_layer(genotype_edges, budget)
    phenotype_nodes = sample_layer(phenotype_edges, budget)

    # Shared disease node set
    return genotype_nodes | phenotype_nodes


# ============================================================
# LOAD ORIGINAL CSV
# ============================================================
def load_original_data(filepath):

    diseases_genes = defaultdict(set)
    diseases_symptoms = defaultdict(set)

    print("Loading original CSV...")

    with open(
        filepath,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        reader = csv.DictReader(f, delimiter=";")

        required_columns = {
            "disorder",
            "symptom",
            "gene_OMIM",
            "gene_symb"
        }

        if not required_columns.issubset(reader.fieldnames or []):
            raise ValueError(
                f"Missing CSV columns. Found: {reader.fieldnames}"
            )

        for row in reader:

            disease = (row.get("disorder") or "").strip()

            if not disease:
                continue

            # -----------------------------------------------
            # Disease-Symptom associations
            # -----------------------------------------------

            symptom = (row.get("symptom") or "").strip()

            if symptom:
                diseases_symptoms[disease].add(symptom)

            # -----------------------------------------------
            # Disease-Gene associations
            # -----------------------------------------------

            gene_omim = (row.get("gene_OMIM") or "").strip()
            gene_symbol = (row.get("gene_symb") or "").strip()

            # OMIM identifier is the preferred gene identifier
            if gene_omim and gene_omim != "-1":
                diseases_genes[disease].add(gene_omim)

            elif gene_symbol:
                # Fallback if no gene OMIM identifier exists
                for gene in gene_symbol.split(","):
                    gene = gene.strip()

                    if gene:
                        diseases_genes[disease].add(gene)

    print(f"Diseases with gene associations: {len(diseases_genes)}")
    print(f"Diseases with symptom associations: {len(diseases_symptoms)}")

    return diseases_genes, diseases_symptoms


# ============================================================
# PROJECT BIPARTITE NETWORK
# ============================================================

def project_disease_network(disease_features):
    """
    Project a disease-feature bipartite network
    onto its disease component.

    Two diseases are connected if they share
    at least one feature.
    """

    feature_to_diseases = defaultdict(set)

    for disease, features in disease_features.items():

        for feature in features:
            feature_to_diseases[feature].add(disease)

    edges = set()

    for feature, diseases in feature_to_diseases.items():

        for disease_a, disease_b in combinations(
            sorted(diseases), 2
        ):

            edges.add((disease_a, disease_b))

    return edges


# ============================================================
# RECONSTRUCT ORIGINAL MULTIPLEX
# ============================================================

def reconstruct_multiplex():

    diseases_genes, diseases_symptoms = load_original_data(
        INPUT_FILE
    )

    print("\nProjecting genotype network...")

    genotype_edges = project_disease_network(
        diseases_genes
    )

    print("Projecting phenotype network...")

    phenotype_edges = project_disease_network(
        diseases_symptoms
    )

    # -----------------------------------------------
    # Keep diseases with at least one edge in either
    # layer (as in the original multiplex definition)
    # -----------------------------------------------

    active_diseases = set()

    for source, target in genotype_edges:
        active_diseases.add(source)
        active_diseases.add(target)

    for source, target in phenotype_edges:
        active_diseases.add(source)
        active_diseases.add(target)

    active_diseases = sorted(active_diseases)

    print("\nOriginal multiplex statistics")
    print("--------------------------------")
    print(f"Diseases: {len(active_diseases)}")
    print(f"Genotype edges: {len(genotype_edges)}")
    print(f"Phenotype edges: {len(phenotype_edges)}")

    # -----------------------------------------------
    # Assign stable internal node IDs
    # -----------------------------------------------

    disease_to_id = {
        disease: f"D{i + 1}"
        for i, disease in enumerate(active_diseases)
    }

    genotype_edges = {
        tuple(sorted((
            disease_to_id[a],
            disease_to_id[b]
        )))
        for a, b in genotype_edges
        if a in disease_to_id and b in disease_to_id
    }

    phenotype_edges = {
        tuple(sorted((
            disease_to_id[a],
            disease_to_id[b]
        )))
        for a, b in phenotype_edges
        if a in disease_to_id and b in disease_to_id
    }

    # Save disease ID mapping for interpretation
    OUTPUT_DIR.parent.mkdir(parents=True, exist_ok=True)

    mapping_file = OUTPUT_DIR.parent / (
        f"{DATASET_NAME}_disease_mapping.json"
    )

    with open(mapping_file, "w", encoding="utf-8") as f:
        json.dump(
            {
                node_id: disease
                for disease, node_id in disease_to_id.items()
            },
            f,
            indent=2,
            ensure_ascii=False
        )

    return (
        list(disease_to_id.values()),
        genotype_edges,
        phenotype_edges
    )


# ============================================================
# CREATE MLN SAMPLE
# ============================================================

def create_sample(
    selected_nodes,
    genotype_edges,
    phenotype_edges
):

    selected_nodes = set(selected_nodes)

    layers = [
        GENOTYPE_LAYER,
        PHENOTYPE_LAYER
    ]

    # -----------------------------------------------
    # Nodes: same diseases in both layers
    # -----------------------------------------------

    nodes = []

    for layer in layers:

        for node_id in sorted(selected_nodes):

            nodes.append([
                layer,
                node_id,
                node_id
            ])

    # -----------------------------------------------
    # Intra-layer edges
    # -----------------------------------------------

    intra_edges = []

    for source, target in sorted(genotype_edges):

        if source in selected_nodes and target in selected_nodes:

            intra_edges.append([
                GENOTYPE_LAYER,
                source,
                target,
                None
            ])

    for source, target in sorted(phenotype_edges):

        if source in selected_nodes and target in selected_nodes:

            intra_edges.append([
                PHENOTYPE_LAYER,
                source,
                target,
                None
            ])

    # -----------------------------------------------
    # No inter-layer edges
    # Original dataset is uncoupled
    # -----------------------------------------------

    inter_edges = []

    # -----------------------------------------------
    # Layer metadata
    # -----------------------------------------------

    layer_direction = {
        layer: "undirected"
        for layer in layers
    }

    layer_labeled = {
        layer: False
        for layer in layers
    }

    coupling_direction = []
    coupling_labeled = []

    return {
        "layers": layers,
        "nodes": nodes,
        "intra_edges": intra_edges,
        "inter_edges": inter_edges,
        "layer_direction": layer_direction,
        "coupling_direction": coupling_direction,
        "layer_labeled": layer_labeled,
        "coupling_labeled": coupling_labeled
    }


# ============================================================
# GENERATE SAMPLES
# ============================================================

def generate_samples():

    rng = random.Random(RANDOM_SEED)

    # Reconstruct original multiplex directly from CSV
    (
        available_nodes,
        genotype_edges,
        phenotype_edges
    ) = reconstruct_multiplex()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("\nGenerating samples...")
    print("--------------------------------")

    for budget in NODE_BUDGETS:

        if budget > len(available_nodes):
            print(f"Skipping budget {budget}")
            continue

        print(f"\nNode budget: {budget}")

        seen_samples = set()

        for sample_idx in range(SAMPLES_PER_BUDGET):

            # Sample unique disease sets
            selected_nodes = frozenset(sample_multiplex_nodes(budget, genotype_edges, phenotype_edges, rng))

            while selected_nodes in seen_samples:

                selected_nodes = frozenset(sample_multiplex_nodes(budget, genotype_edges, phenotype_edges, rng))

            seen_samples.add(selected_nodes)

            # Create MLN
            sample = create_sample(
                selected_nodes=selected_nodes,
                genotype_edges=genotype_edges,
                phenotype_edges=phenotype_edges
            )

            # Save
            filename = (
                f"{DATASET_NAME}_nodebudget_{budget}"
                f"_sample_{sample_idx:03d}.json"
            )

            output_path = OUTPUT_DIR / filename

            with open(
                output_path,
                "w",
                encoding="utf-8"
            ) as f:

                json.dump(
                    sample,
                    f,
                    indent=2,
                    ensure_ascii=False
                )

        print(
            f"Generated {SAMPLES_PER_BUDGET} "
            f"samples with {budget} diseases."
        )

    print("\n================================")
    print("SAMPLING COMPLETED")
    print("================================")

    print(f"Output: {OUTPUT_DIR}")
    print(
        f"Total samples: "
        f"{len(NODE_BUDGETS) * SAMPLES_PER_BUDGET}"
    )


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":
    generate_samples()
