
import csv
import json
import random

from pathlib import Path
from collections import defaultdict

from mln_config import RANDOM_SEED, SAMPLES_PER_BUDGET


# ===================================================
# CONFIGURATION
# ===================================================

DATASET_NAME = "euair"

EDGE_CSV = Path("euair_edges.csv")

OUTPUT_DIR = Path(
    "real_mlns/original/multiplex_uncoupled_euair_connected"
)


NODE_BUDGETS = [5, 10, 15, 25]


# ===================================================
# RECONSTRUCT MULTIPLEX
# ===================================================

def reconstruct_multiplex():

    available_nodes = set()

    layer_edges = defaultdict(set)

    with open(
        EDGE_CSV,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        reader = csv.DictReader(f)

        required_columns = {
            "source",
            "target",
            "weight",
            "layer"
        }

        if not required_columns.issubset(reader.fieldnames or []):
            print(reader.fieldnames)
            raise ValueError(
                f"CSV must contain columns: {required_columns}"
            )
 

        for row in reader:

            source = row["source"]
            target = row["target"]
            layer = row["layer"]

            # Ignore incomplete rows
            if not source or not target or not layer:
                continue

            # Weight intentionally ignored

            available_nodes.add(source)
            available_nodes.add(target)

            layer_edges[layer].add(
                (source, target)
            )

    return (
        available_nodes,
        dict(layer_edges)
    )


# ===================================================
# CREATE SAMPLE
# ===================================================

def sample_layer_nodes(budget, edges, rng):

    edges = sorted(edges)

    if not edges or budget < 2:
        return set()

    adjacency = defaultdict(list)

    for u, v in edges:
        adjacency[u].append(v)
        adjacency[v].append(u)

    selected = set()
    remaining_edges = set(edges)

    while len(selected) < budget and remaining_edges:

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
            edge = rng.choice(sorted(remaining_edges))
            u, v = edge

            if len(selected) + 2 > budget:
                remaining_edges.discard(edge)
                continue

            selected.update([u, v])
            remaining_edges.discard(edge)

    return frozenset(selected)

def create_sample(
    selected_nodes,
    layer_edges
):

    selected_nodes = set(selected_nodes)

    # -----------------------------------------------
    # Intra-layer edges
    # -----------------------------------------------

    intra_edges = []

    active_layers = []

    for layer in sorted(layer_edges):

        induced_edges = []

        for source, target in sorted(layer_edges[layer]):

            if (
                source in selected_nodes
                and target in selected_nodes
            ):

                induced_edges.append([
                    layer,
                    source,
                    target,
                    None
                ])

        # Only retain layers with induced edges
        if induced_edges:

            active_layers.append(layer)

            intra_edges.extend(induced_edges)

    # -----------------------------------------------
    # Nodes: same nodes in all active layers
    # -----------------------------------------------

    nodes = []

    for layer in active_layers:

        for node_id in sorted(selected_nodes):

            nodes.append([
                layer,
                node_id,
                node_id
            ])

    # -----------------------------------------------
    # Inter-layer edges
    # -----------------------------------------------

    inter_edges = []

    # -----------------------------------------------
    # Layer metadata
    # -----------------------------------------------

    layer_direction = {
        layer: "directed"
        for layer in active_layers
    }

    layer_labeled = {
        layer: False
        for layer in active_layers
    }

    coupling_direction = []
    coupling_labeled = []

    return {
        "layers": active_layers,
        "nodes": nodes,
        "intra_edges": intra_edges,
        "inter_edges": inter_edges,
        "layer_direction": layer_direction,
        "coupling_direction": coupling_direction,
        "layer_labeled": layer_labeled,
        "coupling_labeled": coupling_labeled
    }


# ===================================================
# GENERATE SAMPLES
# ===================================================

def generate_samples():

    rng = random.Random(RANDOM_SEED)

    # -----------------------------------------------
    # Reconstruct original multiplex from CSV
    # -----------------------------------------------

    (
        available_nodes,
        layer_edges
    ) = reconstruct_multiplex()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\nReconstructed EUAIR multiplex")
    print("--------------------------------")

    print(
        f"Available nodes: {len(available_nodes)}"
    )

    print(
        f"Available layers: {len(layer_edges)}"
    )

    print(
        f"Total edges: "
        f"{sum(len(edges) for edges in layer_edges.values())}"
    )

    print("\nGenerating samples...")
    print("--------------------------------")

    total_samples = 0

    # -----------------------------------------------
    # Iterate over node budgets
    # -----------------------------------------------
    all_edges = set().union(*layer_edges.values())
    for budget in NODE_BUDGETS:

        if budget > len(available_nodes):

            print(
                f"Skipping budget {budget}: "
                f"only {len(available_nodes)} nodes available."
            )

            continue

        # Number of possible unique node combinations
        from math import comb

        possible_samples = comb(
            len(available_nodes),
            budget
        )

        if possible_samples < SAMPLES_PER_BUDGET:

            raise ValueError(
                f"Cannot generate {SAMPLES_PER_BUDGET} "
                f"unique samples for budget {budget}. "
                f"Only {possible_samples} combinations exist."
            )

        print(
            f"\nNode budget: {budget}"
        )

        seen_samples = set()

        sample_idx = 0

        active_layer_counts = []

        while sample_idx < SAMPLES_PER_BUDGET:

            # ---------------------------------------
            # Sample unique airport sets
            # ---------------------------------------
            selected_nodes = sample_layer_nodes(
                budget,
                all_edges,
                rng,
            )

            if selected_nodes in seen_samples:
                continue

            seen_samples.add(selected_nodes)

            # ---------------------------------------
            # Create multiplex sample
            # ---------------------------------------

            sample = create_sample(
                selected_nodes=selected_nodes,
                layer_edges=layer_edges
            )
            if len(sample["layers"]) < 2:
               continue
            active_layer_counts.append(
                len(sample["layers"])
            )

            # ---------------------------------------
            # Save sample
            # ---------------------------------------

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

            sample_idx += 1

        # -------------------------------------------
        # Statistics
        # -------------------------------------------

        avg_layers = (
            sum(active_layer_counts)
            / len(active_layer_counts)
        )

        print(
            f"Generated {sample_idx} samples "
            f"with {budget} nodes."
        )

        print(
            f"Average active layers: {avg_layers:.2f}"
        )

        print(
            f"Min active layers: {min(active_layer_counts)}"
        )

        print(
            f"Max active layers: {max(active_layer_counts)}"
        )

        total_samples += sample_idx

    # -----------------------------------------------
    # Final summary
    # -----------------------------------------------

    print("\n================================")
    print("SAMPLING COMPLETED")
    print("================================")

    print(
        f"Output: {OUTPUT_DIR}"
    )

    print(
        f"Total samples: {total_samples}"
    )


# ===================================================
# MAIN
# ===================================================

if __name__ == "__main__":

    generate_samples()
