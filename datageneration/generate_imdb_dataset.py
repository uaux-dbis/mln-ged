
from pathlib import Path
from collections import Counter
from itertools import combinations
import random
import json
import math

from mln_config import RANDOM_SEED, SAMPLES_PER_BUDGET

# =====================================================
# CONFIGURATION
# =====================================================

from pathlib import Path

DATASET_NAME = "imdb_mlh"

ROOT_DIR = Path("Co-MLHAN")
DATA_DIR = ROOT_DIR / "data" / DATASET_NAME

OUTPUT_DIR = (
    Path("real_mlns")
    / "original"
    / f"multilayer_{DATASET_NAME}_connected"
)

NODE_BUDGETS = [10, 15, 25, 50]

NODES_FILE = DATA_DIR / "nodes.txt"
EDGES_FILE = DATA_DIR / "edges.txt"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# =====================================================
# FILE READER
# =====================================================

def read_tokens(path):
    if not path.exists():
        return []
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            rows.append(line.split())
    return rows


# =====================================================
# DATASET INVENTORY
# =====================================================


def inspect_dataset():
    print("\n========================================")
    print("DATASET INVENTORY")
    print("========================================")
    print(f"Dataset: {DATASET_NAME}")
    print(f"Directory: {DATA_DIR}")

    if not DATA_DIR.exists():
        raise FileNotFoundError(DATA_DIR)

    print("\nFiles:")
    for path in sorted(DATA_DIR.iterdir()):
        if path.is_file():
            print(f"  {path.name:30s} {path.stat().st_size:12,d} bytes")

    # ---------------------------------------------
    # Nodes
    # ---------------------------------------------
    node_rows = read_tokens(NODES_FILE)
    node_types = Counter()
    layer_nodes = Counter()

    for row in node_rows:
        if len(row) != 3:
            raise ValueError(f"Invalid node row: {row}")

        layer, node_type, node_id = row
        node_types[node_type] += 1
        layer_nodes[int(layer)] += 1

    print("\nNode types:")
    for node_type, count in sorted(node_types.items()):
        print(f"  {node_type}: {count:,}")

    print("\nNodes per layer:")
    for layer, count in sorted(layer_nodes.items()):
        print(f"  Layer {layer}: {count:,}")

    # ---------------------------------------------
    # Intra-layer edges
    # ---------------------------------------------
    edge_rows = read_tokens(EDGES_FILE)
    edge_types = Counter()
    edges_per_layer = Counter()

    for row in edge_rows:
        if len(row) != 4:
            raise ValueError(f"Invalid edge row: {row}")

        layer, edge_type, source, target = row
        edge_types[edge_type] += 1
        edges_per_layer[int(layer)] += 1

    print("\nIntra-layer edge types:")
    for edge_type, count in sorted(edge_types.items()):
        print(f"  {edge_type}: {count:,}")

    print("\nIntra-layer edges per layer:")
    for layer, count in sorted(edges_per_layer.items()):
        print(f"  Layer {layer}: {count:,}")

    # ---------------------------------------------
    # Meta-path files
    # ---------------------------------------------
    excluded = {
        "nodes.txt",
        "edges.txt",
        "positives.txt",
        "features_EL.txt",
        "features_NL.txt"
    }

    metapath_files = [
    DATA_DIR / name
    for name in [
        "MAM.txt",
        "MDM.txt",
        "MAM_across.txt",
        "MDM_across.txt"
    ]
    if (DATA_DIR / name).exists()
]


    print("\nMeta-path statistics:")

    intra_metapaths = Counter()
    across_metapaths = Counter()
    across_layer_pairs = Counter()

    for path in metapath_files:
        rows = read_tokens(path)
        is_across = path.stem.endswith("_across")

        if is_across:
            across_metapaths[path.name] = len(rows)

            for row in rows:
                if len(row) != 5:
                    raise ValueError(
                        f"Invalid across meta-path row in {path.name}: {row}"
                    )

                layer1, layer2, source, target, count = row
                across_layer_pairs[
                    (int(layer1), int(layer2))
                ] += 1
        else:
            intra_metapaths[path.name] = len(rows)

        print(
            f"  {path.name:30s} "
            f"{len(rows):12,d} "
            f"{'INTER-LAYER' if is_across else 'INTRA-LAYER'}"
        )

    print("\nInter-layer meta-path connections:")

    #for pair, count in sorted(across_layer_pairs.items()):
    #    print(f"  Layer {pair[0]} -> Layer {pair[1]}: {count:,}")

    print("\n========================================")


# =====================================================
# RECONSTRUCT MULTILAYER NETWORK
# =====================================================


def reconstruct_multilayer():
 nodes = []
 node_instances = set()
 available_nodes = set()

 for row in read_tokens(NODES_FILE):
    layer, node_type, node_id = row
    layer = int(layer)
    node_id = int(node_id)

    node_key = (str(node_id) + str(node_type)+str(layer))

    node = (layer, node_key, node_type)
    nodes.append(node)
    available_nodes.add((layer,node_key))

 layers = sorted({layer for layer, _, _ in nodes})

# ---------------------------------------------
# Original intra-layer edges (deduplicated)
# ---------------------------------------------
 intra_edges = []
 seen_intra_edges = set()

 for row in read_tokens(EDGES_FILE):
    layer, edge_type, source, target = row

    layer = int(layer)
    source = str(source) + str(edge_type[0])+str(layer)
    target = str(target) + str(edge_type[1])+str(layer)

    edge = (layer, source, target, edge_type)

    if edge not in seen_intra_edges:
        intra_edges.append(edge)
        seen_intra_edges.add(edge)

# ---------------------------------------------
# Inter-layer edges (deduplicated)
# ---------------------------------------------
 metapaths = {}
 inter_edges = []
 seen_inter_edges = set()

 excluded = {
    "nodes.txt",
    "edges.txt",
    "positives.txt",
    "features_EL.txt",
    "features_NL.txt"
 }

 for path in sorted(DATA_DIR.glob("*_across.txt")):
    if path.name in excluded:
        continue

    path_type = path.stem

    rows = []

    for row in read_tokens(path):
        if len(row) != 5:
            raise ValueError(
                f"Invalid across meta-path row: {row}"
            )

        layer1, layer2, source, target, count = row

        edge = (
            int(layer1),
            str(source) + str(path_type[0])+str(layer1),
            int(layer2),
            str(target) + str(path_type[1])+str(layer2),
            path_type
        )

        if edge not in seen_inter_edges:
            inter_edges.append(edge)
            seen_inter_edges.add(edge)

 print("\nRECONSTRUCTION SUMMARY")
 print("--------------------------------")
 print(f"Layers:              {len(layers)}")
 print(f"Node instances:      {len(nodes):,}")
 print(f"Unique entities:     {len(available_nodes):,}")
 print(f"Intra-layer edges:   {len(intra_edges):,}")
 print(f"Inter-layer relations from meta-paths: {len(inter_edges):,}")

 return (
        available_nodes,
        nodes,
        intra_edges,
        inter_edges,
        metapaths,
        layers
    )




# =====================================================
# CREATE SAMPLE
# =====================================================

def create_sample(selected_nodes, nodes, intra_edges, inter_edges, metapaths):
    selected_nodes = set(selected_nodes)
    # Keep only actual node-layer memberships
    sample_nodes = [
        [layer, node_id, node_type]
        for layer, node_id, node_type in nodes
        if (layer,node_id) in selected_nodes
    ]
    sample_layers =  list(set([layer for layer, node_id, node_type in nodes
        if (layer,node_id) in selected_nodes
    ]))



    # Only retain original intra-layer edges
    sample_intra_edges = [
        [layer, source, target, edge_type]
        for layer, source, target, edge_type in intra_edges
        if (layer,source) in selected_nodes
        and (layer,target) in selected_nodes
    ]

    # Only retain original inter-layer edges
    sample_inter_edges = [
        [layer1, source, layer2, target, edge_type]
        for layer1,source, layer2, target, edge_type in inter_edges
        if (layer1,source) in selected_nodes
        and (layer2,target) in selected_nodes
    ]


    # Only layers that actually occur in this sample

    layer_direction = {
        layer: "directed" for layer in sample_layers
    }
    layer_labeled = {
        layer: False for layer in sample_layers
    }

    coupling_direction = []
    coupling_labeled = []

    return {
        "layers": sample_layers,
        "nodes": sample_nodes,
        "intra_edges": sample_intra_edges,
        "inter_edges": sample_inter_edges,
        "layer_direction": layer_direction,
        "coupling_direction": coupling_direction,
        "layer_labeled": layer_labeled,
        "coupling_labeled": coupling_labeled
    }


# =====================================================
# GENERATE SAMPLES
# =====================================================

import random

import random
from collections import defaultdict


def sample_nodes(budget, nodes, intra_edges, inter_edges, rng):

    # Combine edges
    all_edges = [
        (layer, source, layer, target, label)
        for layer, source, target, label in intra_edges
    ] + [
        (layer1, source, layer2, target, label)
        for layer1, source, layer2, target, label in inter_edges
    ]

    if not all_edges:
        return set()

    # Build adjacency
    adjacency = defaultdict(list)

    for edge in all_edges:
        sl, source, tl, target, label = edge

        u = (sl, source)
        v = (tl, target)

        adjacency[u].append((v, edge))
        adjacency[v].append((u, edge))

    selected_nodes = set()
    selected_edges = set()

    # Available edges
    remaining_edges = set(all_edges)

    while len(selected_nodes) < budget and remaining_edges:

        # Find edges connecting to current sample
        candidates = []

        for node in sorted(selected_nodes):
            for neighbor, edge in adjacency[node]:
                if (
                    neighbor not in selected_nodes
                    and edge in remaining_edges
                ):
                    candidates.append((neighbor, edge))

        if candidates:
            # Expand existing component
            neighbor, edge = rng.choice(candidates)

            selected_nodes.add(neighbor)
            selected_edges.add(edge)
            remaining_edges.discard(edge)

        else:
            # Start a new component with a random edge
            edge = rng.choice(sorted(remaining_edges))

            sl, source, tl, target, label = edge

            new_nodes = {
                (sl, source),
                (tl, target)
            }

            if len(selected_nodes | new_nodes) > budget:
                remaining_edges.discard(edge)
                continue

            selected_nodes.update(new_nodes)
            selected_edges.add(edge)
            remaining_edges.discard(edge)

    return frozenset(selected_nodes)

def generate_samples():
    rng = random.Random(RANDOM_SEED)

    (
        available_nodes,
        nodes,
        intra_edges,
        inter_edges,
        metapaths,
        layers
    ) = reconstruct_multilayer()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    available_nodes = sorted(available_nodes)

    print("\nGenerating samples...")
    print("--------------------------------")

    total_samples = 0

    for budget in NODE_BUDGETS:
        if budget > len(available_nodes):
            print(f"Skipping budget {budget}")
            continue

        print(f"\nNode budget: {budget}")

        seen_samples = set()
        max_unique = math.comb(len(available_nodes), budget)
        target_samples = min(SAMPLES_PER_BUDGET, max_unique)

        sample_idx = 0

        while sample_idx < target_samples:
            selected_nodes = sample_nodes(budget, available_nodes, intra_edges, inter_edges, rng)
            if selected_nodes in seen_samples:
                continue

            seen_samples.add(selected_nodes)

            sample = create_sample(
                selected_nodes=selected_nodes,
                nodes=nodes,
                intra_edges=intra_edges,
                inter_edges=inter_edges,
                metapaths=metapaths
            )
            if len(sample["intra_edges"]) > 1 and len(sample["inter_edges"]) > 1 and len(sample["layers"])>1:
             filename = (
                f"{DATASET_NAME}_nodebudget_{budget}"
                f"_sample_{sample_idx:03d}.json"
            )

             output_path = OUTPUT_DIR / filename

             with open(output_path, "w", encoding="utf-8") as f:
                json.dump(sample, f, indent=2, ensure_ascii=False)

             sample_idx += 1
             total_samples += 1

        print(
            f"Generated {sample_idx} samples "
            f"with {budget} entities."
        )

    print("\n================================")
    print("SAMPLING COMPLETED")
    print("================================")
    print(f"Output: {OUTPUT_DIR}")
    print(f"Total samples: {total_samples}")


# =====================================================
# MAIN
# =====================================================

if __name__ == "__main__":
    inspect_dataset()
    generate_samples()
