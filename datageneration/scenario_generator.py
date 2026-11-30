
import random
import copy
from itertools import combinations
import json
from pathlib import Path

from mln_config import RANDOM_SEED

# ============================================================
# Helpers
# ============================================================

def _replica_ids(data):
    layers_per_node = {}

    for layer, node_id, _ in data["nodes"]:
        layers_per_node.setdefault(node_id, set()).add(layer)

    return {
        node_id
        for node_id, layers in layers_per_node.items()
        if len(layers) > 1
    }


def _random_edge_label(data, rng):
    labels = [
        e[3] for e in data["intra_edges"] if e[3] is not None
    ] + [
        e[4] for e in data["inter_edges"] if e[4] is not None
    ]

    return rng.choice(labels) if labels else None


def _intra_edge_add(data, rng):
    nodes_by_layer = {l: [] for l in data["layers"]}

    for l, node_id, _ in data["nodes"]:
        nodes_by_layer[l].append(node_id)

    candidates = []

    for layer, nodes in nodes_by_layer.items():
        directed = (
            data["layer_direction"].get(layer, "undirected")
            == "directed"
        )

        for u in nodes:
            for v in nodes:
                if u == v:
                    continue

                if not directed and str(u) > str(v):
                    continue

                exists = any(
                    e[0] == layer
                    and (
                        (e[1], e[2]) == (u, v)
                        or (
                            not directed
                            and (e[1], e[2]) == (v, u)
                        )
                    )
                    for e in data["intra_edges"]
                )

                if not exists:
                    candidates.append((layer, u, v))

    if not candidates:
        return False

    layer, u, v = rng.choice(candidates)

    data["intra_edges"].append(
        (layer, u, v, _random_edge_label(data, rng))
    )
    return True


def _edge_modification(data, rng):
    """Randomly add or delete an intralayer edge."""
    if len(data["intra_edges"]) == 0 or rng.randint(0, 1) == 1:
        return _intra_edge_add(data, rng)

    data["intra_edges"].pop(
        rng.randrange(len(data["intra_edges"]))
    )
    return True


def _coupling_modification(data, rng, coupling_mode):
    """
    Add or delete one interlayer coupling.

    Preserves the coupling restrictions used by the hybrid generator.
    """

    replicas = _replica_ids(data)
    nodes_by_layer = {l: [] for l in data["layers"]}

    for layer, node_id, _ in data["nodes"]:
        nodes_by_layer[layer].append(node_id)

    def allowed(la, u, lb, v):
        u_rep = u in replicas
        v_rep = v in replicas

        if coupling_mode == "uncoupled":
            return not u_rep and not v_rep

        if coupling_mode == "replica_coupled":
            if not u_rep and not v_rep:
                return True
            return u_rep and v_rep and u == v

        if coupling_mode == "relation_coupled":
            return True

        raise ValueError(f"Unknown coupling mode: {coupling_mode}")

    # Randomly choose whether to add or delete.
    can_delete = bool(data["inter_edges"])
    action = rng.choice(
        ["delete", "add"] if can_delete else ["add"]
    )

    if action == "delete":
        edge = data["inter_edges"].pop(
            rng.randrange(len(data["inter_edges"]))
        )

        la, u, lb, v, label = edge

        direction = data["coupling_direction"].get(
            (la, lb),
            data["coupling_direction"].get(
                (lb, la), "undirected"
            ),
        )

        if direction == "directed":
            reverse = (lb, v, la, u, label)

            if reverse in data["inter_edges"]:
                data["inter_edges"].remove(reverse)

        return True

    candidates = []

    for la_index, la in enumerate(data["layers"]):
        for lb in data["layers"]:
          if la != lb:
            for u in nodes_by_layer[la]:
                for v in nodes_by_layer[lb]:
                    if not allowed(la, u, lb, v):
                        continue

                    exists = any(
                        (e[0], e[1], e[2], e[3]) == (la, u, lb, v)
                        or (
                            data["coupling_direction"].get(
                                (la, lb), "undirected"
                            ) == "undirected"
                            and (e[0], e[1], e[2], e[3])
                            == (lb, v, la, u)
                        )
                        for e in data["inter_edges"]
                    )

                    if not exists:
                        candidates.append((la, u, lb, v))

    if not candidates:
        return False

    la, u, lb, v = rng.choice(candidates)
    label = _random_edge_label(data, rng)

    data["inter_edges"].append((la, u, lb, v, label))

    direction = data["coupling_direction"].get(
        (la, lb),
        data["coupling_direction"].get((lb, la), "undirected"),
    )

    if direction == "directed":
        data["inter_edges"].append((lb, v, la, u, label))

    return True


def _single_node_modification(data, rng):
    """Add or delete one non-replicated node."""

    replicas = _replica_ids(data)

    singles = [
        (l, i) for l, i, _ in data["nodes"]
        if i not in replicas
    ]

    action = rng.choice(
        ["add", "delete"] if singles else ["add"]
    )

    if action == "delete":
        layer, node_id = rng.choice(singles)

        data["nodes"] = [
            n for n in data["nodes"]
            if not (n[0] == layer and n[1] == node_id)
        ]

        data["intra_edges"] = [
            e for e in data["intra_edges"]
            if not (e[0] == layer and node_id in e[1:3])
        ]

        data["inter_edges"] = [
            e for e in data["inter_edges"]
            if not (
                (e[0] == layer and e[1] == node_id)
                or (e[2] == layer and e[3] == node_id)
            )
        ]

        return True

    used = {node_id for _, node_id, _ in data["nodes"]}
    index = 1

    while f"S{index}" in used:
        index += 1

    layer = rng.choice(data["layers"])
    labels = [
        label for _, _, label in data["nodes"]
        if label is not None
    ]

    label = rng.choice(labels) if labels else None

    data["nodes"].append((layer, f"S{index}", label))
    return True

def _replica_modification(data, rng):
    """Add or delete one complete replica group."""

    replicas = _replica_ids(data)

    action = rng.choice(
        ["add", "delete"] if replicas else ["add"]
    )

    if action == "delete":
        node_id = rng.choice(sorted(replicas))

        data["nodes"] = [
            n for n in data["nodes"]
            if n[1] != node_id
        ]

        data["intra_edges"] = [
            e for e in data["intra_edges"]
            if node_id not in e[1:3]
        ]

        data["inter_edges"] = [
            e for e in data["inter_edges"]
            if e[1] != node_id and e[3] != node_id
        ]

        return True

    # Add replica group
    used = {node_id for _, node_id, _ in data["nodes"]}
    index = 1

    while f"S{index}" in used:
        index += 1

    node_id = f"S{index}"

    labels = [
        label for _, _, label in data["nodes"]
        if label is not None
    ]

    

    for layer in data["layers"]:
        label = rng.choice(labels) if labels else None
        data["nodes"].append((layer, node_id, label))

    return True

def _delete_layer(data, rng):
    """Remove one layer and all associated nodes and edges."""
    if len(data["layers"]) <= 1:
        return False

    layer = rng.choice(data["layers"])

    data["layers"].remove(layer)

    removed_nodes = {
        (l, i)
        for l, i, _ in data["nodes"]
        if l == layer
    }

    data["nodes"] = [
        node for node in data["nodes"]
        if node[0] != layer
    ]

    data["intra_edges"] = [
        edge for edge in data["intra_edges"]
        if edge[0] != layer
    ]

    data["inter_edges"] = [
        edge for edge in data["inter_edges"]
        if edge[0] != layer and edge[2] != layer
    ]

    data["layer_direction"].pop(layer, None)
    data["layer_labeled"].pop(layer, None)

    for pair in list(data["coupling_direction"]):
        if layer in pair:
            del data["coupling_direction"][pair]

    for pair in list(data["coupling_labeled"]):
        if layer in pair:
            del data["coupling_labeled"][pair]

    return True

def _insert_layer(
    data,
    rng,
    min_nodes=1,
    max_nodes=5,
    max_couplings_per_layer=5,
):
    """Insert a new independent layer with random nodes and couplings."""

    if min_nodes < 0 or max_nodes < min_nodes:
        raise ValueError("Invalid node count range")

    existing_layers = set(data["layers"])

    index = 1
    while f"L{index}" in existing_layers:
        index += 1

    new_layer = f"L{index}"

    # Create a new layer.
    data["layers"].append(new_layer)

    # Inherit a random layer's configuration.
    template_layer = rng.choice(
        [l for l in data["layers"] if l != new_layer]
    )

    data["layer_direction"][new_layer] = (
        data["layer_direction"].get(template_layer, "undirected")
    )
    data["layer_labeled"][new_layer] = (
        data["layer_labeled"].get(template_layer, True)
    )

    # Multilayer nodes have globally unique IDs.
    existing_ids = {
        node_id for _, node_id, _ in data["nodes"]
    }

    node_count = rng.randint(min_nodes, max_nodes)

    existing_labels = [
        label for _, _, label in data["nodes"]
        if label is not None
    ]

    for _ in range(node_count):
        node_index = 1
        while f"M{node_index}" in existing_ids:
            node_index += 1

        node_id = f"M{node_index}"
        existing_ids.add(node_id)

        label = (
            rng.choice(existing_labels)
            if existing_labels else None
        )

        data["nodes"].append((new_layer, node_id, label))

    # Couple the new layer to existing layers using random relations.
    old_layers = [
        layer for layer in data["layers"]
        if layer != new_layer
    ]

    possible_pairs = [
        (old_layer, new_layer)
        for old_layer in old_layers
    ]

    coupling_count = min(
        rng.randint(0, max_couplings_per_layer),
        len(possible_pairs) * max(1, node_count),
    )

    rng.shuffle(possible_pairs)
    used_couplings = 0

    for old_layer, target_layer in possible_pairs:
        if used_couplings >= coupling_count:
            break

        old_nodes = [
            node_id for layer, node_id, _ in data["nodes"]
            if layer == old_layer
        ]
        new_nodes = [
            node_id for layer, node_id, _ in data["nodes"]
            if layer == target_layer
        ]

        if not old_nodes or not new_nodes:
            continue

        # Select random node pairs without duplicating couplings.
        candidates = [
            (u, v)
            for u in old_nodes
            for v in new_nodes
        ]
        rng.shuffle(candidates)

        direction = "undirected"

        data["coupling_direction"][
            (old_layer, target_layer)
        ] = direction

        data["coupling_labeled"][
            (old_layer, target_layer)
        ] = False

        added_for_pair = 0

        for u, v in candidates:
            if added_for_pair >= coupling_count - used_couplings:
                break

            exists = any(
                (e[0], e[1], e[2], e[3]) in (
                    (old_layer, u, target_layer, v),
                    (target_layer, v, old_layer, u),
                )
                for e in data["inter_edges"]
            )

            if exists:
                continue

            data["inter_edges"].append(
                (old_layer, u, target_layer, v, None)
            )
            added_for_pair += 1
            used_couplings += 1

    return True


def edit_multilayer_layers(
    data,
    operation,
    seed=None,
    min_nodes=1,
    max_nodes=5,
    max_couplings_per_layer=5,
):
    """
    operation:
        1 = insert one layer
        2 = delete one layer
        3 = insert one layer and delete another existing layer
    """
    import copy
    import random

    result = copy.deepcopy(data)
    rng = random.Random(seed)

    if operation == 1:
        success = _insert_layer(
            result,
            rng,
            min_nodes=min_nodes,
            max_nodes=max_nodes,
            max_couplings_per_layer=max_couplings_per_layer,
        )

        if not success:
            raise ValueError("Layer insertion failed")

    elif operation == 2:
        success = _delete_layer(result, rng)

        if not success:
            raise ValueError("Layer deletion failed")

    elif operation == 3:
        # Insert first, so the original layer count is preserved
        # after the subsequent deletion.
        success = _insert_layer(
            result,
            rng,
            min_nodes=min_nodes,
            max_nodes=max_nodes,
            max_couplings_per_layer=max_couplings_per_layer,
        )

        if not success:
            raise ValueError("Layer insertion failed")

        # Exclude the newly inserted layer from deletion.
        # The newly inserted layer is the last layer in the list.
        new_layer = result["layers"][-1]
        deletable_layers = [
            layer for layer in result["layers"]
            if layer != new_layer
        ]

        if not deletable_layers:
            raise ValueError("No original layer available for deletion")

        layer_to_delete = rng.choice(deletable_layers)

        # Reuse the existing deletion logic while ensuring that
        # the newly inserted layer is not selected.
        original_choice = rng.choice
        rng.choice = lambda seq: (
            layer_to_delete if seq == result["layers"] else original_choice(seq)
        )

        try:
            success = _delete_layer(result, rng)
        finally:
            rng.choice = original_choice

        if not success:
            raise ValueError("Layer deletion failed")

    else:
        raise ValueError(
            "operation must be 1 (insert), 2 (delete), or 3 (replace)"
        )

    return result

def _perform_edits(data, n_edits, operations, seed=None):
    if n_edits < 0:
        raise ValueError("n_edits must be >= 0")

    result = copy.deepcopy(data)
    rng = random.Random(seed)

    for _ in range(n_edits):
        # Retry other operations if the chosen one is impossible.
        available = operations.copy()
        rng.shuffle(available)
        #print(operations)
        for operation in available:
            if operation(result, rng):
                break
        else:
           print(
                "Cannot perform all requested edits: "
                "no valid operation is available."
            )
           break

    return result


# ============================================================
# Multiplex edit scenarios
# ============================================================

def edit_multiplex_edges(data, n_edits, seed=None):
    """Add/delete 3, 5, 10, or 20 intralayer edges."""
    if n_edits not in {3, 5, 10, 20}:
        raise ValueError("n_edits must be 3, 5, 10, or 20")

    return _perform_edits(
        data, n_edits, [_edge_modification], seed
    )


def edit_multiplex_couplings(
    data, n_edits, coupling_mode, seed=None
):
    """Add/delete 3, 5, 10, or 20 interlayer couplings."""
    if n_edits not in {3, 5, 10, 20}:
        raise ValueError("n_edits must be 3, 5, 10, or 20")

    def operation(d, rng):
        return _coupling_modification(d, rng, coupling_mode)

    return _perform_edits(data, n_edits, [operation], seed)


def edit_multiplex_mixed(
    data, n_edits, coupling_mode, seed=None
):
    """Mix intralayer edge, coupling, and replica node modifications."""
    if n_edits not in {3, 5, 10, 20}:
        raise ValueError("n_edits must be 3, 5, 10, or 20")

    def coupling(d, rng):
        return _coupling_modification(d, rng, coupling_mode)
    
    return _perform_edits(
        data, n_edits,
        [_edge_modification, coupling, _replica_modification],
        seed,
    )


# ============================================================
# Hybrid edit scenarios
# ============================================================

def edit_hybrid_edges(data, n_edits, seed=None):
    if n_edits not in {5, 10,20}:
        raise ValueError("n_edits must be 5 or 10 or 20")

    return _perform_edits(
        data, n_edits, [_edge_modification], seed
    )


def edit_hybrid_couplings(
    data, n_edits, coupling_mode, seed=None
):
    if n_edits not in {5, 10}:
        raise ValueError("n_edits must be 5 or 10")

    def operation(d, rng):
        return _coupling_modification(d, rng, coupling_mode)

    return _perform_edits(data, n_edits, [operation], seed)


def edit_hybrid_nodes(data, n_edits, seed=None):
    if n_edits not in {5, 10}:
        raise ValueError("n_edits must be 5 or 10")

    return _perform_edits(
        data, n_edits, [_single_node_modification], seed
    )

def edit_multiplex_nodes(data, n_edits, seed=None):
    if n_edits not in {5, 10}:
        raise ValueError("n_edits must be 5 or 10")

    return _perform_edits(
        data, n_edits, [_replica_modification], seed
    )

def edit_hybrid_mixed(
    data, n_edits, coupling_mode, seed=None
):
    if n_edits not in {3, 5, 10, 20}:
        raise ValueError("n_edits must be 3, 5, 10, or 20")

    def coupling(d, rng):
        return _coupling_modification(d, rng, coupling_mode)

    return _perform_edits(
        data, n_edits,
        [_edge_modification, coupling, _single_node_modification],
        seed,
    )

def save_mln(graph, filepath):
    data = {
        "layers": graph["layers"],
        "nodes": graph["nodes"],
        "intra_edges": graph["intra_edges"],
        "inter_edges": graph["inter_edges"],
        "layer_direction": graph["layer_direction"],
        "coupling_direction": [
            [list(key), value]
            for key, value in graph["coupling_direction"].items()
        ],
        "layer_labeled": graph["layer_labeled"],
        "coupling_labeled": [
            [list(key), value]
            for key, value in graph["coupling_labeled"].items()
        ],
    }

    with open(filepath, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False)

def edit_partially_layer_alignment(edited_data, original_data, seed=None):
    """
    Keep some layer names shared with the original network and rename
    the remaining layers so that their names do not overlap.
    """
    data = copy.deepcopy(edited_data)
    rng = random.Random(seed)

    original_layers = set(original_data["layers"])
    edited_layers = list(data["layers"])

    common_layers = [
        layer for layer in edited_layers
        if layer in original_layers
    ]

    # Partial alignment requires at least three layers
    # (so both retained and renamed subsets are non-trivial).
    if len(edited_layers) < 3 or not common_layers:
        raise ValueError(
            "Partial alignment requires at least three edited layers "
            "and at least one layer shared with the original."
        )

    keep_count = rng.randint(
        1, min(len(common_layers), len(edited_layers) - 1)
    )
    kept_layers = set(rng.sample(common_layers, keep_count))

    unavailable_names = original_layers | set(edited_layers)
    rename_map = {}

    for idx, layer in enumerate(edited_layers, start=1):
        if layer in kept_layers:
            rename_map[layer] = layer
        else:
            candidate = f"P{idx}"
            suffix = 1

            while candidate in unavailable_names:
                candidate = f"P{idx}_{suffix}"
                suffix += 1

            rename_map[layer] = candidate
            unavailable_names.add(candidate)

    return _rename_layers(data, rename_map)

def edit_free_layer_alignment(edited_data, original_data, seed=None):
    """
    Rename all edited layers so none of their names overlap
    with the original network's layer names.
    """
    data = copy.deepcopy(edited_data)

    original_layers = set(original_data["layers"])
    edited_layers = list(data["layers"])

    unavailable_names = original_layers | set(edited_layers)
    rename_map = {}

    for idx, layer in enumerate(edited_layers, start=1):
        candidate = f"F{idx}"
        suffix = 1

        while candidate in unavailable_names:
            candidate = f"F{idx}_{suffix}"
            suffix += 1

        rename_map[layer] = candidate
        unavailable_names.add(candidate)

    return _rename_layers(data, rename_map)


def _rename_layers(data, rename_map):
    """Apply a layer-name mapping to all layer-dependent fields."""
    data["layers"] = [
        rename_map[layer] for layer in data["layers"]
    ]

    data["nodes"] = [
        (rename_map[layer], node_id, label)
        for layer, node_id, label in data["nodes"]
    ]

    data["intra_edges"] = [
        (rename_map[layer], i, j, label)
        for layer, i, j, label in data["intra_edges"]
    ]

    data["inter_edges"] = [
        (rename_map[la], i, rename_map[lb], j, label)
        for la, i, lb, j, label in data["inter_edges"]
    ]

    data["layer_direction"] = {
        rename_map[layer]: value
        for layer, value in data["layer_direction"].items()
    }

    data["layer_labeled"] = {
        rename_map[layer]: value
        for layer, value in data["layer_labeled"].items()
    }

    data["coupling_direction"] = {
        (rename_map[la], rename_map[lb]): value
        for (la, lb), value in data["coupling_direction"].items()
    }

    data["coupling_labeled"] = {
        (rename_map[la], rename_map[lb]): value
        for (la, lb), value in data["coupling_labeled"].items()
    }

    return data

def generate_edited_dataset(
    input_dir,
    output_dir,
    output_dir_part,
    output_dir_free,
    network_type,
    coupling_mode="uncoupled",
    seed=RANDOM_SEED,
):
    """
    Read saved JSON networks individually, apply all scenarios
    defined for the network type, and save edited copies.

    Supported types:
        multiplex, multilayer, hybrid
    """

    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Scenario definitions depend on the network type.
    scenarios_by_type = {
        "multiplex": [
            ("edge", 3),
            ("edge", 5),
            ("edge", 10),
            ("coupling", 3),
            ("coupling", 5),
            ("coupling", 10),
            ("node", 5),
            ("node", 10),
            ("mixed", 3),
            ("mixed", 5),
            ("mixed", 10),
            ("mixed", 20),
        ],
        "multilayer": [
            ("edge", 5),
            ("edge", 10),
            ("coupling", 5),
            ("coupling", 10),
            ("node", 5),
            ("node", 10),
            ("layer", 1),
            ("layer", 2),
            ("layer", 3),
            ("mixed", 3),
            ("mixed", 5),
            ("mixed", 10),
            ("mixed", 20),
        ],
        "hybrid": [
            ("edge", 5),
            ("edge", 10),
            ("coupling", 5),
            ("coupling", 10),
            ("node", 5),
            ("node", 10),
            ("mixed", 3),
            ("mixed", 5),
            ("mixed", 10),
            ("mixed", 20),
        ],
    }

    if network_type == "multiplex" and coupling_mode=="uncoupled":
       scenarios_by_type["multiplex"]=[
            ("edge", 3),
            ("edge", 5),
            ("edge", 10),
            ("edge", 20),
            ("node", 5),
            ("node", 10),
            ("mixed", 3),
            ("mixed", 5),
            ("mixed", 10),
            ("mixed", 20)
        ]

    simple_edit_functions = {
        "multiplex": {
            "edge": edit_multiplex_edges,
            "node": edit_multiplex_nodes,
        },
        "multilayer": {
            "edge": edit_hybrid_edges,
            "node": edit_hybrid_nodes,
            "layer": edit_multilayer_layers,
        },
        "hybrid": {
            "edge": edit_hybrid_edges,
            "node": edit_hybrid_nodes,
        },
    }

    coupling_edit_functions = {
        "multiplex": {
            "coupling": edit_multiplex_couplings,
            "mixed": edit_multiplex_mixed,
        },
        "multilayer": {
            "coupling": edit_hybrid_couplings,
            "mixed": edit_hybrid_mixed,
        },
        "hybrid": {
            "coupling": edit_hybrid_couplings,
            "mixed": edit_hybrid_mixed,
        },
    }

    if network_type not in scenarios_by_type:
        raise ValueError(
            "network_type must be 'multiplex', 'multilayer', or 'hybrid'"
        )

    scenarios = scenarios_by_type[network_type]
    simple_functions = simple_edit_functions[network_type]
    coupling_functions = coupling_edit_functions[network_type]

    input_files = sorted(
        p for p in input_dir.glob("*.json")
        if p.name != "metadata.json"
    )

    saved_files = []

    for file_idx, input_path in enumerate(input_files):
        # Read each stored network individually.
        with open(input_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        original_data = data.copy()

        original_data["coupling_direction"] = {
           tuple(layers): value
           for layers, value in data["coupling_direction"]
        }

        original_data["coupling_labeled"] = {
            tuple(layers): value
            for layers, value in data["coupling_labeled"]
        }

        for scenario_idx, (edit_type, n_edits) in enumerate(
            scenarios, start=1
        ):
            scenario_seed = seed + file_idx * 1000 + scenario_idx

            # Every scenario starts from the original network.
            if edit_type in coupling_functions:
                edited_data = coupling_functions[edit_type](
                    original_data,
                    n_edits,
                    coupling_mode=coupling_mode,
                    seed=scenario_seed,
                )
            else:
                edited_data = simple_functions[edit_type](
                    original_data,
                    n_edits,
                    seed=scenario_seed,
                )

            output_name = (
                f"{input_path.stem}_scenario_{scenario_idx}_"
                f"{edit_type}_{n_edits}.json"
            )
            print(output_name)
            output_path = output_dir / output_name

            save_mln(edited_data, str(output_path))

            output_dir_part = Path(output_dir_part)
            output_dir_part.mkdir(parents=True, exist_ok=True)
            output_part_path = output_dir_part / output_name
            try:
              edited_data = edit_partially_layer_alignment(
                  edited_data, original_data, seed=scenario_seed
              )
              save_mln(edited_data, str(output_part_path))
            except:
                 print('only two layers -> no partial alignment possible')
            output_dir_free = Path(output_dir_free)
            output_dir_free.mkdir(parents=True, exist_ok=True)

            output_free_path = output_dir_free / output_name
            edited_data=edit_free_layer_alignment(edited_data,original_data)
            save_mln(edited_data, str(output_free_path))

            saved_files.append(output_path)

    return saved_files

if __name__ == "__main__":
    saved_files = generate_edited_dataset(
        input_dir="data/original/multilayer",
        output_dir="data/edited_layeraligned/multilayer",
        output_dir_part="data/edited_partially_layeraligned/multilayer",
        output_dir_free="data/edited_free/multilayer",
        network_type="multilayer",
        coupling_mode="relation_coupled",
        seed=RANDOM_SEED,
    )

    saved_files = generate_edited_dataset(
        input_dir="data/original/multiplex_uncoupled",
        output_dir="data/edited_layeraligned/multiplex_uncoupled",
        output_dir_part="data/edited_partially_layeraligned/multiplex_uncoupled",
        output_dir_free="data/edited_free/multiplex_uncoupled",
        network_type="multiplex",
        coupling_mode="uncoupled",
        seed=RANDOM_SEED,
    )

    saved_files = generate_edited_dataset(
        input_dir="data/original/multiplex_relation_coupled",
        output_dir="data/edited_layeraligned/multiplex_relation_coupled",
        output_dir_part="data/edited_partially_layeraligned/multiplex_relation_coupled",
        output_dir_free="data/edited_free/multiplex_relation_coupled",
        network_type="multiplex",
        coupling_mode="relation_coupled",
        seed=RANDOM_SEED,
    )


    saved_files = generate_edited_dataset(
        input_dir="data/original/hybrid_uncoupled",
        output_dir="data/edited_layeraligned/hybrid_uncoupled",
        output_dir_part="data/edited_partially_layeraligned/hybrid_uncoupled",
        output_dir_free="data/edited_free/hybrid_uncoupled",
        network_type="hybrid",
        coupling_mode="uncoupled",
        seed=RANDOM_SEED,
    )


    saved_files = generate_edited_dataset(
        input_dir="data/original/hybrid_relation_coupled",
        output_dir="data/edited_layeraligned/hybrid_relation_coupled",
        output_dir_part="data/edited_partially_layeraligned/hybrid_relation_coupled",
        output_dir_free="data/edited_free/hybrid_relation_coupled",
        network_type="hybrid",
        coupling_mode="relation_coupled",
        seed=RANDOM_SEED,
    )
