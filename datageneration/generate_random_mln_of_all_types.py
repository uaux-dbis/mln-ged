import random
import json
import networkx as nx
from pathlib import Path
from itertools import combinations

from mln_config import RANDOM_SEED


def create_random_multiplex(
    n_nodes,
    n_layers,
    coupling_mode="uncoupled",
    labeled=True,
    p_intra=0.3,
    p_inter=0.1,
    n_labels=None,
    layer_direction="directed",
    coupling_direction="directed",
    seed=None,
):
    """
    Create a random multiplex network in MLN format.

    Parameters
    ----------
    n_nodes : int
        Number of replica node IDs present on every layer.

    n_layers : int
        Number of layers.

    coupling_mode : str
        "uncoupled" or "relation_coupled".

    labeled : bool
        Whether node, intralayer-edge and interlayer-edge labels
        are enabled.

    p_intra : float
        Probability of an intralayer edge.

    p_inter : float
        Probability of an interlayer edge in relation_coupled mode.

    n_labels : int or None
        Number of label categories. If None, randomly choose 3-5.

    layer_direction : str
        "directed" or "undirected".

    coupling_direction : str
        "directed" or "undirected".

    seed : int or None
        Random seed for reproducibility.
    """

    if n_nodes < 0:
        raise ValueError("n_nodes must be >= 0")

    if n_layers < 1:
        raise ValueError("n_layers must be >= 1")

    if coupling_mode not in {
        "uncoupled",
        "relation_coupled",
    }:
        raise ValueError(f"Unknown coupling_mode: {coupling_mode}")

    if layer_direction not in {"directed", "undirected"}:
        raise ValueError("Invalid layer_direction")

    if coupling_direction not in {"directed", "undirected"}:
        raise ValueError("Invalid coupling_direction")

    if not 0 <= p_intra <= 1 or not 0 <= p_inter <= 1:
        raise ValueError("Edge probabilities must be between 0 and 1")

    rng = random.Random(seed)

    if n_labels is None:
        n_labels = rng.randint(3, 5)

    if n_labels < 1:
        raise ValueError("n_labels must be >= 1")

    # --------------------------------------------------------
    # Layers and node IDs
    # --------------------------------------------------------

    layers = [f"L{i + 1}" for i in range(n_layers)]
    node_ids = [f"N{i + 1}" for i in range(n_nodes)]

    node_labels = [f"NodeType{i + 1}" for i in range(n_labels)]
    edge_labels = [f"EdgeType{i + 1}" for i in range(n_labels)]

    # --------------------------------------------------------
    # Nodes
    # --------------------------------------------------------

    nodes = []

    # Each node ID occurs on every layer (replica nodes).
    for layer in layers:
        for node_id in node_ids:
            label = rng.choice(node_labels) if labeled else None
            nodes.append((layer, node_id, label))

    # --------------------------------------------------------
    # Intralayer edges
    # --------------------------------------------------------

    intra_edges = []
    layer_labeled = {}

    for layer in layers:
        layer_labeled[layer] = labeled

        if layer_direction == "directed":
            G = nx.gnp_random_graph(
                n_nodes,
                p_intra,
                directed=True,
                seed=rng.randint(0, 2**32 - 1),
            )
        else:
            G = nx.gnp_random_graph(
                n_nodes,
                p_intra,
                directed=False,
                seed=rng.randint(0, 2**32 - 1),
            )

        for u, v in G.edges():
            edge_label = rng.choice(edge_labels) if labeled else None

            intra_edges.append(
                (layer, node_ids[u], node_ids[v], edge_label)
            )

    # --------------------------------------------------------
    # Interlayer edges
    # --------------------------------------------------------

    inter_edges = []
    coupling_labeled = {}
    coupling_directions = {}

    for la, lb in combinations(layers, 2):
        coupling_labeled[(la, lb)] = labeled
        coupling_directions[(la, lb)] = coupling_direction

        if coupling_mode == "uncoupled":
            continue

        elif coupling_mode == "relation_coupled":
            # Randomly couple any nodes between the two layers.
            for u in node_ids:
                for v in node_ids:
                    if rng.random() < p_inter:
                        edge_label = (
                            rng.choice(edge_labels) if labeled else None
                        )

                        inter_edges.append(
                            (la, u, lb, v, edge_label)
                        )

                        if coupling_direction == "directed":
                            # Independent reverse edge.
                            if rng.random() < p_inter:
                                reverse_label = (
                                    rng.choice(edge_labels)
                                    if labeled else None
                                )
                                inter_edges.append(
                                    (lb, v, la, u, reverse_label)
                                )
    
    return {
        "layers": layers,
        "nodes": nodes,
        "intra_edges": intra_edges,
        "inter_edges": inter_edges,
        "layer_direction": {
            layer: layer_direction for layer in layers
        },
        "coupling_direction": coupling_directions,
        "layer_labeled": layer_labeled,
        "coupling_labeled": coupling_labeled,
    }

def create_random_multilayer(
    n_nodes,
    n_layers,
    labeled=True,
    p_intra=0.3,
    p_inter=0.1,
    n_labels=None,
    layer_direction="directed",
    coupling_direction="directed",
    seed=None,
):
    """
    Create random multilayer network data.

    n_nodes is the total node budget, randomly distributed
    across layers. Node IDs are globally unique.
    """

    if n_nodes < 0:
        raise ValueError("n_nodes must be >= 0")

    if n_layers < 1:
        raise ValueError("n_layers must be >= 1")


    if layer_direction not in {"directed", "undirected"}:
        raise ValueError("Invalid layer_direction")

    if coupling_direction not in {"directed", "undirected"}:
        raise ValueError("Invalid coupling_direction")

    if not 0 <= p_intra <= 1 or not 0 <= p_inter <= 1:
        raise ValueError("Edge probabilities must be between 0 and 1")

    rng = random.Random(seed)

    layers = [f"L{i + 1}" for i in range(n_layers)]

    # --------------------------------------------------------
    # Randomly distribute the total node budget
    # --------------------------------------------------------

    node_counts = [0] * n_layers

    for _ in range(n_nodes):
        node_counts[rng.randrange(n_layers)] += 1

    nodes_per_layer = {}
    nodes = []
    next_node_id = 1

    if n_labels is None:
        n_labels = rng.randint(3, 5)

    if n_labels < 1:
        raise ValueError("n_labels must be >= 1")

    node_labels = [f"NodeType{i + 1}" for i in range(n_labels)]
    edge_labels = [f"EdgeType{i + 1}" for i in range(n_labels)]

    for layer, count in zip(layers, node_counts):
        layer_nodes = []

        for _ in range(count):
            node_id = f"N{next_node_id}"
            next_node_id += 1

            label = rng.choice(node_labels) if labeled else None

            nodes.append((layer, node_id, label))
            layer_nodes.append(node_id)

        nodes_per_layer[layer] = layer_nodes

    # --------------------------------------------------------
    # Intralayer edges
    # --------------------------------------------------------

    intra_edges = []

    layer_labeled = {
        layer: labeled for layer in layers
    }

    for layer in layers:
        layer_nodes = nodes_per_layer[layer]

        G = nx.gnp_random_graph(
            len(layer_nodes),
            p_intra,
            directed=(layer_direction == "directed"),
            seed=rng.randint(0, 2**32 - 1),
        )

        for u, v in G.edges():
            label = rng.choice(edge_labels) if labeled else None

            intra_edges.append(
                (layer, layer_nodes[u], layer_nodes[v], label)
            )

    # --------------------------------------------------------
    # Interlayer edges
    # --------------------------------------------------------

    inter_edges = []

    coupling_labeled = {}
    coupling_directions = {}

    for la, lb in combinations(layers, 2):
        coupling_labeled[(la, lb)] = labeled
        coupling_directions[(la, lb)] = coupling_direction


        nodes_a = nodes_per_layer[la]
        nodes_b = nodes_per_layer[lb]

        # Random relations between independent nodes.
        for u in nodes_a:
            for v in nodes_b:
                if rng.random() < p_inter:
                    label = rng.choice(edge_labels) if labeled else None

                    inter_edges.append((la, u, lb, v, label))

                if (
                    coupling_direction == "directed"
                    and rng.random() < p_inter
                ):
                    label = rng.choice(edge_labels) if labeled else None

                    inter_edges.append((lb, v, la, u, label))

    # --------------------------------------------------------
    # Return data only; no MLN constructor here
    # --------------------------------------------------------

    return {
        "layers": layers,
        "nodes": nodes,
        "intra_edges": intra_edges,
        "inter_edges": inter_edges,
        "layer_direction": {
            layer: layer_direction for layer in layers
        },
        "coupling_direction": coupling_directions,
        "layer_labeled": layer_labeled,
        "coupling_labeled": coupling_labeled,
    }

def create_random_hybrid(
    n_replica_nodes,
    n_single_nodes,
    n_layers,
    coupling_mode="uncoupled",
    labeled=True,
    p_intra=0.3,
    p_inter=0.1,
    n_labels=None,
    layer_direction="directed",
    coupling_direction="directed",
    seed=None,
):
    """
    Create random hybrid multiplex/multilayer network data.

    Parameters
    ----------
    n_replica_nodes : int
        Number of replica IDs present on every layer.

    n_single_nodes : int
        Total number of independent nodes, randomly distributed
        across all layers.

    n_layers : int
        Number of layers.

    coupling_mode : str
        "uncoupled", or "relation_coupled".

        uncoupled:
            No replica-replica or mixed replica-single edges.
            Single-single edges are random.


        relation_coupled:
            All interlayer edge types are random.

    labeled : bool
        Whether node and edge labels are enabled.

    p_intra : float
        Probability of an intralayer edge.

    p_inter : float
        Probability of an interlayer edge.

    n_labels : int or None
        Number of label categories; randomly chosen from 3-5 if None.

    layer_direction : str
        "directed" or "undirected".

    coupling_direction : str
        "directed" or "undirected".

    seed : int or None
        Random seed for reproducibility.

    Returns
    -------
    dict
        Plain network data, not an MLN instance.
    """

    # --------------------------------------------------------
    # Validation
    # --------------------------------------------------------

    if n_replica_nodes < 0 or n_single_nodes < 0:
        raise ValueError("Node budgets must be >= 0")

    if n_layers < 1:
        raise ValueError("n_layers must be >= 1")

    if coupling_mode not in {
        "uncoupled",
        "relation_coupled",
    }:
        raise ValueError(f"Unknown coupling_mode: {coupling_mode}")

    if layer_direction not in {"directed", "undirected"}:
        raise ValueError("Invalid layer_direction")

    if coupling_direction not in {"directed", "undirected"}:
        raise ValueError("Invalid coupling_direction")

    if not 0 <= p_intra <= 1 or not 0 <= p_inter <= 1:
        raise ValueError("Edge probabilities must be between 0 and 1")

    rng = random.Random(seed)

    # --------------------------------------------------------
    # Layers
    # --------------------------------------------------------

    layers = [f"L{i + 1}" for i in range(n_layers)]

    # --------------------------------------------------------
    # Labels
    # --------------------------------------------------------

    if n_labels is None:
        n_labels = rng.randint(3, 5)

    if n_labels < 1:
        raise ValueError("n_labels must be >= 1")

    node_labels = [
        f"NodeType{i + 1}" for i in range(n_labels)
    ]

    edge_labels = [
        f"EdgeType{i + 1}" for i in range(n_labels)
    ]

    # --------------------------------------------------------
    # Nodes
    # --------------------------------------------------------

    nodes = []
    nodes_per_layer = {layer: [] for layer in layers}

    # Replica nodes: same ID on every layer.
    replica_ids = [
        f"R{i + 1}" for i in range(n_replica_nodes)
    ]

    for layer in layers:
        for node_id in replica_ids:
            label = rng.choice(node_labels) if labeled else None

            nodes.append((layer, node_id, label))
            nodes_per_layer[layer].append(node_id)

    # Single nodes: total budget randomly distributed.
    single_counts = [0] * n_layers

    for _ in range(n_single_nodes):
        single_counts[rng.randrange(n_layers)] += 1

    next_single_id = 1

    for layer, count in zip(layers, single_counts):
        for _ in range(count):
            node_id = f"S{next_single_id}"
            next_single_id += 1

            label = rng.choice(node_labels) if labeled else None

            nodes.append((layer, node_id, label))
            nodes_per_layer[layer].append(node_id)

    replica_set = set(replica_ids)

    # --------------------------------------------------------
    # Intralayer edges
    # --------------------------------------------------------

    intra_edges = []

    layer_labeled = {
        layer: labeled for layer in layers
    }

    for layer in layers:
        layer_nodes = nodes_per_layer[layer]

        G = nx.gnp_random_graph(
            len(layer_nodes),
            p_intra,
            directed=(layer_direction == "directed"),
            seed=rng.randint(0, 2**32 - 1),
        )

        for u, v in G.edges():
            label = rng.choice(edge_labels) if labeled else None

            intra_edges.append(
                (layer, layer_nodes[u], layer_nodes[v], label)
            )

    # --------------------------------------------------------
    # Interlayer edges
    # --------------------------------------------------------

    inter_edges = []
    coupling_labeled = {}
    coupling_directions = {}

    for la, lb in combinations(layers, 2):

        coupling_labeled[(la, lb)] = labeled
        coupling_directions[(la, lb)] = coupling_direction

        nodes_a = nodes_per_layer[la]
        nodes_b = nodes_per_layer[lb]

        replicas_a = [
            node for node in nodes_a if node in replica_set
        ]
        replicas_b = [
            node for node in nodes_b if node in replica_set
        ]

        singles_a = [
            node for node in nodes_a if node not in replica_set
        ]
        singles_b = [
            node for node in nodes_b if node not in replica_set
        ]

        # Collect forward edges for this layer pair.
        forward_edges = []

        # ----------------------------------------------------
        # Replica-to-replica
        # ----------------------------------------------------



        if coupling_mode == "relation_coupled":

            for u in replicas_a:
                for v in replicas_b:
                    if rng.random() < p_inter:
                        label = (
                            rng.choice(edge_labels) if labeled else None
                        )

                        forward_edges.append(
                            (la, u, lb, v, label)
                        )

        # ----------------------------------------------------
        # Single-to-single
        # Random in all coupling modes.
        # ----------------------------------------------------

        for u in singles_a:
            for v in singles_b:
                if rng.random() < p_inter:
                    label = rng.choice(edge_labels) if labeled else None

                    forward_edges.append(
                        (la, u, lb, v, label)
                    )

        # ----------------------------------------------------
        # Mixed replica-to-single
        # Only in relation_coupled mode.
        # ----------------------------------------------------

        if coupling_mode == "relation_coupled":

            for u in replicas_a:
                for v in singles_b:
                    if rng.random() < p_inter:
                        label = (
                            rng.choice(edge_labels) if labeled else None
                        )

                        forward_edges.append(
                            (la, u, lb, v, label)
                        )

            for u in singles_a:
                for v in replicas_b:
                    if rng.random() < p_inter:
                        label = (
                            rng.choice(edge_labels) if labeled else None
                        )

                        forward_edges.append(
                            (la, u, lb, v, label)
                        )

        # Add forward edges.
        inter_edges.extend(forward_edges)

        # For directed coupling, add reverse edges
        # with the same edge label.
        if coupling_direction == "directed":
            for _, u, _, v, label in forward_edges:
                inter_edges.append(
                    (lb, v, la, u, label)
                )

    # --------------------------------------------------------
    # Return plain data
    # --------------------------------------------------------

    return {
        "layers": layers,
        "nodes": nodes,
        "intra_edges": intra_edges,
        "inter_edges": inter_edges,
        "layer_direction": {
            layer: layer_direction for layer in layers
        },
        "coupling_direction": coupling_directions,
        "layer_labeled": layer_labeled,
        "coupling_labeled": coupling_labeled,
    }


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

def generate_dataset_multiplex(
    output_dir,
    n_graphs=10,
    n_nodes=10,
    n_layers=3,
    coupling_mode="uncoupled",
    labeled=True,
    seed=RANDOM_SEED,
):
    import os

    os.makedirs(output_dir, exist_ok=True)
    rng = random.Random(seed)

    for i in range(n_graphs):
        p_intra = rng.random()
        p_inter = rng.random()
        G = create_random_multiplex(
            n_nodes=n_nodes,
            n_layers=n_layers,
            coupling_mode=coupling_mode,
            labeled=labeled,
            p_intra=p_intra,
            p_inter=p_inter,
            seed=seed + i,
        )

        filepath = os.path.join(
            output_dir, f"multiplex_{n_layers}layers_{n_nodes}replicated_nodes_{coupling_mode}_labeled_{labeled}_{i:04d}.json"
        )

        save_mln(G, filepath)

def generate_dataset_multilayer(
    output_dir,
    n_graphs=10,
    n_nodes=10,
    n_layers=3,
    labeled=True,
    seed=RANDOM_SEED,
):
    import os

    os.makedirs(output_dir, exist_ok=True)
    rng = random.Random(seed)

    for i in range(n_graphs):
        p_intra = rng.random()
        p_inter = rng.random()
        G = create_random_multilayer(
            n_nodes=n_nodes,
            n_layers=n_layers,
            labeled=labeled,
            p_intra=p_intra,
            p_inter=p_inter,
            seed=seed + i,
        )

        filepath = os.path.join(
            output_dir, f"multilayer_{n_layers}layers_{n_nodes}nonreplicated_nodes_labeled_{labeled}_{i:04d}.json"
        )

        save_mln(G, filepath)        

def generate_dataset_hybrid(
    n_graphs,
    output_dir="dataset/hybrid",
    n_replica_nodes=3,
    n_single_nodes=10,
    n_layers=3,
    coupling_mode="uncoupled",
    labeled=True,
    n_labels=None,
    layer_direction="undirected",
    coupling_direction="undirected",
    seed=RANDOM_SEED,
):
    """
    Generate and save a dataset of random hybrid networks.

    Uses the existing create_random_hybrid() and save_mln()
    functions. Does not construct MLN objects.
    """



    if n_graphs < 1:
        raise ValueError("n_graphs must be >= 1")


    valid_modes = {
        "uncoupled",
        "relation_coupled",
    }

    if coupling_mode not in valid_modes:
        raise ValueError(f"Invalid coupling modes: {coupling_mode}")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)

    for idx in range(n_graphs):
        mode = coupling_mode
        graph_seed = rng.randrange(0, 2**32)

        p_intra = rng.random()
        p_inter = rng.random()

        data = create_random_hybrid(
            n_replica_nodes=n_replica_nodes,
            n_single_nodes=n_single_nodes,
            n_layers=n_layers,
            coupling_mode=mode,
            labeled=labeled,
            p_intra=p_intra,
            p_inter=p_inter,
            n_labels=n_labels,
            layer_direction=layer_direction,
            coupling_direction=coupling_direction,
            seed=graph_seed,
        )

        filename = f"hybrid_{n_layers}layers_{n_single_nodes}nonreplicated_nodes_{n_replica_nodes}replicated_nodes_{mode}_labeled_{labeled}_{idx + 1:05d}.json"
        filepath = output_dir / filename

        save_mln(data, str(filepath))
  



if __name__ == "__main__":
    n_layers_values = [2, 3, 5]
    node_values = [10, 15, 25, 50]
    labeled_values = [True, False]
    n_graphs = 20

    for n_layers in n_layers_values:
        for n_nodes in node_values:
            for labeled in labeled_values:
                print('generate '+str( n_layers ) + 'layers '+str(n_nodes) +' nodes, labeled'+str(labeled) )
                # Multiplex: relation coupled
                generate_dataset_multiplex(
                    output_dir="data/original/multiplex_relation_coupled",
                    n_graphs=n_graphs,
                    n_nodes=n_nodes,
                    n_layers=n_layers,
                    coupling_mode="relation_coupled",
                    labeled=labeled,
                    seed=RANDOM_SEED,
                )

                # Multiplex: uncoupled
                generate_dataset_multiplex(
                    output_dir="data/original/multiplex_uncoupled",
                    n_graphs=n_graphs,
                    n_nodes=n_nodes,
                    n_layers=n_layers,
                    coupling_mode="uncoupled",
                    labeled=labeled,
                    seed=RANDOM_SEED,
                )

                # Multilayer
                generate_dataset_multilayer(
                    output_dir="data/original/multilayer",
                    n_graphs=n_graphs,
                    n_nodes=n_nodes,
                    n_layers=n_layers,
                    labeled=labeled,
                    seed=RANDOM_SEED,
                )

                # Hybrid: relation coupled
                generate_dataset_hybrid(
                    n_graphs=n_graphs,
                    output_dir="data/original/hybrid_relation_coupled",
                    n_replica_nodes=n_nodes,
                    n_single_nodes=n_nodes,
                    n_layers=n_layers,
                    coupling_mode="relation_coupled",
                    labeled=labeled,
                    seed=RANDOM_SEED,
                )

                # Hybrid: uncoupled
                generate_dataset_hybrid(
                    n_graphs=n_graphs,
                    output_dir="data/original/hybrid_uncoupled",
                    n_replica_nodes=n_nodes,
                    n_single_nodes=n_nodes,
                    n_layers=n_layers,
                    coupling_mode="uncoupled",
                    labeled=labeled,
                    seed=RANDOM_SEED,
                )
