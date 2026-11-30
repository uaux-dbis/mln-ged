import json
import xml.etree.ElementTree as ET
from pathlib import Path


def gxl_to_mln(filepath):
    """Convert a GXL molecule into the required MLN format."""

    tree = ET.parse(filepath)
    root = tree.getroot()

    graph = root.find("graph")

    # Store nodes and their corresponding layers
    nodes = []
    node_layers = {}
    layers = []

    for node in graph.findall("node"):

        node_id = node.get("id")

        # Chemical label defines the layer
        layer = node.find("./attr[@name='chem']/string").text

        if layer not in layers:
            layers.append(layer)

        node_layers[node_id] = layer

        # Node format: (layer, node_id, label)
        nodes.append([
            layer,
            node_id,
            None
        ])

    # Store edges
    intra_edges = []
    inter_edges = []

    for edge in graph.findall("edge"):

        source = edge.get("from")
        target = edge.get("to")

        layer_source = node_layers[source]
        layer_target = node_layers[target]

        if layer_source == layer_target:

            # Intra-edge format:
            # (layer, source, target, label)

            intra_edges.append([
                layer_source,
                source,
                target,
                None
            ])

        else:

            # Inter-edge format:
            # (layer1, node1, layer2, node2, label)

            inter_edges.append([
                layer_source,
                source,
                layer_target,
                target,
                None
            ])

    # Build layer metadata
    layer_direction = {
        layer: "undirected"
        for layer in layers
    }

    layer_labeled = {
        layer: False
        for layer in layers
    }

    # Build coupling metadata
    coupling_direction = []
    coupling_labeled = []

    # Every unique pair of connected layers
    layer_pairs = []

    for edge in inter_edges:

        pair = (edge[0], edge[2])

        # Avoid duplicate coupling definitions
        if pair not in layer_pairs:
            layer_pairs.append(pair)

    for layer_a, layer_b in layer_pairs:

        coupling_direction.append([
            [layer_a, layer_b],
            "undirected"
        ])

        coupling_labeled.append([
            [layer_a, layer_b],
            False
        ])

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


def save_mln(data, output_path):

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)


def convert_all_molecules(
    molecules_folder,
    bins_folder,
    output_folder
):

    molecules_folder = Path(molecules_folder)
    bins_folder = Path(bins_folder)
    output_folder = Path(output_folder)

    output_folder.mkdir(parents=True, exist_ok=True)

    for bin_file in sorted(bins_folder.glob("bin*")):

        bin_name = bin_file.stem.replace("-", "_")

        bin_output = output_folder / bin_name
        bin_output.mkdir(parents=True, exist_ok=True)

        # Read molecule IDs
        import re

        content = bin_file.read_text(encoding="utf-8")
        molecule_ids = re.findall(r"\d+", content)

        print(f"\nProcessing {bin_name}: {len(molecule_ids)} molecules")

        for mol_id in molecule_ids:

            gxl_path = molecules_folder / f"molecule_{mol_id}.gxl"

            if not gxl_path.exists():
                print(f"Missing: {gxl_path}")
                continue

            try:

                mln_data = gxl_to_mln(gxl_path)

                output_path = bin_output / f"molecule_{mol_id}.json"

                save_mln(mln_data, output_path)

            except Exception as e:

                print(f"Error processing {mol_id}: {e}")

        print(f"Saved in {bin_output}")

import sys
if __name__ == "__main__":

     convert_all_molecules(
        molecules_folder=sys.argv[1],
        bins_folder=sys.argv[1],
        output_folder="molecule_data"
    )
