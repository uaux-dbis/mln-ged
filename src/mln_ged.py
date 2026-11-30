from dataclasses import dataclass, field
from typing import Any
import csv
import json
import time
from pathlib import Path

import pyomo.environ as pyo
from pyomo.opt import SolverFactory, TerminationCondition

from mln_config import (
    DEFAULT_SOLVER,
    MAX_ILP_CONSTRAINTS,
    MAX_ILP_VARS,
    TIME_LIMIT,
)

def generate_modelsize(
    graph_a,
    graph_a_name,
    graph_b,
    graph_b_name,
    layer_mode
):
    """
    Build the alignment model and return model-size statistics.
    No optimization or solver execution.
    """

    # Build model
    model = build_model(
        graph_a,
        graph_b,
        layer_mode=layer_mode
    )

    # Count variables
    num_variables = sum(
        1 for _ in model.component_data_objects(
            pyo.Var,
            active=True
        )
    )

    # Count constraints
    num_constraints = sum(
        1 for _ in model.component_data_objects(
            pyo.Constraint,
            active=True
        )
    )

    # Generate statistics
    stats = {
        "mln_1": graph_a_name,
        "mln_2": graph_b_name,
        "alignment_mode": layer_mode,

        "layers1": len(graph_a.layers),
        "layers2": len(graph_b.layers),

        "nodes1": len(graph_a.nodes),
        "nodes2": len(graph_b.nodes),

        "replica_nodes1": len(model.VA_rep),
        "replica_nodes2": len(model.VB_rep),

        "single_nodes1": len(model.VA_single),
        "single_nodes2": len(model.VB_single),

        "intra_edges1": len(graph_a.intra_edges),
        "intra_edges2": len(graph_b.intra_edges),

        "inter_edges1": len(graph_a.inter_edges),
        "inter_edges2": len(graph_b.inter_edges),

        "num_variables": num_variables,
        "num_constraints": num_constraints,
    }

    return stats


def _json_safe(obj):
    """Convert tuples and nested containers into JSON-compatible values."""
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (tuple, list)):
        return [_json_safe(v) for v in obj]
    if hasattr(obj, "item"):  # e.g. NumPy scalar
        return obj.item()
    return obj


def _count_selected(variables):
    """Count binary decisions that are active in the optimal solution."""
    return sum(
        1 for var in variables
        if pyo.value(var, exception=False) is not None
        and pyo.value(var) > 0.5
    )


def _cost_breakdown(model):
    """Evaluate the objective components after solving."""
    return {
        name: float(pyo.value(expr))
        for name, expr in model.cost_components.items()
    }


def _alignment_statistics(model, solution, layer_mode):
    A = model.graph_a
    B = model.graph_b

    num_vars = sum(1 for _ in model.component_data_objects(
    pyo.Var, active=True
))
    num_constraints = sum(1 for _ in model.component_data_objects(
    pyo.Constraint, active=True
))

    # Graph-level counts
    stats = {
        "layers1": len(A.layers),
        "layers2": len(B.layers),
        "nodes1": len(A.nodes),
        "nodes2": len(B.nodes),
        "replica_nodes1": len(model.VA_rep),
        "replica_nodes2": len(model.VB_rep),
        "single_nodes1": len(model.VA_single),
        "single_nodes2": len(model.VB_single),
        "intra_edges1": len(A.intra_edges),
        "intra_edges2": len(B.intra_edges),
        "inter_edges1": len(A.inter_edges),
        "inter_edges2": len(B.inter_edges),
        "num_variables": num_vars,
        "num_constraints": num_constraints,
        "alignment_mode": layer_mode
    }

    # Node and layer alignment decisions
    stats.update({
        "matched_layers": len(solution["layer_matches"]),
        "deleted_layers": (
            _count_selected(model.DL.values())
            if hasattr(model, "DL") else 0
        ),
        "inserted_layers": (
            _count_selected(model.AL.values())
            if hasattr(model, "AL") else 0
        ),
        "matched_nodes_single": len(solution["node_matches_single"]),
        "matched_nodes_replica": len(
            solution["node_matches_replicated"]
        ),
        "deleted_nodes_single": len(solution["deleted_single"]),
        "inserted_nodes_single": len(solution["inserted_single"]),
        "deleted_nodes_replica": len(solution["deleted_replicas"]),
        "inserted_nodes_replica": len(solution["inserted_replicas"]),
    })

    # Matched edge pairs. Each active y/z variable represents
    # one selected edge-pair decision in the current formulation.
    stats["intra_matched"] = _count_selected(model.y.values())
    stats["inter_matched"] = _count_selected(model.z.values())

    stats["intra_deleted"] = _count_selected(model.de.values())
    stats["intra_inserted"] = _count_selected(model.ue.values())
    stats["inter_deleted"] = _count_selected(model.dc.values())
    stats["inter_inserted"] = _count_selected(model.uc.values())

    return stats


def save_alignment_result(
    model,
    solution,
    mln_1,
    mln_2,
    computation_time_sec,
    solver_time,
    json_path="alignments.json",
    csv_path="alignment_results.csv",
    layer_mode="free", save_alignment_json=False
):
    """Append one alignment to JSON and one metrics row to CSV."""

    json_path = Path(json_path)
    csv_path = Path(csv_path)
    if save_alignment_json and solution != {}:
     record = {
        "mln_1": mln_1,
        "mln_2": mln_2,
        "alignment": _json_safe(solution),
    }

    # Keep all results in one JSON array.
     if json_path.exists():
        with json_path.open("r", encoding="utf-8") as f:
            records = json.load(f)
     else:
        records = []

     if not isinstance(records, list):
        raise ValueError(
            f"{json_path} must contain a JSON array of results."
        )
     records.append(record)
     json_path.parent.mkdir(parents=True, exist_ok=True)
     with json_path.open("w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)

    # --------------------------------------------------------
    # CSV: summary statistics and costs
    # --------------------------------------------------------

    if solution != {}:
     row = {
        "mln_1": mln_1,
        "mln_2": mln_2,
        **_alignment_statistics(model, solution,layer_mode),
        **_cost_breakdown(model),
        "total_cost": float(pyo.value(model.objective)),
        "computation_time_sec": float(computation_time_sec),
        "solver_time_sec": (float(solver_time) if solver_time is not None else None),
     }
    else:
     row = {
        "mln_1": mln_1,
        "mln_2": mln_2,
        "alignment_mode": layer_mode,
        "computation_time_sec": float(computation_time_sec),
        "solver_time_sec": (float(solver_time) if solver_time is not None else None)
     }


    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists() or csv_path.stat().st_size == 0

    with csv_path.open("a", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))

        if write_header:
            writer.writeheader()

        writer.writerow(row)



def load_mln(filepath):
    """Load an MLN from a JSON file."""
    with open(filepath, "r", encoding="utf-8") as file:
        data = json.load(file)

    return MLN(
        layers=data["layers"],
        nodes=[tuple(node) for node in data["nodes"]],
        intra_edges=[
            tuple(edge) for edge in data["intra_edges"]
        ],
        inter_edges=[
            tuple(edge) for edge in data["inter_edges"]
        ],
        layer_direction=data["layer_direction"],
        layer_labeled=data["layer_labeled"],
        coupling_direction={
            tuple(key): value
            for key, value in data["coupling_direction"]
        },
        coupling_labeled={
            tuple(key): value
            for key, value in data["coupling_labeled"]
        },
    )

def solve_and_save_alignment(
    model,
    mln_1,
    mln_2,
    solver_name=DEFAULT_SOLVER,
    json_path="results_mln_ged/alignments.json",
    csv_path="results_mln_ged/alignment_results.csv",
    layer_mode="free"
):
    start = time.perf_counter()

    solution,solver_time = solve_alignment(model, solver_name=solver_name)

    elapsed = time.perf_counter() - start

    save_alignment_result(
        model=model,
        solution=solution,
        mln_1=mln_1,
        mln_2=mln_2,
        computation_time_sec=elapsed,
        solver_time=solver_time,
        json_path=json_path,
        csv_path=csv_path,
        layer_mode=layer_mode
    )

    print(f"Alignment: {mln_1} -> {mln_2}")
    print(f"Computation time: {elapsed:.3f} s")

    return solution

@dataclass
class MLN:
    """Data model for an MLN."""

    layers: list[str]

    # (layer_id, node_id, node_label)
    nodes: list[tuple[str, str, Any]]

    # (layer_id, source_id, target_id, edge_label)
    intra_edges: list[tuple[str, str, str, Any]] = field(
        default_factory=list
    )

    # (source_layer, source_id, target_layer, target_id, edge_label)
    inter_edges: list[tuple[str, str, str, str, Any]] = field(
        default_factory=list
    )

    # layer_id -> "directed" or "undirected"
    layer_direction: dict[str, str] = field(default_factory=dict)

    # layer_id -> True or False
    layer_labeled: dict[str, bool] = field(default_factory=dict)

    # (layer_a, layer_b) -> "directed" or "undirected"
    coupling_direction: dict[tuple[str, str], str] = field(
        default_factory=dict
    )

    # (layer_a, layer_b) -> True or False
    coupling_labeled: dict[tuple[str, str], bool] = field(
        default_factory=dict
    )

    def validate(self) -> None:
        """Validate the given MLN instance"""

        if len(self.layers) != len(set(self.layers)):
            raise ValueError("Layer IDs must be unique.")

        layer_set = set(self.layers)

        node_occurrences = [
            (layer, node_id)
            for layer, node_id, _ in self.nodes
        ]

        if len(node_occurrences) != len(set(node_occurrences)):
            raise ValueError("Node IDs within a layer must be unique.")

        node_set = set(node_occurrences)

        for layer, node_id, label in self.nodes:
            if layer not in layer_set:
                raise ValueError("The layer set does not cover all layer IDs used by the nodes.")

        ## set default values
        for layer in self.layers:
            self.layer_direction.setdefault(layer, "directed")
            self.layer_labeled.setdefault(layer, True)

            if self.layer_direction[layer] not in ("directed", "undirected"):
                raise ValueError(f"Invalid direction for layer {layer!r}.")

        # Validate intralayer edges.
        for layer, source, target, label in self.intra_edges:
            if layer not in layer_set:
                raise ValueError("The layer set does not cover all layer IDs used by the intralayer edges.")

            if (layer, source) not in node_set:
                raise ValueError(f"Node {source!r} does not exist in layer {layer!r}.")

            if (layer, target) not in node_set:
                raise ValueError(f"Node {target!r} does not exist in layer {layer!r}.")

        # Validate interlayer edges.
        for source_layer, source, target_layer, target, label in self.inter_edges:

            if source_layer not in layer_set or target_layer not in layer_set:
               raise ValueError("The layer set does not cover all layer IDs used by the interlayer edges.")

            if source_layer == target_layer:
                raise ValueError("Intra-layer edge assigned to the inter-layer edge set")

            if (source_layer, source) not in node_set:
                raise ValueError(f"Node {source!r} does not exist in layer {source_layer!r}.")

            if (target_layer, target) not in node_set:
                raise ValueError(f"Node {target!r} does not exist in layer {target_layer!r}.")

            pair = (source_layer, target_layer)
            reverse_pair = (target_layer, source_layer)

            if pair not in self.coupling_direction and reverse_pair not in self.coupling_direction:
                self.coupling_direction[pair] = "directed"

            if pair not in self.coupling_labeled and reverse_pair not in self.coupling_labeled:
                self.coupling_labeled[pair] = True

        for pair, direction in self.coupling_direction.items():
            if direction not in ("directed", "undirected"):
                raise ValueError(f"Invalid direction for coupling layers {pair!r}.")

        print("MLN validation successful.")
        print(f"Number of layers: {len(self.layers)}")
        print(f"Number of nodes: {len(self.nodes)}")
        print(f"Number of intralayer edges: {len(self.intra_edges)}")
        print(f"Number of interlayer edges: {len(self.inter_edges)}")

    def validate_replicas(self):
        """Validate replicas and return whether any replicas exist."""

        layers = set(self.layers)
        nodes_by_id = {}

        for layer, node_id, _ in self.nodes:
            nodes_by_id.setdefault(node_id, set()).add(layer)

        has_replicas = False

        for node_id, occurrence_layers in nodes_by_id.items():
            if len(occurrence_layers) > 1:
                has_replicas = True

                if occurrence_layers != layers:
                    raise ValueError(f"Replica {node_id!r} must occur in every layer.")

        return has_replicas

def validate_combination(graph_a, graph_b, layer_mode):
    """Validates the compatibility of two MLN instances."""

    valid_modes = {"given", "partial", "free"}

    if layer_mode not in valid_modes:
        raise ValueError(
            f"Invalid layer_mode {layer_mode!r}. "
            f"Expected one of {valid_modes}."
        )

    # Validate each network individually.
    graph_a.validate()
    graph_b.validate()

    layers_a = set(graph_a.layers)
    layers_b = set(graph_b.layers)

    if layer_mode == "given" and layers_a != layers_b:
        print("Note: Layer mode 'given' with different layer IDs in both networks.")
    if layer_mode == "partial" and not (layers_a & layers_b):
        raise ValueError("'partial' requires at least one matching layer ID in both networks.")


def preprocess_nodes(graph):
    """
    Split node set into replica nodes and others.
    """

    layers_per_node = {}

    for layer, node_id, label in graph.nodes:
        layers_per_node.setdefault(node_id, set()).add(layer)

    replica_ids = {node_id for node_id, layers in layers_per_node.items() if len(layers) > 1}

    replicas = []
    single_nodes = []

    for node in graph.nodes:
        layer, node_id, label = node

        if node_id in replica_ids:
            replicas.append(node)
        else:
            single_nodes.append(node)
    
    return {
        "replicas": replicas,
        "single_nodes": single_nodes,
    }

def preprocess_model_nodes(model):
    model.nodes_a = preprocess_nodes(model.graph_a)
    model.nodes_b = preprocess_nodes(model.graph_b)

def add_single_node_variables(model):
    """assignment/delete/add variables for not replicated nodes"""

    A = model.nodes_a["single_nodes"]
    B = model.nodes_b["single_nodes"]
    VA = [(l, i) for l, i, _ in A]
    VB = [(l, i) for l, i, _ in B]

    model.VA_single = pyo.Set(initialize=VA, dimen=2)
    model.VB_single = pyo.Set(initialize=VB, dimen=2)

    if VA and VB:
        model.x = pyo.Var(model.VA_single,model.VB_single,domain=pyo.Binary)
    if VA:
        model.d_single = pyo.Var(model.VA_single,domain=pyo.Binary)
    if VB:
        model.u_single = pyo.Var(model.VB_single,domain=pyo.Binary)

def add_single_node_variables_with_alignment(model):
    """Assignment/delete/add variables for non-replicated nodes.
    Assignment variables are created only for pairs on the same layer.
    """

    A = model.nodes_a["single_nodes"]
    B = model.nodes_b["single_nodes"]

    VA = [(l, i) for l, i, _ in A]
    VB = [(l, i) for l, i, _ in B]

    model.VA_single = pyo.Set(initialize=VA, dimen=2)
    model.VB_single = pyo.Set(initialize=VB, dimen=2)

    # Only allow assignments between nodes on the same layer
    valid_pairs = [
        ((la, ia), (lb, ib))
        for la, ia in VA
        for lb, ib in VB
        if la == lb
    ]

    model.single_pairs = pyo.Set(
        initialize=valid_pairs,
        dimen=4
    )
    if valid_pairs:
        model.x = pyo.Var(model.single_pairs, domain=pyo.Binary)
    if VA:
        model.d_single = pyo.Var(model.VA_single, domain=pyo.Binary)

    if VB:
        model.u_single = pyo.Var(model.VB_single, domain=pyo.Binary)



def add_replica_node_variables(model):
    """Assignment/delete/add variables for replicated nodes."""

    A = model.nodes_a["replicas"]
    B = model.nodes_b["replicas"]

    VA = [(l, i) for l, i, _ in A]
    VB = [(l, i) for l, i, _ in B]

    IA = list(dict.fromkeys(i for _, i, _ in A))
    IB = list(dict.fromkeys(i for _, i, _ in B))

    model.VA_rep = pyo.Set(initialize=VA, dimen=2)
    model.VB_rep = pyo.Set(initialize=VB, dimen=2)

    model.IA_rep = pyo.Set(initialize=IA)
    model.IB_rep = pyo.Set(initialize=IB)

    if IA and IB:
        model.q = pyo.Var(model.IA_rep,model.IB_rep,domain=pyo.Binary,)

    if VA:
        model.d_rep = pyo.Var(model.VA_rep,domain=pyo.Binary)

    if VB:
        model.u_rep = pyo.Var(model.VB_rep,domain=pyo.Binary)

def add_replica_alignment_layer_variables_and_constraints(model):
    Z_INDEX = [
    (l, o, i, k)
    for l, i in model.VA_rep
    for o, k in model.VB_rep
    if (i, k) in model.q
    ]
    model.Z_INDEX = pyo.Set(
    dimen=4,
    initialize=Z_INDEX)

    model.p = pyo.Var(model.Z_INDEX, domain=pyo.Binary)
    model.p_le_f = pyo.Constraint(
    model.Z_INDEX,
    rule=lambda m, l, o, i, k: m.p[l, o, i, k] <= m.f[l, o]
)

    model.p_le_q = pyo.Constraint(
    model.Z_INDEX,
    rule=lambda m, l, o, i, k: m.p[l, o, i, k] <= m.q[i, k]
)

    model.p_ge_and = pyo.Constraint(
    model.Z_INDEX,
    rule=lambda m, l, o, i, k:
        m.p[l, o, i, k] >= m.f[l, o] + m.q[i, k] - 1
)


def add_single_node_constraints_given_alignment(model):
    """Single-node matching constraints with aligned layers."""
    model.single_node_source = pyo.Constraint(
    model.VA_single,
    rule=lambda m, l, i: sum(
        m.x[(l, i), (o, k)] for o, k in m.VB_single if o == l
    ) + m.d_single[l, i] == 1
)

    model.single_node_target = pyo.Constraint(
    model.VB_single,
    rule=lambda m, o, k: sum(
        m.x[(l, i), (o, k)] for l, i in m.VA_single if l == o
    ) + m.u_single[o, k] == 1
)


def add_single_node_constraints_without_alignment(model):
    """Single-node matching constraints without aligned layers."""

    model.single_node_source = pyo.Constraint(
    model.VA_single,
    rule=lambda m, l, i: sum(
        m.x[(l, i), (o, k)] for o, k in m.VB_single
    ) + m.d_single[l, i] == 1
)

    model.single_node_target = pyo.Constraint(
    model.VB_single,
    rule=lambda m, o, k: sum(
        m.x[(l, i), (o, k)] for l, i in m.VA_single
    ) + m.u_single[o, k] == 1
)

def add_replica_constraints(model):
    """Matching and deletion/insertion constraints for replicated nodes; layer alignment mode has no effect on the constraints."""
    # Each source replica is matched or deleted
    model.replica_delete = pyo.Constraint(
    model.VA_rep,
    rule=lambda m, l, i: sum(
        m.q[i, k] for k in m.IB_rep
    ) + m.d_rep[l, i] == 1
    )

    model.replica_insert = pyo.Constraint(
    model.VB_rep,
    rule=lambda m, o, k: sum(
        m.q[i, k] for i in m.IA_rep
    ) + m.u_rep[o, k] == 1
    )

def add_layer_variables(model):
    A = model.graph_a
    B = model.graph_b

    LA = A.layers
    LB = B.layers

    model.f = pyo.Var(LA, LB, domain=pyo.Binary) ##matching
    model.DL = pyo.Var(LA, domain=pyo.Binary)    ##deleting
    model.AL = pyo.Var(LB, domain=pyo.Binary)    ##inserting

def add_layer_constraints(model):
    """Layer constraints."""

    A = model.graph_a
    B = model.graph_b

    LA = A.layers
    LB = B.layers

    model.layer_source = pyo.Constraint(
    LA,
    rule=lambda m, l: sum(
        m.f[l, o] for o in LB
    ) + m.DL[l] == 1
    )

    model.layer_target = pyo.Constraint(
    LB,
    rule=lambda m, o: sum(
        m.f[l, o] for l in LA
    ) + m.AL[o] == 1
    )

    model.layer_matching = pyo.Constraint(
    model.VA_single,
    model.VB_single,
    rule=lambda m, l, i, o, k: m.x[(l, i), (o, k)] <= m.f[l, o]
    )

    if model.layer_mode == "partial":
        common = set(LA) & set(LB)
        for l in common:
            for o in LB:
                model.f[l, o].fix(int(l == o))

            model.DL[l].fix(0)
            model.AL[l].fix(0)




def _coupling_value(graph, name, layer_a, layer_b):
    values = getattr(graph, name)
    pair = (layer_a, layer_b)
    reverse = (layer_b, layer_a)

    if pair in values:
        return values[pair]
    if reverse in values:
        return values[reverse]

    return "directed" if name == "coupling_direction" else True

def _edge_candidates(A, B, model, layer_mode):
    A = model.graph_a
    B = model.graph_b

    single_A = {
        (l, i) for l, i, _ in model.nodes_a["single_nodes"]
    }
    replica_A = {
        (l, i) for l, i, _ in model.nodes_a["replicas"]
    }
    single_B = {
        (l, i) for l, i, _ in model.nodes_b["single_nodes"]
    }
    replica_B = {
        (l, i) for l, i, _ in model.nodes_b["replicas"]
    }


    def compatible(a, b):
        return (
            (a in single_A and b in single_B)
            or (a in replica_A and b in replica_B)
        )

    intra_candidates = []
    inter_candidates = []

    LA = A.layers
    LB = B.layers

    common = set(LA) & set(LB)
    # Intralayer edges
    for ei, (la, i, j, _) in enumerate(A.intra_edges):
        endpoints_A = [(la, i), (la, j)]

        for fi, (lb, k, m, _) in enumerate(B.intra_edges):
          if (layer_mode == 'given' and la==lb) or (layer_mode == 'partial' and  ((la not in common and lb not in common) or (la==lb))) or layer_mode=="free":
            endpoints_B = [(lb, k), (lb, m)]


            if all(
                    compatible(a, b)
                    for a, b in zip(endpoints_A, endpoints_B)
                ):
                    intra_candidates.append((ei, fi))

    # Interlayer edges
    for ei, (la, i, lb, j, _) in enumerate(A.inter_edges):
        endpoints_A = [(la, i), (lb, j)]

        for fi, (oa, k, ob, m, _) in enumerate(B.inter_edges):
          if (layer_mode == 'given' and la==oa and lb==ob) or (layer_mode == 'partial' and (
          (la not in common and lb not in common and oa not in common and ob not in common)
          or (la == oa and lb == ob)
          or (la == oa and lb not in common and ob not in common)
          or (lb == ob and la not in common and oa not in common)
          )) or layer_mode=="free":
            endpoints_B = [(oa, k), (ob, m)]

            if all(
                    compatible(a, b)
                    for a, b in zip(endpoints_A, endpoints_B)
                ):
                    inter_candidates.append((ei, fi))

    return intra_candidates, inter_candidates

def add_edge_variables(model, layer_mode):
    A = model.graph_a
    B = model.graph_b

    intra_candidates, inter_candidates = _edge_candidates(A, B, model, layer_mode)

    model.intra_candidates = pyo.Set(
        dimen=2, initialize=intra_candidates
    )
    model.inter_candidates = pyo.Set(
        dimen=2, initialize=inter_candidates
    )

    model.y = pyo.Var(model.intra_candidates, domain=pyo.Binary)
    model.z = pyo.Var(model.inter_candidates, domain=pyo.Binary)

    model.de = pyo.Var(range(len(A.intra_edges)), domain=pyo.Binary)
    model.ue = pyo.Var(range(len(B.intra_edges)), domain=pyo.Binary)

    model.dc = pyo.Var(range(len(A.inter_edges)), domain=pyo.Binary)
    model.uc = pyo.Var(range(len(B.inter_edges)), domain=pyo.Binary)

def add_edge_constraints(model, layer_mode):
    A = model.graph_a
    B = model.graph_b

    single_A = {
        (l, i) for l, i, _ in model.nodes_a["single_nodes"]
    }
    replica_A = {
        (l, i) for l, i, _ in model.nodes_a["replicas"]
    }
    single_B = {
        (l, i) for l, i, _ in model.nodes_b["single_nodes"]
    }
    replica_B = {
        (l, i) for l, i, _ in model.nodes_b["replicas"]
    }

    def alignment(a, b):
        if a in single_A and b in single_B and (a[0], a[1], b[0], b[1]) in model.x:
            return model.x[a[0], a[1], b[0], b[1]]

        if a in replica_A and b in replica_B and layer_mode=="given":
            return model.q[a[1], b[1]]
        if  a in replica_A and b in replica_B and layer_mode!="given":
            return model.p[a[0],b[0],a[1],b[1]]

    
    model.intra_edge_source = pyo.Constraint(
    range(len(A.intra_edges)),
    rule=lambda m, ei: sum(
        m.y[c] for c in m.intra_candidates if c[0] == ei
    ) + m.de[ei] == 1
)

    model.intra_edge_target = pyo.Constraint(
    range(len(B.intra_edges)),
    rule=lambda m, fi: sum(
        m.y[c] for c in m.intra_candidates if c[1] == fi
    ) + m.ue[fi] == 1
)


# --------------------------------------------------------
# Interlayer edges: matching / deletion / insertion
# --------------------------------------------------------

    model.inter_edge_source = pyo.Constraint(
    range(len(A.inter_edges)),
    rule=lambda m, ei: sum(
        m.z[c] for c in m.inter_candidates if c[0] == ei
    ) + m.dc[ei] == 1
)

    model.inter_edge_target = pyo.Constraint(
    range(len(B.inter_edges)),
    rule=lambda m, fi: sum(
        m.z[c] for c in m.inter_candidates if c[1] == fi
    ) + m.uc[fi] == 1
)

    # --------------------------------------------------------
    # Intralayer edge alignment
    # --------------------------------------------------------

    def intra_alignment_upper(m, ei, fi, endpoint):
        la, i, j, _ = A.intra_edges[ei]
        oa, k, mm, _ = B.intra_edges[fi]

        endpoints_A = [(la, i), (la, j)]
        endpoints_B = [(oa, k), (oa, mm)]


        match = alignment(endpoints_A[endpoint], endpoints_B[endpoint])

        if match is None:
            return pyo.Constraint.Skip

        return m.y[ei, fi] <= match

    def intra_alignment_lower(m, ei, fi):
        la, i, j, _ = A.intra_edges[ei]
        oa, k, mm, _ = B.intra_edges[fi]

        endpoints_A = [(la, i), (la, j)]
        endpoints_B = [(oa, k), (oa, mm)]

        matches = [
            match
            for a, b in zip(endpoints_A, endpoints_B)
            if (match := alignment(a, b)) is not None
        ]

        if not matches:
            return pyo.Constraint.Skip

        return m.y[ei, fi] >= sum(matches) - 1

    model.intra_alignment_upper = pyo.Constraint(
        model.intra_candidates,
        [0, 1],
        rule=intra_alignment_upper
    )

    model.intra_alignment_lower = pyo.Constraint(
        model.intra_candidates,
        rule=intra_alignment_lower
    )

    # --------------------------------------------------------
    # Interlayer edge alignment
    # --------------------------------------------------------

    def inter_alignment_upper(m, ei, fi, endpoint):
        la, i, lb, j, _ = A.inter_edges[ei]
        oa, k, ob, mm, _ = B.inter_edges[fi]

        endpoints_A = [(la, i), (lb, j)]
        endpoints_B = [(oa, k), (ob, mm)]

        match = alignment(endpoints_A[endpoint], endpoints_B[endpoint])

        if match is None:
            return pyo.Constraint.Skip

        return m.z[ei, fi] <= match

    def inter_alignment_lower(m, ei, fi):
        la, i, lb, j, _ = A.inter_edges[ei]
        oa, k, ob, mm, _ = B.inter_edges[fi]

        endpoints_A = [(la, i), (lb, j)]
        endpoints_B = [(oa, k), (ob, mm)]

        matches = [
            match
            for a, b in zip(endpoints_A, endpoints_B)
            if (match := alignment(a, b)) is not None
        ]

        if not matches:
            return pyo.Constraint.Skip

        return m.z[ei, fi] >= sum(matches) - 1

    model.inter_alignment_upper = pyo.Constraint(
        model.inter_candidates,
        [0,1],
        rule=inter_alignment_upper
    )

    model.inter_alignment_lower = pyo.Constraint(
        model.inter_candidates,
        rule=inter_alignment_lower
    )

    return model


 
def add_objective(model, layer_mode):

    A = model.graph_a
    B = model.graph_b
    costs = model.cost_parameters

    labels_a = {
        (layer, node_id): label
        for layer, node_id, label in A.nodes
    }
    labels_b = {
        (layer, node_id): label
        for layer, node_id, label in B.nodes
    }

    # --------------------------------------------------------
    # Nodes - Single Nodes
    # --------------------------------------------------------
    node_substitution = 0.0
    if hasattr(model, "x"):
      node_substitution = sum(
        (
            0.0 if labels_a[a] == labels_b[b]
            else costs["node_sub"]
        ) * model.x[a[0],a[1], b[0],b[1]]
        for a in model.VA_single
        for b in model.VB_single
        if (a[0],a[1],b[0],b[1]) in model.x
    )
    
    node_deletion = costs["node_del"] * sum(
        model.d_single[a] for a in model.VA_single
    )

    node_insertion = costs["node_ins"] * sum(
        model.u_single[b] for b in model.VB_single
    )

    # --------------------------------------------------------
    # Replica Nodes
    # --------------------------------------------------------
    node_rep_substitution = 0.0
    if layer_mode=="given":
     if  hasattr(model, "q"):
      node_rep_substitution = sum(
        (
            0.0 if labels_a[(l, i)] == labels_b[(o, k)]
            else costs["node_sub"]
        ) * model.q[i, k]
        for l, i in model.VA_rep
        for o, k in model.VB_rep
        if (i, k) in model.q and l==o
    )
    elif  hasattr(model, "q"):
      node_rep_substitution = sum(
    (
        0.0 if labels_a[(l, i)] == labels_b[(o, k)]
        else costs["node_sub"]
    ) * model.p[l, o, i, k]
    for l, i in model.VA_rep
    for o, k in model.VB_rep
    if (i, k) in model.q
)

    node_rep_deletion = costs["node_del"] * sum(
        model.d_rep[l, i] for l, i in model.VA_rep
    )

    node_rep_insertion = costs["node_ins"] * sum(
        model.u_rep[o, k] for o, k in model.VB_rep
    )

    # --------------------------------------------------------
    # Helper
    # --------------------------------------------------------

    def coupling_is_labeled(graph, layer_a, layer_b):
        return _coupling_value(
            graph, "coupling_labeled", layer_a, layer_b
        )

    # --------------------------------------------------------
    # Intralayer Edges
    # Single + Replica + Mixed
    # --------------------------------------------------------

    intra_substitution = sum(
        (
            0.0
            if (
                not A.layer_labeled.get(
                    A.intra_edges[ei][0], True
                )
                or not B.layer_labeled.get(
                    B.intra_edges[fi][0], True
                )
                or A.intra_edges[ei][3] == B.intra_edges[fi][3]
            )
            else costs["edge_sub"]
        ) * model.y[ei, fi]
        for ei, fi in model.intra_candidates
    )

    intra_deletion = costs["edge_del"] * sum(
        model.de[ei]
        for ei in range(len(A.intra_edges))
    )

    intra_insertion = costs["edge_ins"] * sum(
        model.ue[fi]
        for fi in range(len(B.intra_edges))
    )

    # --------------------------------------------------------
    # Interlayer Edges
    # Single + Replica + Mixed
    # --------------------------------------------------------

    inter_substitution = sum(
        (
            0.0
            if (
                not coupling_is_labeled(
                    A,
                    A.inter_edges[ei][0],
                    A.inter_edges[ei][2],
                )
                or not coupling_is_labeled(
                    B,
                    B.inter_edges[fi][0],
                    B.inter_edges[fi][2],
                )
                or A.inter_edges[ei][4] == B.inter_edges[fi][4]
            )
            else costs["edge_sub"]
        ) * model.z[ei, fi]
        for ei, fi in model.inter_candidates
    )

    inter_deletion = costs["edge_del"] * sum(
        model.dc[ei]
        for ei in range(len(A.inter_edges))
    )

    inter_insertion = costs["edge_ins"] * sum(
        model.uc[fi]
        for fi in range(len(B.inter_edges))
    )

    # --------------------------------------------------------
    # Layer Costs
    # --------------------------------------------------------

    if layer_mode != "given":
        layer_deletion = costs["layer_del"] * sum(
            model.DL[l] for l in A.layers
        )

        layer_insertion = costs["layer_ins"] * sum(
            model.AL[o] for o in B.layers
        )
    else:
        LA=A.layers
        LB=B.layers
        common = set(LA) & set(LB)
        layer_deletion=(len(LA)-len(common))*costs["layer_del"]
        layer_insertion=(len(LB)-len(common))*costs["layer_ins"]


    # --------------------------------------------------------
    # Total Objective
    # --------------------------------------------------------

    model.objective = pyo.Objective(
        expr=(
            node_substitution
            + node_deletion
            + node_insertion
            + node_rep_substitution
            + node_rep_deletion
            + node_rep_insertion
            + intra_substitution
            + intra_deletion
            + intra_insertion
            + inter_substitution
            + inter_deletion
            + inter_insertion

        ),sense=pyo.minimize,
    )

    # --------------------------------------------------------
    # Cost Components
    # --------------------------------------------------------

    model.cost_components = {
        "node_substitution": node_substitution,
        "node_deletion": node_deletion,
        "node_insertion": node_insertion,

        "replica_node_substitution": node_rep_substitution,
        "replica_node_deletion": node_rep_deletion,
        "replica_node_insertion": node_rep_insertion,

        "intralayer_substitution": intra_substitution,
        "intralayer_deletion": intra_deletion,
        "intralayer_insertion": intra_insertion,

        "interlayer_substitution": inter_substitution,
        "interlayer_deletion": inter_deletion,
        "interlayer_insertion": inter_insertion,

        "layer_deletion": layer_deletion,
        "layer_insertion": layer_insertion,
    }


def build_model(graph_a,graph_b,*,layer_mode="free",node_sub_cost=1.0,node_del_cost=1.0,node_ins_cost=1.0,edge_sub_cost=1.0,
    edge_del_cost=1.0,edge_ins_cost=1.0,layer_del_cost=1.0,layer_ins_cost=1.0,):

    if layer_mode not in ("given", "partial", "free"):
        raise ValueError("layer_mode must be 'given', 'partial' or 'free' .")

    #validate_combination(graph_a, graph_b, layer_mode)
    model = pyo.ConcreteModel(name="MLN_Alignment")

    # Keep input data available on the model.
    model.graph_a = graph_a
    model.graph_b = graph_b
    model.layer_mode = layer_mode

    model.cost_parameters = {"node_sub": node_sub_cost,"node_del": node_del_cost,"node_ins": node_ins_cost,"edge_sub": edge_sub_cost,"edge_del": edge_del_cost,"edge_ins": edge_ins_cost,"layer_del": layer_del_cost,"layer_ins": layer_ins_cost,}

    preprocess_model_nodes(model)

    #add variables
    if layer_mode != 'given':
        add_layer_variables(model)
        add_single_node_variables(model)
    else:
        add_single_node_variables_with_alignment(model)
    add_replica_node_variables(model)
    add_edge_variables(model,layer_mode)

    #add constraints
    if layer_mode != 'given':
        add_replica_alignment_layer_variables_and_constraints(model) 
        add_layer_constraints(model)
        add_single_node_constraints_without_alignment(model)
    else:
        add_single_node_constraints_given_alignment(model)

    add_replica_constraints(model)

    add_edge_constraints(model,layer_mode)

    add_objective(model,layer_mode)

    return model

def extract_solution(model):
    """Extract matching, deletion, insertion, and layer alignment decisions."""

    solution = {"node_matches_single": [],"node_matches_replicated": [],"layer_matches": [],"deleted_single": [],
        "inserted_single": [],"deleted_replicas": [],"inserted_replicas": [],}

    # Single-node matches
    if hasattr(model, "x"):
        for l,i,o,k in model.x:
            if pyo.value(model.x[l,i,o,k]) > 0.5:
                solution["node_matches_single"].append({"source": (l,i),"target": (o,k),})

    # Replicated identity matches
    if hasattr(model, "q"):
        for i, k in model.q:
            if pyo.value(model.q[i, k]) > 0.5:
                solution["node_matches_replicated"].append({"source_identity": i,"target_identity": k,})

    # Layer matches
    if hasattr(model, "f"):
        for l, o in model.f:
            if pyo.value(model.f[l, o]) > 0.5:
                solution["layer_matches"].append({"source_layer": l,"target_layer": o,})

    # Deleted single nodes
    if hasattr(model, "d_single"):
        for l, i in model.d_single:
            if pyo.value(model.d_single[l, i]) > 0.5:
                solution["deleted_single"].append((l, i))

    # Inserted single nodes
    if hasattr(model, "u_single"):
        for o, k in model.u_single:
            if pyo.value(model.u_single[o, k]) > 0.5:
                solution["inserted_single"].append((o, k))

    # Deleted replicated node occurrences
    if hasattr(model, "d_rep"):
        for l, i in model.d_rep:
            if pyo.value(model.d_rep[l, i]) > 0.5:
                solution["deleted_replicas"].append((l, i))

    # Inserted replicated node occurrences
    if hasattr(model, "u_rep"):
        for o, k in model.u_rep:
            if pyo.value(model.u_rep[o, k]) > 0.5:
                solution["inserted_replicas"].append((o, k))

    # Initialize result lists
    solution.setdefault("matched_intra_edges", [])
    solution.setdefault("deleted_intra_edges", [])
    solution.setdefault("inserted_intra_edges", [])

    solution.setdefault("matched_inter_edges", [])
    solution.setdefault("deleted_inter_edges", [])
    solution.setdefault("inserted_inter_edges", [])

    # Variable -> solution key
    variables = {
        "y": "matched_intra_edges",
        "de": "deleted_intra_edges",
        "ue": "inserted_intra_edges",
        "z": "matched_inter_edges",
        "dc": "deleted_inter_edges",
        "uc": "inserted_inter_edges",
    }

    for variable_name, solution_key in variables.items():

        if not hasattr(model, variable_name):
            continue

        variable = getattr(model, variable_name)

        for idx in variable:
            if pyo.value(variable[idx]) > 0.5:
                solution[solution_key].append(idx)

    return solution

def solve_alignment(
    model,
    solver_name=DEFAULT_SOLVER,
    time_limit=TIME_LIMIT,
    max_vars=MAX_ILP_VARS,
    max_constraints=MAX_ILP_CONSTRAINTS,
):
    solver = SolverFactory(solver_name)
    solver.config.time_limit = time_limit

    solver.highs_options["time_limit"] = time_limit
    if not solver.available(exception_flag=False):
        raise RuntimeError( f"Solver {solver_name!r} not available. Installation: pip install pyomo highspy")

    
    n_vars = model.nvariables()
    n_constraints = model.nconstraints()

    # early stop for too large ILPs
    if n_vars > max_vars or n_constraints > max_constraints:
       print("Model too large - skipping")
       return {}, time_limit

    start_time = time.perf_counter()
    result = solver.solve(model,tee=False)
    solve_time = time.perf_counter() - start_time

    status = result.solver.termination_condition

    if status == TerminationCondition.maxTimeLimit:
      print("5-minute time limit reached.")
      return {}, time_limit
    elif status != TerminationCondition.optimal:
        raise RuntimeError(f"No optimal solution: {status}")
    return extract_solution(model), solve_time

def align_and_save(
    graph_a,
    graph_a_name,
    graph_b,
    graph_b_name,
    layer_mode="free",
    save_name="results_mln_ged/alignment_results.csv"
):
    start = time.perf_counter()
    debug=False
    try:
        # 1. generate ILP model
        model = build_model(
            graph_a,
            graph_b,
            layer_mode=layer_mode,
        )

        # 2. solve
     
        solution,solve_time = solve_alignment(model)
        
        runtime = time.perf_counter() - start
        if solution != {}:
        # 3. save results if timelimit was not reached
         save_alignment_result(
            model=model,
            solution=solution,
            mln_1=graph_a_name,
            mln_2=graph_b_name,
            computation_time_sec=runtime,
            solver_time=solve_time,
            json_path="results_mln_ged/alignments.json",
            csv_path=save_name,
            layer_mode=layer_mode
         )
        else:
        # 3. save results if timelimit was reached
         save_alignment_result(
            model=model,
            solution=solution,
            mln_1=graph_a_name,
            mln_2=graph_b_name,
            computation_time_sec=runtime,
            solver_time=solve_time,
            json_path="results_mln_ged/alignments.json",
            csv_path=save_name[:-4]+"_maxTimeConstraint_reached.csv",
            layer_mode=layer_mode)


        print(f"Alignment: {graph_a_name} -> {graph_b_name}")
        print(f"Total cost: {pyo.value(model.objective):.4f}")
        return solution

    except Exception as exc:
        runtime = time.perf_counter() - start

        # 4. save errors if needed
        path = Path(save_name[:-4]+"_errors.csv")
        path.parent.mkdir(parents=True, exist_ok=True)

        row = {
            "mln_1": graph_a_name,
            "mln_2": graph_b_name,
            "layer_mode": layer_mode,
            "runtime_sec": runtime,
            "error_type": type(exc).__name__,
            "error_message": str(exc),
        }

        write_header = not path.exists() or path.stat().st_size == 0

        with path.open("a", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=row.keys())

            if write_header:
                writer.writeheader()

            writer.writerow(row)

        print(f"Alignment raised an error: {exc}")
        return None




if __name__ == "__main__":
    G = MLN(
        layers=["L1", "L2"],
        nodes=[
            ("L1", "A", "Person"),
            ("L1", "B", "Person"),
            ("L2", "A", "Person"),
            ("L2", "C", "Company"),
        ],
        intra_edges=[
            ("L1", "A", "B", "knows"),
            ("L2", "A", "C", "works_at"),
        ],
        inter_edges=[
            ("L1", "A", "L2", "A", None),
            ("L1", "B", "L2", "C", None),
        ],
        layer_direction={
            "L1": "directed",
            "L2": "directed",
        },
        coupling_direction={
            ("L1", "L2"): "undirected",
        },
        layer_labeled={
            "L1": True,
            "L2": True,
        },
        coupling_labeled={
            ("L1", "L2"): False,
        },
    )

    G.validate()
