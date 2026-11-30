import time
import networkx as nx

import pyomo.environ as pyo

from pyomo.opt import TerminationCondition
from pyomo.environ import SolverFactory

from mln_config import DEFAULT_SOLVER, TIME_LIMIT
from mln_ged import preprocess_nodes

def simple_flatten(graph):

    # ========================================================
    # 1. Identify replicated and non-replicated nodes
    # ========================================================

    preprocessed = preprocess_nodes(graph)

    replicas = preprocessed["replicas"]
    single_nodes = preprocessed["single_nodes"]

    # ========================================================
    # 2. Construct physical nodes one for each replica per layer and single node
    # ========================================================


    node_labels = {}

    # Replicated nodes
    for layer, node_id, label in replicas:

        key = "rep"+str(node_id)+str(layer)
        node_labels[key] = label
    # Non-replicated nodes
    for layer, node_id, label in single_nodes:

        key = "nonrep"+str(node_id)+str(layer)
        node_labels[key] = label

    # ========================================================
    # 3. Extract and aggregate edges
    # ========================================================


    edge_labels=dict()
    def add_edge(node_labels,l1,l2,i,j,label,type):

        if "nonrep"+str(i)+str(l1) in node_labels:
           source="nonrep"+str(i)+str(l1)
        else:
            source="rep"+str(i)+str(l1)
        if "nonrep"+str(j)+str(l2) in node_labels:
           target="nonrep"+str(j)+str(l2)
        else:
            target="rep"+str(j)+str(l2)
        edge_labels[(source,target)]=label

    for l, i, j, label in graph.intra_edges:

        add_edge(node_labels,l, l, i, j, label, "intra")

    # Interlayer edges
    for l1, i, l2, j, label in graph.inter_edges:

        add_edge(node_labels,l1, l2, i, j, label, "inter")
    return node_labels, edge_labels



def flatten_mln(graph):

    # ========================================================
    # 1. Identify replicated and non-replicated nodes
    # ========================================================

    preprocessed = preprocess_nodes(graph)

    replicas = preprocessed["replicas"]
    single_nodes = preprocessed["single_nodes"]

    # ========================================================
    # 2. Construct physical nodes and composite labels
    # ========================================================

    node_keys = {}
    node_labels = {}

    # Replicated nodes
    for layer, node_id, label in replicas:

        key = ("rep", node_id)

        node_keys[(layer, node_id)] = key

        if key not in node_labels:
            node_labels[key] = {}

        node_labels[key][layer] = label

    # Non-replicated nodes
    for layer, node_id, label in single_nodes:

        key = ("nonrep", layer, node_id)

        node_keys[(layer, node_id)] = key

        node_labels[key] = {
            "label": label,
            "layer": layer,
        }

    # ========================================================
    # 3. Extract and aggregate edges
    # ========================================================

    composite = {}
    ordinary = []

    def add_edge(l1, l2, i, j, label, edge_type):

        source = node_keys[(l1, i)]
        target = node_keys[(l2, j)]

        component = (edge_type, l1, l2)

        original_edge = (l1, i, l2, j, label)

        # At least one endpoint is replicated
        if source[0] == "rep" or target[0] == "rep":

            key = (source, target)

            if key not in composite:
                composite[key] = {
                    "source": key[0],
                    "target": key[1],
                    "components": {},
                    "component_edges": {},
                    "class": (
                        source[0],
                        target[0],
                    ),
                    "kind": "composite",
                }

            if not  component in composite[key]["components"]:
            
             composite[key]["components"][component] = label

             composite[key]["component_edges"][component] = (
                original_edge
             )

        else:

            ordinary.append({
                "source": source,
                "target": target,
                "label": label,
                "component": component,
                "original": original_edge,
                "class": (
                    source[0],
                    target[0],
                ),
                "kind": "ordinary",
            })

    # Intralayer edges
    for l, i, j, label in graph.intra_edges:

        add_edge(l, l, i, j, label, "intra")

    # Interlayer edges
    for l1, i, l2, j, label in graph.inter_edges:

        add_edge(l1, l2, i, j, label, "inter")

    # ========================================================
    # 4. Combine edges
    # ========================================================

    edges = list(composite.values()) + ordinary

    # ========================================================
    # 5. Return flattened representation
    # ========================================================

    return {
        "nodes": list(node_labels.keys()),
        "node_labels": node_labels,
        "edges": edges,
    }



def calculate_edit_costs(
    A,
    B,
    node_sub_cost=1.0,
    node_del_cost=1.0,
    node_ins_cost=1.0,
    edge_sub_cost=1.0,
    edge_del_cost=1.0,
    edge_ins_cost=1.0,
):
    BIG_M = 1e9

    # ========================================================
    # 1. Node substitution cost
    # ========================================================

    def node_sub(a, b):

        # Different node types
        if a[0] != b[0]:
            return BIG_M

        labels_a = A["node_labels"][a]
        labels_b = B["node_labels"][b]

        # Non-replicated nodes
        if a[0] == "nonrep":

            if labels_a["layer"] != labels_b["layer"]:
                return BIG_M

            return (
                0
                if labels_a["label"] == labels_b["label"]
                else node_sub_cost
            )

        # Replicated nodes
        total = 0

        for layer in set(labels_a) | set(labels_b):

            if layer in labels_a and layer in labels_b:

                total += (
                    0
                    if labels_a[layer] == labels_b[layer]
                    else node_sub_cost
                )

            elif layer in labels_a:
                total += node_del_cost

            else:
                total += node_ins_cost

        return total

    # ========================================================
    # 2. Node deletion cost
    # ========================================================

    def node_del(node):

        labels = A["node_labels"][node]

        if node[0] == "nonrep":
            return node_del_cost

        return len(labels) * node_del_cost

    # ========================================================
    # 3. Node insertion cost
    # ========================================================

    def node_ins(node):

        labels = B["node_labels"][node]

        if node[0] == "nonrep":
            return node_ins_cost

        return len(labels) * node_ins_cost

    # ========================================================
    # 4. Edge substitution cost
    # ========================================================

    def edge_sub(e1, e2):

        # Ordinary and composite edges
        if e1["kind"] != e2["kind"]:
            return BIG_M

        # Different endpoint types
        if e1["class"] != e2["class"]:
            return BIG_M

        # Ordinary edges
        if e1["kind"] == "ordinary":

            if e1["component"] != e2["component"]:
                return BIG_M

            return (
                0
                if e1["label"] == e2["label"]
                else edge_sub_cost
            )

        # Composite edges
        components_a = e1["components"]
        components_b = e2["components"]

        total = 0

        for component in set(components_a) | set(components_b):

            if component in components_a and component in components_b:

                total += (
                    0
                    if components_a[component] == components_b[component]
                    else edge_sub_cost
                )

            elif component in components_a:
                total += edge_del_cost

            else:
                total += edge_ins_cost

        return total

    # ========================================================
    # 5. Edge deletion cost
    # ========================================================

    def edge_del(edge):

        if edge["kind"] == "ordinary":
            return edge_del_cost

        return len(edge["components"]) * edge_del_cost

    # ========================================================
    # 6. Edge insertion cost
    # ========================================================

    def edge_ins(edge):

        if edge["kind"] == "ordinary":
            return edge_ins_cost

        return len(edge["components"]) * edge_ins_cost

    # ========================================================
    # 7. Return cost functions
    # ========================================================

    return {
        "node_sub": node_sub,
        "node_del": node_del,
        "node_ins": node_ins,
        "edge_sub": edge_sub,
        "edge_del": edge_del,
        "edge_ins": edge_ins,
    }



def build_flattened_mapping(
    A,
    B,
    node_matches,
    node_deletions,
    node_insertions,
    edge_matches,
    edge_deletions,
    edge_insertions,
):

    solution = {
        "node_matches_single": [],
        "node_matches_replicated": [],

        "deleted_single": [],
        "inserted_single": [],

        "deleted_replicas": [],
        "inserted_replicas": [],

        "matched_intra_edges": [],
        "deleted_intra_edges": [],
        "inserted_intra_edges": [],

        "matched_inter_edges": [],
        "deleted_inter_edges": [],
        "inserted_inter_edges": [],
    }

    # ========================================================
    # 1. Node mappings
    # ========================================================

    for source, target in node_matches:

        if source[0] == "nonrep":

            solution["node_matches_single"].append({
                "source": (source[1], source[2]),
                "target": (target[1], target[2]),
            })

        else:

            solution["node_matches_replicated"].append({
                "source_identity": source[1],
                "target_identity": target[1],
            })

    # ========================================================
    # 2. Node deletions
    # ========================================================

    for node in node_deletions:

        if node[0] == "nonrep":

            solution["deleted_single"].append(
                (node[1], node[2])
            )

        else:

            for layer in A["node_labels"][node]:

                solution["deleted_replicas"].append(
                    (layer, node[1])
                )

    # ========================================================
    # 3. Node insertions
    # ========================================================

    for node in node_insertions:

        if node[0] == "nonrep":

            solution["inserted_single"].append(
                (node[1], node[2])
            )

        else:

            for layer in B["node_labels"][node]:

                solution["inserted_replicas"].append(
                    (layer, node[1])
                )

    # ========================================================
    # 4. Edge classification
    # ========================================================

    def add_matched(source_edge, target_edge):

        category = (
            "intra"
            if source_edge[0] == source_edge[2]
            else "inter"
        )

        solution[f"matched_{category}_edges"].append({
            "source": source_edge,
            "target": target_edge,
        })

    def add_deleted(edge):

        category = (
            "intra"
            if edge[0] == edge[2]
            else "inter"
        )

        solution[f"deleted_{category}_edges"].append(edge)

    def add_inserted(edge):

        category = (
            "intra"
            if edge[0] == edge[2]
            else "inter"
        )

        solution[f"inserted_{category}_edges"].append(edge)

    # ========================================================
    # 5. Expand composite edges
    # ========================================================

    def expand_matched(edge_a, edge_b):

        if edge_a["kind"] == "ordinary":

            add_matched(
                edge_a["original"],
                edge_b["original"],
            )

            return

        components_a = edge_a["components"]
        components_b = edge_b["components"]

        endpoints_a = edge_a["component_edges"]
        endpoints_b = edge_b["component_edges"]

        for component in set(components_a) | set(components_b):

            in_a = component in components_a
            in_b = component in components_b

            if in_a and in_b:

                add_matched(
                    endpoints_a[component],
                    endpoints_b[component],
                )

            elif in_a:

                add_deleted(endpoints_a[component])

            else:

                add_inserted(endpoints_b[component])

    def expand_deleted(edge):

        if edge["kind"] == "ordinary":

            add_deleted(edge["original"])

        else:

            for component in edge["components"]:

                add_deleted(
                    edge["component_edges"][component]
                )

    def expand_inserted(edge):

        if edge["kind"] == "ordinary":

            add_inserted(edge["original"])

        else:

            for component in edge["components"]:

                add_inserted(
                    edge["component_edges"][component]
                )

    # ========================================================
    # 6. Edge mappings
    # ========================================================

    for edge_a, edge_b in edge_matches:

        expand_matched(edge_a, edge_b)

    # ========================================================
    # 7. Edge deletions
    # ========================================================

    for edge in edge_deletions:

        expand_deleted(edge)

    # ========================================================
    # 8. Edge insertions
    # ========================================================

    for edge in edge_insertions:

        expand_inserted(edge)

    return solution



def calculate_flatten_ged_ilp(
    graph_a,
    graph_b,
    node_sub_cost=1.0,
    node_del_cost=1.0,
    node_ins_cost=1.0,
    edge_sub_cost=1.0,
    edge_del_cost=1.0,
    edge_ins_cost=1.0,
    layer_del_cost=1.0,
    layer_ins_cost=1.0,
    solver_name=DEFAULT_SOLVER,
    time_limit=TIME_LIMIT,
):

    # ========================================================
    # 1. Flattening
    # ========================================================

    A = flatten_mln(graph_a)
    B = flatten_mln(graph_b)

    VA = A["nodes"]
    VB = B["nodes"]

    EA = A["edges"]
    EB = B["edges"]

    # ========================================================
    # 2. Shared cost functions
    # ========================================================

    costs = calculate_edit_costs(
        A,
        B,
        node_sub_cost=node_sub_cost,
        node_del_cost=node_del_cost,
        node_ins_cost=node_ins_cost,
        edge_sub_cost=edge_sub_cost,
        edge_del_cost=edge_del_cost,
        edge_ins_cost=edge_ins_cost,
    )

    # ========================================================
    # 3. Build ILP model
    # ========================================================

    model = pyo.ConcreteModel()

    model.VA = pyo.RangeSet(0, len(VA) - 1)
    model.VB = pyo.RangeSet(0, len(VB) - 1)

    model.EA = pyo.RangeSet(0, len(EA) - 1)
    model.EB = pyo.RangeSet(0, len(EB) - 1)

    # --------------------------------------------------------
    # 3.1 Node mapping variables
    # --------------------------------------------------------

    model.x = pyo.Var(
        model.VA,
        model.VB,
        domain=pyo.Binary,
    )

    model.d = pyo.Var(model.VA, domain=pyo.Binary)
    model.u = pyo.Var(model.VB, domain=pyo.Binary)

    node_costs = {
        (i, k): costs["node_sub"](VA[i], VB[k])
        for i in range(len(VA))
        for k in range(len(VB))
    }

    # --------------------------------------------------------
    # 3.2 Edge mapping variables
    # --------------------------------------------------------

    edge_pairs = [
        (ei, fi, 0)
        for ei in range(len(EA))
        for fi in range(len(EB))
    ]

    model.edge_pairs = pyo.Set(
        initialize=edge_pairs,
        dimen=3,
    )

    model.y = pyo.Var(
        model.edge_pairs,
        domain=pyo.Binary,
    )

    model.de = pyo.Var(model.EA, domain=pyo.Binary)
    model.ue = pyo.Var(model.EB, domain=pyo.Binary)

    # ========================================================
    # 4. Node constraints
    # ========================================================

    model.constraints = pyo.ConstraintList()

    for i in range(len(VA)):

        model.constraints.add(
            sum(model.x[i, k] for k in range(len(VB)))
            + model.d[i] == 1
        )

    for k in range(len(VB)):

        model.constraints.add(
            sum(model.x[i, k] for i in range(len(VA)))
            + model.u[k] == 1
        )

    # ========================================================
    # 5. Edge constraints
    # ========================================================

    # Every source edge is mapped or deleted
    for ei in range(len(EA)):

        model.constraints.add(
            sum(
                model.y[e, fi, rev]
                for e, fi, rev in edge_pairs
                if e == ei
            ) + model.de[ei] == 1
        )

    # Every target edge is mapped or inserted
    for fi in range(len(EB)):

        model.constraints.add(
            sum(
                model.y[ei, f, rev]
                for ei, f, rev in edge_pairs
                if f == fi
            ) + model.ue[fi] == 1
        )

    # --------------------------------------------------------
    # 5.1 Endpoint dependencies
    # --------------------------------------------------------

    node_index_a = {
        node: i for i, node in enumerate(VA)
    }

    node_index_b = {
        node: i for i, node in enumerate(VB)
    }

    for ei, fi, rev in edge_pairs:

        ea = EA[ei]
        eb = EB[fi]

        a1 = node_index_a[ea["source"]]
        a2 = node_index_a[ea["target"]]

        if rev:
            b1 = node_index_b[eb["target"]]
            b2 = node_index_b[eb["source"]]
        else:
            b1 = node_index_b[eb["source"]]
            b2 = node_index_b[eb["target"]]

        y = model.y[ei, fi, rev]

        model.constraints.add(y <= model.x[a1, b1])
        model.constraints.add(y <= model.x[a2, b2])

        model.constraints.add(
            y >= model.x[a1, b1] + model.x[a2, b2] - 1
        )

    # ========================================================
    # 6. Objective function
    # ========================================================

    node_sub_term = sum(
        node_costs[i, k] * model.x[i, k]
        for i in range(len(VA))
        for k in range(len(VB))
    )

    node_del_term = sum(
        costs["node_del"](VA[i]) * model.d[i]
        for i in range(len(VA))
    )

    node_ins_term = sum(
        costs["node_ins"](VB[k]) * model.u[k]
        for k in range(len(VB))
    )

    edge_sub_term = sum(
        costs["edge_sub"](EA[ei], EB[fi])
        * model.y[ei, fi, rev]
        for ei, fi, rev in edge_pairs
    )

    edge_del_term = sum(
        costs["edge_del"](EA[ei]) * model.de[ei]
        for ei in range(len(EA))
    )

    edge_ins_term = sum(
        costs["edge_ins"](EB[fi]) * model.ue[fi]
        for fi in range(len(EB))
    )

    LA = graph_a.layers
    LB = graph_b.layers
    common = set(LA) & set(LB)
    layer_deletion = (len(LA) - len(common)) * layer_del_cost
    layer_insertion = (len(LB) - len(common)) * layer_ins_cost

    model.objective = pyo.Objective(
        expr=(
            node_sub_term
            + node_del_term
            + node_ins_term
            + edge_sub_term
            + edge_del_term
            + edge_ins_term + layer_deletion+layer_insertion
        ),
        sense=pyo.minimize,
    )



    # ========================================================
    # 7. Solve
    # ========================================================

    solver = SolverFactory(solver_name)

    if not solver.available(exception_flag=False):
        raise RuntimeError(
            f"Solver {solver_name!r} unavailable."
        )

    solver.highs_options["time_limit"] = time_limit

    start_time = time.perf_counter()
    try:
       result = solver.solve(model, tee=False)
    except Exception as e:
       print('max model size reached')
       return -1, 301, 0, {}
    solver_time = time.perf_counter() - start_time

    status = result.solver.termination_condition
    
    if status == TerminationCondition.maxTimeLimit:

        print("Time limit reached.")

        return -1, solver_time, 0, {}

    if status != TerminationCondition.optimal:

        print(
            f"Flatten GED not optimal: {status}"
        )
        return -1, 302, 0, {}

    # ========================================================
    # 8. Extract common mapping
    # ========================================================

    start_mapping = time.perf_counter()

    node_matches = []
    node_deletions = []
    node_insertions = []

    edge_matches = []
    edge_deletions = []
    edge_insertions = []

    # Node matches
    for i, k in model.x:

        if pyo.value(model.x[i, k]) > 0.5:

            node_matches.append((VA[i], VB[k]))

    # Node deletions
    for i in model.d:

        if pyo.value(model.d[i]) > 0.5:

            node_deletions.append(VA[i])

    # Node insertions
    for k in model.u:

        if pyo.value(model.u[k]) > 0.5:

            node_insertions.append(VB[k])

    # Edge matches
    for ei, fi, rev in model.y:

        if pyo.value(model.y[ei, fi, rev]) > 0.5:

            edge_matches.append((EA[ei], EB[fi]))

    # Edge deletions
    for ei in model.de:

        if pyo.value(model.de[ei]) > 0.5:

            edge_deletions.append(EA[ei])

    # Edge insertions
    for fi in model.ue:

        if pyo.value(model.ue[fi]) > 0.5:

            edge_insertions.append(EB[fi])

    mapping = build_flattened_mapping(
        A=A,
        B=B,
        node_matches=node_matches,
        node_deletions=node_deletions,
        node_insertions=node_insertions,
        edge_matches=edge_matches,
        edge_deletions=edge_deletions,
        edge_insertions=edge_insertions,
    )

    mapping_time = time.perf_counter() - start_mapping

    # ========================================================
    # 9. Return
    # ========================================================
    return (
        float(pyo.value(model.objective)),
        solver_time,
        mapping_time,
        mapping,
    )


def calculate_flatten_ged_networkx(
    graph_a,
    graph_b,
    node_sub_cost=1.0,
    node_del_cost=1.0,
    node_ins_cost=1.0,
    edge_sub_cost=1.0,
    edge_del_cost=1.0,
    edge_ins_cost=1.0,
    layer_del_cost=1.0,
    layer_ins_cost=1.0,
    time_limit=TIME_LIMIT,
):

    # ========================================================
    # 1. Flattening
    # ========================================================

    A = flatten_mln(graph_a)
    B = flatten_mln(graph_b)

    VA = A["nodes"]
    VB = B["nodes"]

    EA = A["edges"]
    EB = B["edges"]

    # ========================================================
    # 2. Shared cost functions
    # ========================================================

    costs = calculate_edit_costs(
        A,
        B,
        node_sub_cost=node_sub_cost,
        node_del_cost=node_del_cost,
        node_ins_cost=node_ins_cost,
        edge_sub_cost=edge_sub_cost,
        edge_del_cost=edge_del_cost,
        edge_ins_cost=edge_ins_cost,
    )

    # ========================================================
    # 3. Construct NetworkX graphs
    # ========================================================

    G1 = nx.DiGraph()
    G2 = nx.DiGraph()

    # Use integer identifiers internally.
    # Original flattening keys are stored as attributes.

    node_index_a = {
        node: i for i, node in enumerate(VA)
    }

    node_index_b = {
        node: i for i, node in enumerate(VB)
    }

    for i, node in enumerate(VA):
        G1.add_node(i, key=node)

    for i, node in enumerate(VB):
        G2.add_node(i, key=node)

    # Add edges with their original flattening information.
    # No multigraph: each physical edge exists exactly once.

    for edge in EA:

        source = node_index_a[edge["source"]]
        target = node_index_a[edge["target"]]

        if G1.has_edge(source, target):
            raise ValueError(
                "Duplicate edge in flattened graph A."
            )

        G1.add_edge(
            source,
            target,
            data=edge,
        )

    for edge in EB:

        source = node_index_b[edge["source"]]
        target = node_index_b[edge["target"]]

        if G2.has_edge(source, target):
            raise ValueError(
                "Duplicate edge in flattened graph B."
            )

        G2.add_edge(
            source,
            target,
            data=edge,
        )

    # ========================================================
    # 4. NetworkX cost callbacks
    # ========================================================

    def node_subst_cost(attrs_a, attrs_b):

        return costs["node_sub"](
            attrs_a["key"],
            attrs_b["key"],
        )

    def node_del_cost_callback(attrs):

        return costs["node_del"](
            attrs["key"]
        )

    def node_ins_cost_callback(attrs):

        return costs["node_ins"](
            attrs["key"]
        )

    def edge_subst_cost(attrs_a, attrs_b):

        return costs["edge_sub"](
            attrs_a["data"],
            attrs_b["data"],
        )

    def edge_del_cost_callback(attrs):

        return costs["edge_del"](
            attrs["data"]
        )

    def edge_ins_cost_callback(attrs):

        return costs["edge_ins"](
            attrs["data"]
        )


    # ========================================================
    # 5. Calculate GED with timeout
    # ========================================================

    start_time = time.perf_counter()

    best_path = None

    for node_path, edge_path, cost in nx.optimize_edit_paths(
        G1,
        G2,
        node_subst_cost=node_subst_cost,
        node_del_cost=node_del_cost_callback,
        node_ins_cost=node_ins_cost_callback,
        edge_subst_cost=edge_subst_cost,
        edge_del_cost=edge_del_cost_callback,
        edge_ins_cost=edge_ins_cost_callback,
        timeout=time_limit,
    ):
        best_path = (node_path, edge_path, cost)

    solver_time = time.perf_counter() - start_time

    # ========================================================
    # 6. Timeout check
    # ========================================================

    if solver_time >= time_limit:
        print("NetworkX: time limit reached.")
        return -1, time_limit, 0, {}

    if best_path is None:
        return -1, solver_time, 0, {}

    node_path, edge_path, ged = best_path

    # ========================================================
    # 7. Extract mapping
    # ========================================================

    start_mapping = time.perf_counter()

    node_matches = []
    node_deletions = []
    node_insertions = []

    edge_matches = []
    edge_deletions = []
    edge_insertions = []

    # --------------------------------------------------------
    # 7.1 Node decisions
    # --------------------------------------------------------

    for source, target in node_path:

        if source is not None and target is not None:
            node_matches.append((VA[source], VB[target]))

        elif source is not None:
            node_deletions.append(VA[source])

        elif target is not None:
            node_insertions.append(VB[target])

    # --------------------------------------------------------
    # 7.2 Edge decisions
    # --------------------------------------------------------

    for source, target in edge_path:

        if source is not None and target is not None:

            edge_matches.append((
                G1.edges[source]["data"],
                G2.edges[target]["data"],
            ))

        elif source is not None:
            edge_deletions.append(G1.edges[source]["data"])

        elif target is not None:
            edge_insertions.append(G2.edges[target]["data"])

    # ========================================================
    # 8. Build common mapping
    # ========================================================

    mapping = build_flattened_mapping(
        A=A,
        B=B,
        node_matches=node_matches,
        node_deletions=node_deletions,
        node_insertions=node_insertions,
        edge_matches=edge_matches,
        edge_deletions=edge_deletions,
        edge_insertions=edge_insertions,
    )

    mapping_time = time.perf_counter() - start_mapping

    # ========================================================
    # 9. Return
    # ========================================================
    LA = graph_a.layers
    LB = graph_b.layers
    common = set(LA) & set(LB)
    layer_deletion = (len(LA) - len(common)) * layer_del_cost
    layer_insertion = (len(LB) - len(common)) * layer_ins_cost

    return (
        float(ged)+layer_deletion+layer_insertion,
        solver_time,
        mapping_time,
        mapping,
    )



def calculate_baseline_ged_networkx(
    graph_a,
    graph_b,
    node_sub_cost=1.0,
    edge_sub_cost=1.0,
    time_limit=TIME_LIMIT,
):
    # ========================================================
    # 1. Flattening
    # ========================================================

    node_labels_a,edge_labels_a = simple_flatten(graph_a)
    node_labels_b,edge_labels_b = simple_flatten(graph_b)

    G1 = nx.DiGraph()
    G2 = nx.DiGraph()

    for i in node_labels_a.keys():
        G1.add_node(i, label=node_labels_a[i])

    for i in node_labels_b.keys():
        G2.add_node(i, label=node_labels_b[i])

    def node_subst_cost(n1_attrs, n2_attrs):
        return 0 if n1_attrs.get("label") == n2_attrs.get("label") else node_sub_cost
    def edge_subst_cost(e1_attrs, e2_attrs):
     return 0 if e1_attrs.get("label") == e2_attrs.get("label") else edge_sub_cost
    for edge in edge_labels_a.keys():

        source = edge[0]
        target = edge[1]

        G1.add_edge(
            source,
            target,
            label= edge_labels_a[edge],
        )

    for edge in  edge_labels_b.keys():
        source = edge[0]
        target = edge[1]


        G2.add_edge(
            source,
            target,
            label=edge_labels_b[edge],
        )

    start_time = time.perf_counter()

    best_path = None

    for node_path, edge_path, cost in nx.optimize_edit_paths(
        G1,
        G2,
        node_subst_cost=node_subst_cost,
        edge_subst_cost=edge_subst_cost,
        timeout=time_limit,
    ):
        best_path = (node_path, edge_path, cost)

    solver_time = time.perf_counter() - start_time
    # ========================================================
    # 2. Timeout check
    # ========================================================

    if solver_time >= time_limit:
        print("NetworkX: time limit reached.")
        return -1, time_limit, 0, {}

    if best_path is None:
        return -1, solver_time, 0, {}

    return cost, solver_time, 0, {}


