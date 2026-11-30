import pyomo.environ as pyo

from mln_ged import MLN, validate_combination, build_model, solve_alignment
from mln_flatten_ged import calculate_flatten_ged_networkx, calculate_flatten_ged_ilp



G = MLN(
        layers=["L1", "L2"],
        nodes=[
            ("L1", "A", "Person"),
            ("L1", "B", "Person"),
            ("L2", "C", "University"),
            ("L1", "D", "Person"),
        ],
        intra_edges=[
            ("L1", "A", "B", "knows"),
            ("L1", "B", "D", "knows"),
        ],
        inter_edges=[
            ("L1", "A", "L2", "C", "works_at"),
        ],
        layer_direction={
            "L1": "directed",
            "L2": "directed",
        },
        coupling_direction={
            ("L1", "L2"): "directed",
        },
        layer_labeled={
            "L1": True,
            "L2": True,
        },
        coupling_labeled={
            ("L1", "L2"): False,
        },
    )


G1 = MLN(
        layers=["L1", "L2"],
        nodes=[
            ("L1", "A", "Person"),
            ("L1", "B", "Person"),
            ("L2", "C", "University"),
            ("L2", "D", "Hospital"),
        ],
        intra_edges=[
            ("L1", "A", "B", "knows"),
        ],
        inter_edges=[
            ("L1", "A", "L2", "C", "works_at"),
            ("L1", "B", "L2", "D", "works_at"),
        ],
        layer_direction={
            "L1": "directed",
            "L2": "directed",
        },
        coupling_direction={
            ("L1", "L2"): "directed",
        },
        layer_labeled={
            "L1": True,
            "L2": True,
        },
        coupling_labeled={
            ("L1", "L2"): False,
        },
    )

validate_combination(G1,G,"given")

model = build_model(
            G1,
            G,
            layer_mode="given",
        )


print("ILP-MLN:")
solution,solve_time = solve_alignment(model)
print(solution)
print("total_cost: " + str(pyo.value(model.objective)))
print("Solving time:" + str(solve_time))

print("ILP-Flat")
ged, solver_time, mapping_time, mapping = calculate_flatten_ged_ilp(
        G, G1
     )
print(mapping)
print("total_cost: "+str(ged))
print("Solving time:" + str(solver_time))


print("NX-Flat")
ged, solver_time, mapping_time, mapping = calculate_flatten_ged_networkx(
        G, G1
     )

print(mapping)
print("total_cost: "+str(ged))
print("Solving time:" + str(solver_time))

