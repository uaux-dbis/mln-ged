import pyomo.environ as pyo

from mln_ged import MLN, validate_combination, build_model, solve_alignment
from mln_flatten_ged import calculate_flatten_ged_networkx, calculate_flatten_ged_ilp



G = MLN(
        layers=["friends", "colleagues"],
        nodes=[
            ("friends", "A", None),
            ("friends", "B", None),
            ("friends", "C", None),
            ("colleagues", "A", None),
            ("colleagues", "B", None),
            ("colleagues", "C", None),
        ],
        intra_edges=[
            ("friends", "A", "B", None),
            ("colleagues", "B", "C", None),
        ],
        inter_edges=[
            
        ],
        layer_direction={
            "friends": "directed",
            "colleagues": "directed",
        },
        coupling_direction={
            ("friends", "colleagues"): "directed",
        },
        layer_labeled={
            "friends": False,
            "colleagues": False,
        },
        coupling_labeled={
            ("friends", "colleagues"): False,
        },
    )



G1 = MLN(
        layers=["friends", "colleagues", "family"],
        nodes=[
            ("friends", "A", None),
            ("friends", "B", None),
            ("friends", "C", None),
            ("colleagues", "A", None),
            ("colleagues", "B", None),
            ("colleagues", "C", None),
            ("family", "A", None),
            ("family", "B", None),
            ("family", "C", None),


        ],
        intra_edges=[
            ("friends", "A", "B", None),
            ("colleagues", "B", "C", None),
            ("family", "A", "C", None)
        ],
        inter_edges=[
        ],
        layer_direction={
            "friends": "directed",
            "colleagues": "directed",
            "family":"directed"
        },
        coupling_direction={
           ("friends", "colleagues"): "directed",
           ("friends", "family"): "directed",
        },
        layer_labeled={
            "friends": False,
            "colleagues": False,
            "family": False,
        },
        coupling_labeled={
            ("friends", "colleagues"): False,
            ("friends", "family"): False,
        },
    )




validate_combination(G1,G,"given")


print("deleting layer")
model = build_model(
            G1,
            G,
            layer_mode="given",
        )


print("ILP-MLN")
solution,solve_time = solve_alignment(model)
print(solution)
print("total_cost: " + str(pyo.value(model.objective)))
print("Solving time:" + str(solve_time))

print("ILP-Flat deleting layer")
ged, solver_time, mapping_time, mapping = calculate_flatten_ged_ilp(
        G1, G
     )
print(mapping)
print("total_cost: "+str(ged))
print("Solving time:" + str(solver_time))

print("NX-Flat")
ged, solver_time, mapping_time, mapping = calculate_flatten_ged_networkx(
        G1, G
     )

print(mapping)
print("total_cost: "+str(ged))
print("Solving time:" + str(solver_time))




print("__________________________")
print("inserting layer")
model = build_model(
            G,
            G1,
            layer_mode="given",
        )


print("ILP-MLN")
solution,solve_time = solve_alignment(model)
print(solution)
print("total_cost: " + str(pyo.value(model.objective)))
print("Solving time:" + str(solve_time))

print("ILP-Flat inserting layer")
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





