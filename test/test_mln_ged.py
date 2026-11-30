import csv
import json

import pyomo.environ as pyo
import pytest

from mln_flatten_ged import (
    calculate_baseline_ged_networkx,
    calculate_flatten_ged_ilp,
    calculate_flatten_ged_networkx,
)
from mln_ged import (
    MLN,
    align_and_save,
    build_model,
    generate_modelsize,
    save_alignment_result,
    solve_alignment,
    validate_combination,
)


def _solve_mln_ged(graph_a, graph_b, layer_mode="given", **cost_kwargs):
    model = build_model(graph_a, graph_b, layer_mode=layer_mode, **cost_kwargs)
    solution, _ = solve_alignment(model)
    return float(pyo.value(model.objective)), solution


def test_mln_validation_and_json_roundtrip(tmp_path):
    graph = MLN(
        layers=["L1", "L2"],
        nodes=[
            ("L1", "A", "Person"),
            ("L2", "A", "Person"),
            ("L2", "B", "City"),
        ],
        intra_edges=[("L2", "A", "B", "lives_in")],
        inter_edges=[("L1", "A", "L2", "B", "visits")],
        layer_direction={"L1": "directed", "L2": "directed"},
        layer_labeled={"L1": True, "L2": True},
        coupling_direction={("L1", "L2"): "directed"},
        coupling_labeled={("L1", "L2"): True},
    )
    graph.validate()
    assert graph.validate_replicas() is True

    bad = MLN(
        layers=["L1"],
        nodes=[("L1", "A", "Person")],
        intra_edges=[("L1", "A", "Missing", "knows")],
    )
    with pytest.raises(ValueError):
        bad.validate()


@pytest.mark.parametrize("layer_mode", ["given", "partial", "free"])
def test_single_only_multilayer_all_modes(layer_mode):
    g1 = MLN(
        layers=["L1", "L2"],
        nodes=[("L1", "a", "X"), ("L2", "b", "Y")],
        intra_edges=[],
        inter_edges=[("L1", "a", "L2", "b", "rel")],
    )
    g2 = MLN(
        layers=["L1", "L2"],
        nodes=[("L1", "a", "X"), ("L2", "b", "Z")],
        intra_edges=[],
        inter_edges=[("L1", "a", "L2", "b", "rel")],
    )
    validate_combination(g1, g2, layer_mode)
    cost, sol = _solve_mln_ged(g1, g2, layer_mode=layer_mode)
    assert cost == pytest.approx(1.0)
    assert sol["node_matches_replicated"] == []


def test_disjoint_layers_given_mode_does_not_crash():
    g1 = MLN(layers=["L1"], nodes=[("L1", "a", "X")], intra_edges=[])
    g2 = MLN(layers=["L2"], nodes=[("L2", "b", "X")], intra_edges=[])
    cost, _ = _solve_mln_ged(g1, g2, layer_mode="given")
    assert cost == pytest.approx(2.0)


def test_directed_bidirectional_replicas_equivalence():
    g1 = MLN(
        layers=["L1", "L2"],
        nodes=[
            ("L1", "A", "X"),
            ("L2", "A", "X"),
            ("L1", "B", "Y"),
            ("L2", "B", "Y"),
        ],
        intra_edges=[("L1", "A", "B", "e1"), ("L1", "B", "A", "e2")],
        inter_edges=[("L1", "A", "L2", "B", "c1")],
    )
    g2 = MLN(
        layers=["L1", "L2"],
        nodes=[
            ("L1", "A", "X"),
            ("L2", "A", "X"),
            ("L1", "B", "Y"),
            ("L2", "B", "Y"),
        ],
        intra_edges=[("L1", "A", "B", "e1"), ("L1", "B", "A", "e3")],
        inter_edges=[("L1", "A", "L2", "B", "c1")],
    )
    c_mln, _ = _solve_mln_ged(g1, g2, layer_mode="given")
    c_ilpf, _, _, _ = calculate_flatten_ged_ilp(g1, g2)
    c_nxf, _, _, _ = calculate_flatten_ged_networkx(g1, g2)
    assert c_mln == pytest.approx(1.0)
    assert c_ilpf == pytest.approx(1.0)
    assert c_nxf == pytest.approx(1.0)


def test_hybrid_mln_equivalence():
    g1 = MLN(
        layers=["L1", "L2"],
        nodes=[
            ("L1", "R1", "N"),
            ("L2", "R1", "N"),
            ("L1", "S1", "A"),
            ("L2", "S2", "B"),
        ],
        intra_edges=[("L1", "R1", "S1", "e1")],
        inter_edges=[("L1", "R1", "L2", "S2", "c1")],
    )
    g2 = MLN(
        layers=["L1", "L2"],
        nodes=[
            ("L1", "R1", "N"),
            ("L2", "R1", "N"),
            ("L1", "S1", "A"),
            ("L2", "S2", "C"),
        ],
        intra_edges=[("L1", "R1", "S1", "e1")],
        inter_edges=[("L1", "R1", "L2", "S2", "c2")],
    )
    c_mln, _ = _solve_mln_ged(g1, g2, layer_mode="given")
    c_ilpf, _, _, _ = calculate_flatten_ged_ilp(g1, g2)
    c_nxf, _, _, _ = calculate_flatten_ged_networkx(g1, g2)
    assert c_mln == pytest.approx(2.0)
    assert c_ilpf == pytest.approx(2.0)
    assert c_nxf == pytest.approx(2.0)


def test_undirected_mln_equivalence():
    g1 = MLN(
        layers=["L1", "L2"],
        nodes=[("L1", "A", "C"), ("L1", "B", "C"), ("L2", "C", "O")],
        intra_edges=[("L1", "A", "B", "single")],
        inter_edges=[("L1", "B", "L2", "C", "double")],
        layer_direction={"L1": "undirected", "L2": "undirected"},
        coupling_direction={("L1", "L2"): "undirected"},
    )
    g2 = MLN(
        layers=["L1", "L2"],
        nodes=[("L1", "A", "C"), ("L1", "B", "C"), ("L2", "C", "O")],
        intra_edges=[("L1", "B", "A", "single")],
        inter_edges=[("L1", "B", "L2", "C", "single")],
        layer_direction={"L1": "undirected", "L2": "undirected"},
        coupling_direction={("L1", "L2"): "undirected"},
    )
    c_ilpf, _, _, _ = calculate_flatten_ged_ilp(g1, g2)
    c_nxf, _, _, _ = calculate_flatten_ged_networkx(g1, g2)
    assert c_ilpf == pytest.approx(1.0)
    assert c_nxf == pytest.approx(1.0)


def test_nx_naive_honors_edge_labels_and_costs():
    g1 = MLN(
        layers=["L1"],
        nodes=[("L1", "A", "X"), ("L1", "B", "Y")],
        intra_edges=[("L1", "A", "B", "e1")],
    )
    g2 = MLN(
        layers=["L1"],
        nodes=[("L1", "A", "X"), ("L1", "B", "Z")],
        intra_edges=[("L1", "A", "B", "e2")],
    )
    cost_sub, _, _, _ = calculate_baseline_ged_networkx(
        g1,
        g2,
        node_sub_cost=0.5,
        edge_sub_cost=0.8,
    )
    assert cost_sub == pytest.approx(1.3)

    cost_del_ins, _, _, _ = calculate_baseline_ged_networkx(
        g1, g2, node_sub_cost=2.0, edge_sub_cost=3.0
    )
    assert cost_del_ins == pytest.approx(4.0)


def test_modelsize_guardrail_and_persistence(tmp_path):
    g1 = MLN(layers=["L1"], nodes=[("L1", "A", "X")], intra_edges=[])
    g2 = MLN(layers=["L1"], nodes=[("L1", "A", "Y")], intra_edges=[])

    stats = generate_modelsize(g1, "g1", g2, "g2", "free")
    assert stats["num_variables"] > 0
    assert stats["num_constraints"] > 0

    model = build_model(g1, g2, layer_mode="free")
    sol_skip, elapsed = solve_alignment(model, max_vars=0)
    assert sol_skip == {}
    assert elapsed == 300

    json_path = tmp_path / "align.json"
    csv_path = tmp_path / "results.csv"
    sol, solve_t = solve_alignment(model)
    save_alignment_result(
        model,
        sol,
        "g1",
        "g2",
        0.1,
        solve_t,
        json_path=json_path,
        csv_path=csv_path,
        save_alignment_json=True,
    )
    saved = json.loads(json_path.read_text(encoding="utf-8"))
    assert len(saved) == 1
    assert saved[0]["mln_1"] == "g1"

    out_csv = tmp_path / "batch.csv"
    res = align_and_save(g1, "g1", g2, "g2", layer_mode="free", save_name=str(out_csv))
    assert res is not None
    with out_csv.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1
