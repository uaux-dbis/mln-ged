# Extending GED to Multilayer and Multiplex Networks

Reference implementation and experimental data generation suite accompanying the paper **"Extending GED to Multilayered and Multiplex Networks"** (submitted to PVLDB; artifact availability package).

This repository provides implementations of Graph Edit Distance (GED) computation for Multilayer Networks (MLNs) and Multiplex Networks—including both the proposed native ILP formulation and flattening-based baselines—along with the synthetic and real-world dataset generation pipelines used in the experimental evaluation.

---

## Table of Contents

- [Overview & Paper-to-Code Mapping](#overview--paper-to-code-mapping)
- [Repository Structure](#repository-structure)
- [Requirements & Installation](#requirements--installation)
- [Quickstart](#quickstart)
- [Usage & Python API](#usage--python-api)
  - [1. `ILP-MLN` (Proposed Native MLN-GED)](#1-ilp-mln-proposed-native-mln-ged)
  - [2. `ILP-Flat` (Flattened MLN-GED via ILP)](#2-ilp-flat-flattened-mln-ged-via-ilp)
  - [3. `NX-Flat` (Flattened MLN-GED via NetworkX)](#3-nx-flat-flattened-mln-ged-via-networkx)
  - [4. `NX-Naive` (Simple Flattened Graph Baseline)](#4-nx-naive-simple-flattened-graph-baseline)
  - [Solver Limits, Timeouts & Global Configuration](#solver-limits-timeouts--global-configuration)
- [MLN Data Model & JSON Schema](#mln-data-model--json-schema)
- [Dataset Generation & Reproducibility](#dataset-generation--reproducibility)
  - [Synthetic Datasets & Edit Scenarios](#synthetic-datasets--edit-scenarios)
  - [Real-World Datasets](#real-world-datasets)
- [End-to-End Experiment Walkthroughs](#end-to-end-experiment-walkthroughs)
  - [1. Synthetic Dataset Experiment (Original vs. Edited Pairs)](#1-synthetic-dataset-experiment-original-vs-edited-pairs)
  - [2. Real-World Dataset Experiment (Human Diseasome Pairwise Evaluation)](#2-real-world-dataset-experiment-human-diseasome-pairwise-evaluation)
- [References](#references)
- [License](#license)

---

## Overview & Paper-to-Code Mapping

The experimental evaluation compares three approaches for computing MLN-GED—all returning both the exact GED cost and the edit operations transforming one network into another (for the flattened approaches, via a post-processing transformation step back to MLN edits)—plus a naive single-layer baseline for computational complexity comparison:

| Paper Method | Description | Module | Primary Entry Point |
| :--- | :--- | :--- | :--- |
| **`ILP-MLN`** | Proposed native ILP formulation for MLN-GED supporting `given`, `partial`, and `free` layer alignments, replicated/non-replicated nodes, and intra-/inter-layer edits. | `src/mln_ged.py` | `build_model(...)` + `solve_alignment(...)` (or `align_and_save(...)`) |
| **`ILP-Flat`** | Flattens each MLN into a composite single-layer graph (`flatten_mln`), solves GED via a Pyomo/HiGHS ILP, and lifts the solution back to MLN edits (`build_flattened_mapping`). | `src/mln_flatten_ged.py` | `calculate_flatten_ged_ilp(...)` |
| **`NX-Flat`** | Uses the same composite flattening (`flatten_mln`) and custom edit cost callbacks, solves GED using NetworkX (`nx.optimize_edit_paths`), and maps the edit path back to MLN edits. | `src/mln_flatten_ged.py` | `calculate_flatten_ged_networkx(...)` |
| **`NX-Naive`** | Complexity baseline (`simple_flatten`): treats every node replica as an independent node and merges intra-/inter-layer edges into ordinary edges, disregarding multilayer structure. | `src/mln_flatten_ged.py` | `calculate_baseline_ged_networkx(...)` |

> **Directed vs. Undirected Networks:** All experiments in the paper are conducted using directed edges. The `MLN` data model supports both `"directed"` and `"undirected"` settings per layer (`layer_direction`) and per layer coupling (`coupling_direction`); undirected edges can also be encoded via bidirectional directed edges when comparing heterogeneous edge types. `ILP-Flat` treats flattened edges as directed, `NX-Flat` and `NX-Naive` construct directed `nx.DiGraph` instances.

---

## Repository Structure

```text
Extending-GED-to-MLNs/
├── README.md
├── pyproject.toml
├── requirements.txt
├── running_example.py                                 # Minimal end-to-end example: non-node-aligned multilayer network (ILP-MLN, ILP-Flat, NX-Flat)
├── running_example_delete_insert_layer.py             # Minimal end-to-end example: multiplex network with layer deletion & insertion (ILP-MLN, ILP-Flat, NX-Flat)
├── src/
│   ├── mln_config.py                                  # Shared global defaults (seed, solver, time limit, guardrails, sample count)
│   ├── mln_ged.py                                     # MLN data model, JSON I/O, and ILP-MLN formulation (Pyomo/HiGHS)
│   └── mln_flatten_ged.py                             # Flattening, ILP-Flat, NX-Flat, and NX-Naive implementations
└── test/
    └── test_mln_ged.py
└── datageneration/
    ├── generate_random_mln_of_all_types.py            # Synthetic MLN/multiplex/hybrid graph generator
    ├── scenario_generator.py                          # Edit-scenario & layer-alignment pair generator for synthetic MLNs
    ├── generate_real_dataset_humandisease.py          # Human Diseasome multiplex reconstruction & sampling
    ├── generate_real_dataset_eu_air.py                # EU Airlines multiplex reconstruction & sampling
    ├── generate_imdb_dataset.py                       # IMDb-MLH heterogeneous MLN reconstruction & sampling
    └── convert_molecules.py                          # Mutagenicity GXL-to-MLN JSON converter
  
```

---

## Requirements & Installation

- **Python:** 3.10 or newer (uses built-in generic type annotations such as `list[str]` and `dict[str, str]`).
- **Core libraries:**
  - `pyomo` — ILP model formulation for `ILP-MLN` and `ILP-Flat`
  - `highspy` — Open-source HiGHS solver accessed through Pyomo's `appsi_highs` interface
  - `networkx` — Graph structures and `optimize_edit_paths` for `NX-Flat`, `NX-Naive`, and synthetic graph generation
  - `scipy` — Required by `networkx.optimize_edit_paths`

Create a virtual environment and install the package (and its dependencies) in editable mode:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

---

## Quickstart

Two standalone examples are included in the repository root to compare `ILP-MLN`, `ILP-Flat`, and `NX-Flat` under `layer_mode="given"`:

1. **Non-node-aligned multilayer network** (`running_example.py`): constructs two two-layer non-node-aligned MLNs (`G` and `G1`) with labeled nodes, intra-layer edges, and inter-layer edges.

```bash
python running_example.py
```

2. **Multiplex networks with layer deletion and insertion** (`running_example_delete_insert_layer.py`): constructs a two-layer (`friends`, `colleagues`) and a three-layer (`friends`, `colleagues`, `family`) node-aligned multiplex network and evaluates both layer deletion (`G1 -> G`) and layer insertion (`G -> G1`).

```bash
python running_example_delete_insert_layer.py
```

Each script validates the input networks and prints the computed alignment/edit mapping, total GED cost, and solving time for `ILP-MLN`, `ILP-Flat`, and `NX-Flat`.

---

## Usage & Python API

Once installed with `pip install -e .`, the core modules in `src/` (`mln_ged` and `mln_flatten_ged`) can be imported directly from any script or interactive session. (If you prefer not to install the package, you can alternatively run with `PYTHONPATH=src`.)

### 1. `ILP-MLN` (Proposed Native MLN-GED)

Defined in `src/mln_ged.py`:

```python
import pyomo.environ as pyo
from mln_ged import (
    load_mln,
    validate_combination,
    build_model,
    solve_alignment,
    align_and_save,
    generate_modelsize,
)

G1 = load_mln("path/to/network_a.json")
G2 = load_mln("path/to/network_b.json")

# Layer alignment mode: "given" (known), "partial" (partially known), or "free" (unknown)
layer_mode = "free"
validate_combination(G1, G2, layer_mode)

# Build the Pyomo ILP model (all cost weights default to 1.0)
model = build_model(
    G1,
    G2,
    layer_mode=layer_mode,
    node_sub_cost=1.0,
    node_del_cost=1.0,
    node_ins_cost=1.0,
    edge_sub_cost=1.0,
    edge_del_cost=1.0,
    edge_ins_cost=1.0,
    layer_del_cost=1.0,
    layer_ins_cost=1.0,
)

# Solve using HiGHS (default solver_name="appsi_highs", 300s time limit)
solution, solve_time = solve_alignment(model, solver_name="appsi_highs")
total_cost = pyo.value(model.objective)
```

**Key helper functions in `src/mln_ged.py`:**

- `load_mln(filepath) -> MLN`: Loads an MLN instance from a JSON file.
- `validate_combination(graph_a, graph_b, layer_mode)`: Validates both MLNs individually and checks compatibility for `"given"`, `"partial"`, or `"free"` layer alignment.
- `build_model(graph_a, graph_b, *, layer_mode="free", ...) -> pyo.ConcreteModel`: Formulates the ILP model with customizable substitution, deletion, and insertion costs for nodes, edges, and layers.
- `solve_alignment(model, solver_name="appsi_highs") -> tuple[dict, float]`: Solves the model and returns `(solution_dict, solve_time_sec)`. Returns `({}, 300)` if the time limit or model-size guardrail is triggered.
- `align_and_save(graph_a, graph_a_name, graph_b, graph_b_name, layer_mode="free", save_name="results_mln_ged/alignment_results.csv")`: End-to-end batch helper that builds, solves, and appends metrics/cost breakdowns to CSV (and logs timeouts to `*_maxTimeConstraint_reached.csv` and errors to `*_errors.csv`).
- `generate_modelsize(graph_a, graph_a_name, graph_b, graph_b_name, layer_mode) -> dict`: Builds the ILP without invoking the solver and returns graph statistics, variable counts, and constraint counts.

### 2. `ILP-Flat` (Flattened MLN-GED via ILP)

Defined in `src/mln_flatten_ged.py`:

```python
from mln_flatten_ged import calculate_flatten_ged_ilp

ged, solver_time, mapping_time, mapping = calculate_flatten_ged_ilp(
    G1,
    G2,
    node_sub_cost=1.0,
    node_del_cost=1.0,
    node_ins_cost=1.0,
    edge_sub_cost=1.0,
    edge_del_cost=1.0,
    edge_ins_cost=1.0,
    solver_name="appsi_highs",
    time_limit=300,
)
```

- Flattens both MLNs using `flatten_mln`, solves the resulting single-layer GED ILP with Pyomo/HiGHS, and converts the flattened edit operations back to MLN edits via `build_flattened_mapping`.
- Returns `(ged, solver_time, mapping_time, mapping)`. If the timeout or an optimality/size failure occurs, `ged` is `-1` and `mapping` is `{}`.

### 3. `NX-Flat` (Flattened MLN-GED via NetworkX)

Defined in `src/mln_flatten_ged.py`:

```python
from mln_flatten_ged import calculate_flatten_ged_networkx

ged, solver_time, mapping_time, mapping = calculate_flatten_ged_networkx(
    G1,
    G2,
    node_sub_cost=1.0,
    node_del_cost=1.0,
    node_ins_cost=1.0,
    edge_sub_cost=1.0,
    edge_del_cost=1.0,
    edge_ins_cost=1.0,
    time_limit=300,
)
```

- Applies `flatten_mln` and the same composite cost functions (`calculate_edit_costs`), computes GED via `nx.optimize_edit_paths`, and maps edits back to MLN space via `build_flattened_mapping`.
- Returns `(ged, solver_time, mapping_time, mapping)` (or `(-1, time_limit, 0, {})` on timeout).

### 4. `NX-Naive` (Simple Flattened Graph Baseline)

Defined in `src/mln_flatten_ged.py`:

```python
from mln_flatten_ged import calculate_baseline_ged_networkx

ged, solver_time, _, _ = calculate_baseline_ged_networkx(
    G1,
    G2,
    node_sub_cost=1.0,
    edge_sub_cost=1.0,
    time_limit=300,
)
```

- Uses `simple_flatten`, treating every `(layer, node_id)` pair as an independent vertex and every intra-/inter-layer edge as an ordinary directed edge, then runs `nx.optimize_edit_paths`.

### Solver Limits, Timeouts & Global Configuration

Shared defaults live in `src/mln_config.py` and are imported across both `src/` and `datageneration/`:

- **`RANDOM_SEED = 42`**: Default RNG seed used by all synthetic and real-world dataset generation scripts (can also be overridden per call via `seed=...`).
- **`TIME_LIMIT = 300`**: Default **300-second (5-minute)** solver time limit used by `solve_alignment`, `calculate_flatten_ged_ilp`, `calculate_flatten_ged_networkx`, and `calculate_baseline_ged_networkx` (overridable via `time_limit=...`).
- **`DEFAULT_SOLVER = "appsi_highs"`**: Default Pyomo solver backend for `ILP-MLN` and `ILP-Flat` (overridable via `solver_name=...`).
- **`MAX_ILP_VARS = 500_000` / `MAX_ILP_CONSTRAINTS = 1_000_000`**: Model-size guardrail in `solve_alignment` (`ILP-MLN`) that skips solving and returns `({}, time_limit)` on oversized instances (overridable via `max_vars=...` / `max_constraints=...`).
- **`SAMPLES_PER_BUDGET = 200`**: Default number of sampled instances per node budget for the real-world dataset scripts.
- **Layer alignment modes:**
  - `"given"`: Layers with matching IDs across both networks are aligned directly.
  - `"partial"`: At least one layer ID must overlap between the two networks; overlapping layers are fixed while remaining layers are aligned freely.
  - `"free"`: Layer correspondences are unknown and determined optimally by the ILP.

---

## MLN Data Model & JSON Schema

All scripts read and write MLNs in a uniform JSON schema corresponding directly to the `MLN` dataclass in `src/mln_ged.py`:

```json
{
  "layers": ["L1", "L2"],
  "nodes": [
    ["L1", "A", "Person"],
    ["L1", "B", "Person"],
    ["L2", "C", "Company"]
  ],
  "intra_edges": [
    ["L1", "A", "B", "knows"],
  ],
  "inter_edges": [
    ["L1", "A", "L2", "C", "works_at"],
  ],
  "layer_direction": {
    "L1": "directed",
    "L2": "directed"
  },
  "layer_labeled": {
    "L1": true,
    "L2": true
  },
  "coupling_direction": [
    [["L1", "L2"], "directed"]
  ],
  "coupling_labeled": [
    [["L1", "L2"], false]
  ]
}
```

**Field definitions & conventions:**

- `layers`: List of unique layer identifiers (`list[str]`).
- `nodes`: List of `[layer_id, node_id, node_label]` entries (`node_label` may be `null` for unlabeled networks).
  - **Replica convention:** A `node_id` appearing in more than one layer is treated as a *replicated node* (`preprocess_nodes` / `validate_replicas`); a `node_id` appearing in only one layer is treated as a *non-replicated (single) node*.
- `intra_edges`: List of `[layer_id, source_id, target_id, edge_label]`.
- `inter_edges`: List of `[source_layer, source_id, target_layer, target_id, edge_label]`.
- `layer_direction` / `layer_labeled`: Maps each `layer_id` to `"directed"` or `"undirected"`, and `true` or `false`.
- `coupling_direction` / `coupling_labeled`: Serialized in JSON as lists of `[[layer_a, layer_b], value]` pairs (converted to `dict[tuple[str, str], ...]` by `load_mln`).

---

## Dataset Generation & Reproducibility

All dataset generation and preprocessing scripts are located in `datageneration/`.

> **Configuration Note:** Global defaults (`RANDOM_SEED = 42`, `SAMPLES_PER_BUDGET = 200`) are imported from `src/mln_config.py`; dataset-specific paths and budgets are configured via top-level constants in each script (except `convert_molecules.py`, which takes the raw Mutagenicity directory as a positional argument). Run them from the repository root after `pip install -e .`.

### Synthetic Datasets & Edit Scenarios

Synthetic benchmark pairs are generated in two steps:

#### Step 1: Generate Original Synthetic MLNs

```bash
python datageneration/generate_random_mln_of_all_types.py
```

This script generates random graphs with independently sampled edge probabilities $p_{\mathrm{intra}} \sim U(0,1)$ and $p_{\mathrm{inter}} \sim U(0,1)$ across:

- **Network types** (saved under `data/original/<type>/`):
  - `multiplex_uncoupled`
  - `multiplex_relation_coupled`
  - `multilayer` (non-node-aligned multilayer networks)
  - `hybrid_uncoupled`
  - `hybrid_relation_coupled`
- **Default parameter grid** (defined at lines 805–808 of the script):
  - `n_layers_values = [2, 3, 5]`
  - `node_values = [10, 15, 25, 50]`
  - `labeled_values = [True, False]`
  - `n_graphs = 20` independent graphs per configuration

#### Step 2: Generate Edited Variants & Alignment Settings

```bash
python datageneration/scenario_generator.py
```

Reads every original graph from `data/original/<type>/`, applies predefined edit budgets, and writes three layer-alignment variants for each `(original, scenario)` pair:

- `data/edited_layeraligned/<type>/` — known layer alignment (`layer_mode="given"`)
- `data/edited_partially_layeraligned/<type>/` — partially known alignment (`layer_mode="partial"`, skipped automatically for 2-layer networks)
- `data/edited_free/<type>/` — unknown layer alignment (`layer_mode="free"`)

**Configured edit scenarios per network type:**

| Network Type | Edit Scenarios `(edit_type, budget)` |
| :--- | :--- |
| `multilayer` | `edge` (5, 10), `coupling` (5, 10), `node` (5, 10), `layer` (1, 2, 3), `mixed` (3, 5, 10, 20) |
| `hybrid` (`relation_coupled`) | `edge` (5, 10), `coupling` (5, 10), `node` (5, 10), `mixed` (3, 5, 10, 20) |
| `multiplex` (`relation_coupled`) | `edge` (3, 5, 10), `coupling` (3, 5, 10), `node` (5, 10), `mixed` (3, 5, 10, 20) |
| `multiplex` (`uncoupled`) | `edge` (3, 5, 10, 20), `node` (5, 10), `mixed` (3, 5, 10, 20) |

---

### Real-World Datasets

The raw real-world datasets are not redistributed in this repository and can be fetched from their original public sources (cited below)  manually.

Once downloaded, the corresponding scripts reconstruct and sample MLN JSON instances.

| Category | Dataset | Layers | Full Nodes | Sampled Nodes / Instance | Structure | Script |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| MLN | **IMDb-MLH** [Martirano et al., 2022] | 2 | 26,780 | 10, 15, 25, 50 | Sparse | `datageneration/generate_imdb_dataset.py` |
| MLN | **Mutagenicity** [Kazius et al., 2005] | up to 14 | — | Avg. 30.32 | - | `datageneration/convert_molecules.py` |
| Multiplex | **Human Diseasome** [Halu et al., 2019] | 2 | 779 | 10, 20, 30, 50 | Dense | `datageneration/generate_real_dataset_humandisease.py` |
| Multiplex | **EU Airlines** [Cardillo et al., 2013] | 37 | 417 | 10, 20, 30, 50 | Sparse | `datageneration/generate_real_dataset_eu_air.py` |

> **Pairwise Evaluation Protocol:** Following [Blumenthal et al., 2020] and the size-based binning protocol described in the paper, graphs are grouped into size-based node-budget bins, and GED is evaluated on up to 5,000 randomly selected MLN pairs per bin (or all available pairs if fewer than 5,000 exist).

#### 1. Human Diseasome (`generate_real_dataset_humandisease.py`)

- **Trusted source:** [manlius/MultiplexDiseasome](https://github.com/manlius/MultiplexDiseasome) (official repository for Halu et al., 2019, containing `DSG_network_from_OMIM.csv`).
- **Expected input:** `DSG_network_from_OMIM.csv` in the working directory (semicolon-delimited `;` CSV containing columns `disorder`, `symptom`, `gene_OMIM`, `gene_symb`; configured via `INPUT_FILE`).
- **Behavior:** Projects disease–gene and disease–symptom bipartite relations into an uncoupled 2-layer multiplex (`genotype`, `phenotype`) and samples connected node subsets (`NODE_BUDGETS = [5, 10, 15, 25]` per layer, yielding 10, 20, 30, 50 total node instances; `SAMPLES_PER_BUDGET = 200`, `RANDOM_SEED = 42`).
- **Output:** `real_mlns/original/multiplex_uncoupled_human_diseasome_connected/` plus `human_diseasome_disease_mapping.json`.
- **Invocation:**

  ```bash
  python datageneration/generate_real_dataset_humandisease.py
  ```

#### 2. EU Airlines (`generate_real_dataset_eu_air.py`)

- **Trusted sources:** [Manlio De Domenico — Datasets for Reproducibility (`EU-Air Transportation Multiplex`)](https://manliodedomenico.com/data.php) and [Netzschleuder (`eu_airlines`)](https://networks.skewed.de/net/eu_airlines).
- **Expected input:** `euair_edges.csv` in the working directory (comma-delimited CSV containing columns `source`, `target`, `weight`, `layer`; configured via `EDGE_CSV`).
- **Behavior:** Reconstructs the 37-layer European airport multiplex and samples connected airport subsets (`NODE_BUDGETS = [5, 10, 15, 25]`, `SAMPLES_PER_BUDGET = 200`, `RANDOM_SEED = 42`), retaining only layers with at least one induced intra-layer edge and samples with at least 2 active layers (active layers contain at least one edge).
- **Output:** `real_mlns/original/multiplex_uncoupled_euair_connected/`.
- **Invocation:**

  ```bash
  python datageneration/generate_real_dataset_eu_air.py
  ```

#### 3. IMDb-MLH (`generate_imdb_dataset.py`)

- **Trusted source:** [lorenzozangari/Co-MLHAN (`data/imdb_mlh`)](https://github.com/lorenzozangari/Co-MLHAN/tree/main/data/imdb_mlh) (official repository for Martirano et al., 2022).
- **Expected input:** Directory `Co-MLHAN/data/imdb_mlh/` containing `nodes.txt` (`<layer> <node_type> <node_id>`), `edges.txt` (`<layer> <edge_type> <source> <target>`), and inter-layer `*_across.txt` files (e.g., `MAM_across.txt`, `MDM_across.txt` with `<layer1> <layer2> <source> <target> <count>`; configured via `ROOT_DIR` / `DATA_DIR`).
- **Behavior:** Reconstructs the 2-layer heterogeneous temporal MLN (movies, actors, directors) and samples connected sub-MLNs with `NODE_BUDGETS = [10, 15, 25, 50]`, `SAMPLES_PER_BUDGET = 200`, `RANDOM_SEED = 42`.
- **Output:** `real_mlns/original/multilayer_imdb_mlh_connected/`.
- **Invocation:**

  ```bash
  python datageneration/generate_imdb_dataset.py
  ```

#### 4. Mutagenicity (`convert_molecules.py`)

- **Trusted source:** [dbblumenthal/gedlib (`data/datasets/Mutagenicity`)](https://github.com/dbblumenthal/gedlib/tree/master/data/datasets/Mutagenicity) (IAM Graph Database Mutagenicity `.gxl` collection bundled with GEDLIB).
- **Expected input:** A directory containing Mutagenicity `.gxl` files (`molecule_<id>.gxl`, with atom chemical labels stored in `<attr name="chem"><string>...</string></attr>`) together with `bin*` index files listing molecule IDs per size bin.
- **Behavior:** Transforms each molecular graph into an MLN by mapping each chemical element type to a separate layer; bonds between identical atom types become intra-layer edges, and bonds between different atom types become inter-layer edges.
- **Output:** `molecule_data/<bin_name>/molecule_<id>.json`.
- **Invocation:**

  ```bash
  python datageneration/convert_molecules.py mutagenicity_raw
  ```

---

## End-to-End Experiment Walkthroughs

The two walkthroughs below show how to go from dataset generation to batch GED evaluation (persisting `ILP-MLN` results to CSV via `align_and_save`, and comparing against `ILP-Flat` and `NX-Flat`). Both assume the environment is installed with `pip install -e .` and commands are run from the repository root.

### 1. Synthetic Dataset Experiment (Original vs. Edited Pairs)

#### Step 1: Generate original and edited MLNs

```bash
python datageneration/generate_random_mln_of_all_types.py
python datageneration/scenario_generator.py
```

> **Quick-test tip:** The full benchmark scripts generate 2,400 original graphs across all network types and sizes. To generate a tiny subset in a few seconds instead, call the generator functions directly in Python:
>
> ```python
> import sys
> sys.path.insert(0, "datageneration")
> from generate_random_mln_of_all_types import generate_dataset_multilayer
> from scenario_generator import generate_edited_dataset
> from mln_config import RANDOM_SEED
>
> generate_dataset_multilayer(
>     output_dir="data/original/multilayer",
>     n_graphs=2,
>     n_nodes=6,
>     n_layers=2,
>     labeled=True,
>     seed=RANDOM_SEED,
> )
> generate_edited_dataset(
>     input_dir="data/original/multilayer",
>     output_dir="data/edited_layeraligned/multilayer",
>     output_dir_part="data/edited_partially_layeraligned/multilayer",
>     output_dir_free="data/edited_free/multilayer",
>     network_type="multilayer",
>     coupling_mode="relation_coupled",
>     seed=RANDOM_SEED,
> )
> ```

#### Step 2: Evaluate a filtered subset of pairs and persist results

The snippet below evaluates the first 5 `multilayer` `(original, edited)` pairs under `"given"` layer alignment, saves detailed `ILP-MLN` metrics and cost breakdowns to `results_mln_ged/synthetic_multilayer_given.csv`, and prints a side-by-side comparison with `ILP-Flat` and `NX-Flat`:

```python
from pathlib import Path
from mln_ged import align_and_save, load_mln
from mln_flatten_ged import (
    calculate_flatten_ged_ilp,
    calculate_flatten_ged_networkx,
)

orig_dir = Path("data/original/multilayer")
edited_dir = Path("data/edited_layeraligned/multilayer")
csv_out = "results_mln_ged/synthetic_multilayer_given.csv"

# Match each edited scenario file back to its original graph
edited_files = sorted(edited_dir.glob("*_scenario_*_edge_5.json"))[:5]

for edited_path in edited_files:
    orig_stem = edited_path.stem.split("_scenario_")[0]
    orig_path = orig_dir / f"{orig_stem}.json"

    G_orig = load_mln(str(orig_path))
    G_edit = load_mln(str(edited_path))

    # 1. ILP-MLN (appends costs, timings, and breakdowns to CSV;
    #    timeouts/errors are logged to *_maxTimeConstraint_reached.csv / *_errors.csv)
    align_and_save(
        G_orig,
        orig_path.name,
        G_edit,
        edited_path.name,
        layer_mode="given",
        save_name=csv_out,
    )

    # 2. Flattened baselines (for side-by-side comparison)
    ged_ilpf, t_ilpf, _, _ = calculate_flatten_ged_ilp(G_orig, G_edit)
    ged_nxf, t_nxf, _, _ = calculate_flatten_ged_networkx(G_orig, G_edit)
    print(
        f"{edited_path.name}: "
        f"ILP-Flat={ged_ilpf:.1f} ({t_ilpf:.3f}s), "
        f"NX-Flat={ged_nxf:.1f} ({t_nxf:.3f}s)"
    )
```

*(To evaluate `"partial"` or `"free"` layer alignment instead, point `edited_dir` to `data/edited_partially_layeraligned/multilayer` or `data/edited_free/multilayer` and set `layer_mode="partial"` or `layer_mode="free"` in `align_and_save`.)*

---

### 2. Real-World Dataset Experiment (Human Diseasome Pairwise Evaluation)

#### Step 1: Download the raw CSV and sample connected multiplexes

1. Download `DSG_network_from_OMIM.csv` from [manlius/MultiplexDiseasome](https://github.com/manlius/MultiplexDiseasome) into the repository root.
2. Reconstruct the 2-layer multiplex and sample connected sub-MLNs (seeded via `RANDOM_SEED` and `SAMPLES_PER_BUDGET` from `src/mln_config.py`):

```bash
python datageneration/generate_real_dataset_humandisease.py
```

This writes sampled JSON files under `real_mlns/original/multiplex_uncoupled_human_diseasome_connected/` grouped by node budget (`nodebudget_5`, `nodebudget_10`, `nodebudget_15`, `nodebudget_25`).

#### Step 2: Run pairwise GED evaluation within a size bin

Following the paper's pairwise evaluation protocol, sample pairs within a node-budget bin (e.g., `nodebudget_5`, i.e., 10 total node instances across the 2 layers), log `ILP-MLN` results to CSV, and compare with `ILP-Flat` and `NX-Flat`:

```python
import random
from itertools import combinations
from pathlib import Path
from mln_config import RANDOM_SEED
from mln_ged import align_and_save, load_mln
from mln_flatten_ged import (
    calculate_flatten_ged_ilp,
    calculate_flatten_ged_networkx,
)

dataset_dir = Path(
    "real_mlns/original/multiplex_uncoupled_human_diseasome_connected"
)
bin_files = sorted(dataset_dir.glob("*_nodebudget_5_sample_*.json"))

# Deterministically select a small batch of pairs (paper uses up to 5,000 per bin)
rng = random.Random(RANDOM_SEED)
all_pairs = list(combinations(bin_files, 2))
eval_pairs = rng.sample(all_pairs, k=min(10, len(all_pairs)))

csv_out = "results_mln_ged/human_diseasome_bin5_given.csv"

for path_a, path_b in eval_pairs:
    G_a = load_mln(str(path_a))
    G_b = load_mln(str(path_b))

    # 1. ILP-MLN (persisted to CSV)
    align_and_save(
        G_a,
        path_a.name,
        G_b,
        path_b.name,
        layer_mode="given",
        save_name=csv_out,
    )

    # 2. Flattened baselines
    ged_ilpf, t_ilpf, _, _ = calculate_flatten_ged_ilp(G_a, G_b)
    ged_nxf, t_nxf, _, _ = calculate_flatten_ged_networkx(G_a, G_b)
    print(
        f"{path_a.name} vs {path_b.name}: "
        f"ILP-Flat={ged_ilpf:.1f} ({t_ilpf:.3f}s), "
        f"NX-Flat={ged_nxf:.1f} ({t_nxf:.3f}s)"
    )
```

---

## References

If you use this code or the datasets in your research, please cite the accompanying paper (citation details to be updated upon publication) as well as the underlying software and dataset sources:

- **Pyomo:** W. E. Hart, J.-P. Watson, and D. L. Woodruff, *"Pyomo: modeling and solving mathematical programs in Python,"* Mathematical Programming Computation, 2011.
- **HiGHS:** Q. Huangfu and J. A. J. Hall, *"Parallelizing the dual revised simplex method,"* Mathematical Programming Computation, 2018.
- **NetworkX:** A. Hagberg, P. Swart, and D. S. Chult, *"Exploring network structure, dynamics, and function using NetworkX,"* SciPy, 2008.
- **Human Diseasome:** A. Halu et al., *"The multiplex network of human diseases,"* npj Systems Biology and Applications, 2019.
- **EU Airlines:** A. Cardillo et al., *"Emergence of network features from multiplexity,"* Scientific Reports, 2013.
- **IMDb-MLH:** R. Martirano et al., *"Co-MLHAN: Co-training on Multilayer Heterogeneous Attributed Networks,"* 2022.
- **Mutagenicity:** J. Kazius, R. McGuire, and R. Bursi, *"Derivation and validation of toxicophores for mutagenicity prediction,"* Journal of Medicinal Chemistry, 2005.
- **GED Benchmarking / Size Binning:** D. B. Blumenthal et al., *"Comparing heuristics for graph edit distance computation,"* The VLDB Journal, 2020.

---

## License

This project is licensed under the **MIT License**.
