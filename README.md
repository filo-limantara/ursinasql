URSINASQL
===============================================================================
readme template version: 1.0.0

![UrsinaSQL](assets/ursinasql_banner.png)

ABSTRACT: 
URSINASQL (Unified Relational System for Intelligent Neuro-symbolic Analytics and Semantic Query Language) is an Ahead-Of-Time (AOT) declarative deep learning compiler and domain-specific language (NeSy Type 5 architecture). Engineered to resolve the "Knives vs. Scissors" crisis in autonomous neural code generation, UrsinaSQL replaces unconstrained, infinite-branching imperative Python (`torch.nn`) with a closed, loop-free, typed $LL(1)$ Earley relational grammar. Built on a decoupled 3-Plane Micro-Kernel Architecture (zero-Torch `ursinas_core` Control Plane, pluggable `ITensorBackendEngine` Execution Plane, and zero-copy Apache Arrow DLPack `IStorageBackend` Storage Plane with ambient thread-local `UrsinasContext`), relational queries (SELECT, JOIN, WHERE, GROUP BY, bounded CTEs, and differentiable `search()` hybrid retrieval UDTFs) are lowered via Kahn topological DAG ordering into an immutable Static Single Assignment (SSA) Tensor Intermediate Representation (`ursina_torch`) and compiled via TorchInductor into optimized C++/CUDA Triton execution kernels. By introducing Differentiable Data Independence (DDI), UrsinaSQL decouples logical query semantics from numerical physical representations, automatically conditioning the empirical sample Hessian to $\text{diag}(\hat{H}) = \mathbf{1}$ and preventing gradient explosion across skewed tabular distributions. UrsinaSQL integrates an AST-level 5-Point Dynamic Anti-Cheat Auditor, native axiomatic Aumann-Shapley XAI attribution (`explain_predict`), glassbox Multivariate Monotonic Feature Transforms (MMFT), and powers TabSurv-60, an audited 720-trial multi-model benchmark where compiler guardrails double first-shot resolution (+30.00% macro Pass@1), slash token consumption by 2.78x, prevent all 17/180 catastrophic regression collapses (0/180 under Boundary Dual-Manifold Conditioning), and achieve exact zero-cost execution parity with hand-crafted PyTorch on GPU hardware.

-------------------------------------------------------------------------------
TABLE OF CONTENTS
1. Prerequisites & Environment Auditing
2. Quick Start / Usage
3. Architectural Blueprint
4. Ubiquitous Language
5. System Guardrails
-------------------------------------------------------------------------------

### 1. Prerequisites & Environment Auditing

This environment operates under strict deterministic constraints. 
A `requirements.txt` file is provided in the root directory. This file is 
intended strictly for dependency checking and environment auditing. Do not rely 
on automated installations (e.g., blind `pip install -r requirements.txt`). 
Developers must manually validate their local environment against this ledger 
to ensure absolute stability and prevent version hallucinations.

Dependencies Ledger:
* python >= 3.9.0 (Standard execution and test runner)
* torch >= 2.0.0 (Differentiable tensor operations, autograd, and TorchInductor AOT)
* lark >= 1.1.5 (Earley grammar parser for closed LL(1) relational queries)
* sqlglot >= 18.0.0 (SQL AST parsing, dialect validation, and relational transpilation)
* numpy >= 1.24.0 (Zero-copy memory mapping, dense BLAS operations)
* pandas >= 1.5.0 (Tabular data ingestion, schema extraction, and dataframes)
* pyarrow >= 12.0.0 (Zero-copy RecordBatch wrapping via DLPack protocol)
* scikit-learn >= 1.2.0 (MiniBatchKMeans clustering, evaluation metrics ROC-AUC / R2)
* jinja2 >= 3.1.0 (Deterministic LaTeX paper synthesis and codegen templating)
* xxhash >= 3.0.0 (High-throughput 64-bit lexical token hashing)
* pytest >= 7.0.0 (Deterministic compiler and regression test suite)
* properdocs (Documentation compilation and static site serving)
* MiKTeX (pdflatex, bibtex for compiling empirical paper deliverables)

Environment Separation Notice:
* Standard CPU/GPU compiler verification runs under Python 3.9 (e.g., Anaconda base).
* Native Triton C++ / CUDA 12 compilation requires Python 3.11 with dedicated CUDA runtime. A graceful mock fallback is active in `tests/conftest.py` when running under standard Python 3.9.

### 2. Quick Start / Usage

To verify your local build is functioning correctly and successfully executing 
the core matrix, initiate the environment via the terminal:

```bash
# Run the core compiler and engine regression test suite
pytest tests/ -v
```

#### 2.1 Declarative Relational Deep Learning Compilation (DB-API 2.0)

Compile a declarative relational query into an optimized, differentiable PyTorch `nn.Module` via the standard PEP 249 DB-API interface:

```python
import torch
import pandas as pd
import ursinas_dbapi as db

# 1. Define synthetic relational data
df = pd.DataFrame({
    "age": [25.0, 45.0, 35.0, 50.0],
    "income": [50000.0, 120000.0, 75000.0, 110000.0]
})
df_target = pd.DataFrame({
    "target": [0.0, 1.0, 0.0, 1.0]
})

# 2. Connect via PEP 249 compliant DB-API 2.0 interface
conn = db.connect(":memory:")
conn.register("df", df)
conn.register("df_target", df_target)

# 3. Write a declarative UrsinaSQL query with embedded neural parameters
query = """
config { model_mode = 'train', optimizer = 'adam', optimizer_args = {"lr":0.05}, epochs = 10, use_fabric=False, loss_id = 'loss_calc' }
with parameters p as (
    Optimized Tensor(2, 4) w1,
    Optimized Tensor(4) b1,
    Optimized Tensor(4, 1) w2,
    Optimized Tensor(1) b2
),
layer1 as ( select relu(matmul([x.age, x.income], p.w1) + b1) as h1 from df x ),
forward as ( select matmul(h1, p.w2) + b2 as logits from layer1 ),
loss_calc as ( select binary_cross_entropy_with_logits(forward.logits, df_target.target) as loss_calc from forward )
select * from forward
"""

# 4. Compile declarative AST via AOT lowering pipeline (set skip_lark=True in production serving)
cur = conn.cursor()
model = cur.execute(query, skip_lark=False).get_dataframe()

# 5. Execute forward pass with Triton / TorchInductor AOT acceleration
opt_model = torch.compile(model)
logits, loss = opt_model(None)
print("Forward Pass Logits:\n", logits)
print("Loss:\n", loss)
```

#### 2.2 Differentiable Information Retrieval via `search()` UDTF (Plan 31)

Query the integrated lock-free neural vector and lexical BM25 sidecars directly inside relational SQL queries:

```sql
SELECT 
    doc_id, 
    score, 
    content
FROM search(
    query_vector, 
    'kb_articles', 
    top_k=5, 
    mode='hybrid', 
    alpha=0.5
)
WHERE score > 0.70
ORDER BY score DESC;
```

Scores are computed via convex score fusion ($S_{\text{hybrid}} = \alpha \hat{S}_{\text{dense}} + (1-\alpha) \hat{S}_{\text{BM25}}$), maintaining an unbroken autograd closure back into query routing and downstream prediction heads.

#### 2.3 Empirical Research & LaTeX Paper Synthesis

Re-render and compile the full 4-paper publication suite (English & Indonesian editions):

```bash
# English Papers (main21.pdf through main24.pdf)
compile.bat

# Sovereign Indonesian Papers (main21_ind.pdf through main24_ind.pdf)
compile_ind.bat
```

#### 2.4 Documentation Generation & Serving

To build and serve the project documentation via `properdocs`:

```bash
# Build static documentation pages
python -m properdocs build

# Serve live documentation locally on port 9090
python -m properdocs serve -a 127.0.0.1:9090
```

Expected Output (Terminal):
    [properdocs] Serving site at http://127.0.0.1:9090
    [properdocs] Press Ctrl+C to stop.

#### 2.5 Explainable AI (XAI) & Monotonic Glassbox Inference

Extract axiomatic feature attributions via Aumann-Shapley path integrals (`explain_predict`, the default blackbox explanation engine) or construct inherently interpretable glassbox layers via `MonotonicTensor`:

```python
import torch
import torch.nn as nn
from ursinasql import explain_predict
from ursina_torch import MonotonicTensor

# 1. Axiomatic Attribution on Compiled Relational Model
class SimpleClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4, 2)
    def forward(self, x):
        return self.fc(x)

model = SimpleClassifier()
x_input = torch.tensor([[1.2, -0.5, 3.1, 0.8]])
# Default blackbox explanation via 50-step Gauss-Legendre quadrature
attr = explain_predict(model, x_input, target_class=1, steps=50)
print("Aumann-Shapley Feature Attributions:\n", attr)

# 2. Inherently Interpretable Monotonic Feature Transform (MMFT)
# Guarantees dy_j / dx_i >= 0 by integrating softplus spline derivatives
mmft = MonotonicTensor(in_features=4, out_features=1, num_basis=8)
monotonic_out = mmft(x_input)
print("Monotonic Prediction:\n", monotonic_out)
```

#### 2.6 Release v0.1.1 PyPI Install, Offline Wheel Bundle, Documentation & Preprints

Install directly via PyPI:

```bash
pip install ursinasql==0.1.1
```

Or install the self-contained 6-wheel `v0.1.1` offline bundle from [GitHub Releases v0.1.1](https://github.com/filo-limantara/ursinasql/releases/tag/v0.1.1) and verify cryptographic integrity first:

```bash
# 1. Verify wheel checksums against the release SHA256SUMS.txt ledger
sha256sum -c SHA256SUMS.txt

# 2. Install all 6 cleanroom wheels (offline-ready dependency closure)
pip install --no-deps \
  solidthon-0.1.0-py3-none-any.whl \
  solidtm-0.1.0-py3-none-any.whl \
  ursinas_core-0.1.1-py3-none-any.whl \
  ursina_torch-0.1.1-py3-none-any.whl \
  ursirag-0.2.0-py3-none-any.whl \
  ursinasql-0.1.1-py3-none-any.whl
```

* **Documentation (Dual-Mode):** [User Reference](https://ursinasql-docs.pages.dev/) | [LLM Compact Context (`llms.txt`)](https://ursinasql-docs.pages.dev/llms.txt) | [Full Language Manual (`llms-full.txt`)](https://ursinasql-docs.pages.dev/llms-full.txt)
* **Interactive Colab Suite (6 Self-Contained Zero-Key Notebooks):**

| Track | Notebook | Colab Launch |
|---|---|---|
| 00 · Spearhead (60s End-to-End) | `notebooks/00_ursinasql_spearhead.ipynb` | [Open in Colab](https://colab.research.google.com/github/filo-limantara/ursinasql/blob/main/notebooks/00_ursinasql_spearhead.ipynb) |
| 01 · Differentiable SQL & Autograd | `notebooks/01_differentiable_sql_and_autograd.ipynb` | [Open in Colab](https://colab.research.google.com/github/filo-limantara/ursinasql/blob/main/notebooks/01_differentiable_sql_and_autograd.ipynb) |
| 02 · Multi-Family ML & Systems Speed | `notebooks/02_ml_180_models_and_systems_speed.ipynb` | [Open in Colab](https://colab.research.google.com/github/filo-limantara/ursinasql/blob/main/notebooks/02_ml_180_models_and_systems_speed.ipynb) |
| 03 · FOL, Bounded HOL & Fuzzy Logic | `notebooks/03_fol_hol_and_fuzzy_logic.ipynb` | [Open in Colab](https://colab.research.google.com/github/filo-limantara/ursinasql/blob/main/notebooks/03_fol_hol_and_fuzzy_logic.ipynb) |
| 04 · UrsiRAG & Live Feedback | `notebooks/04_ursirag_and_live_feedback.ipynb` | [Open in Colab](https://colab.research.google.com/github/filo-limantara/ursinasql/blob/main/notebooks/04_ursirag_and_live_feedback.ipynb) |
| 05 · DuckDB 2.0.1 60-Query Parity & Latency *(60/60 exact parity · 38/60 warm GPU wins on Colab T4)* | `notebooks/05_duckdb_60q_parity_and_latency.ipynb` | [Open in Colab](https://colab.research.google.com/github/filo-limantara/ursinasql/blob/main/notebooks/05_duckdb_60q_parity_and_latency.ipynb) |

* **Zenodo Preprints & Replication Bundle:**

| Artifact | Zenodo DOI |
|---|---|
| Paper 1 — Knives vs. Scissors | [10.5281/zenodo.25319924](https://doi.org/10.5281/zenodo.25319924) |
| Paper 2 — Differentiable Data Independence | [10.5281/zenodo.25319928](https://doi.org/10.5281/zenodo.25319928) |
| Paper 3 — SSA Relational Compiler | [10.5281/zenodo.25319936](https://doi.org/10.5281/zenodo.25319936) |
| Paper 4 — TabSurv-60 Benchmark | [10.5281/zenodo.25319940](https://doi.org/10.5281/zenodo.25319940) |
| Replication & Audit Bundle | [10.5281/zenodo.25319944](https://doi.org/10.5281/zenodo.25319944) |

### 3. Architectural Blueprint

The ecosystem operates on a decoupled **3-Plane Micro-Kernel Architecture** (Plan 32) governed by strict dependency inversion:

```mermaid
flowchart TD
    subgraph CP ["CONTROL PLANE (ursinas_core)"]
        direction TB
        CP1["Closed LL(1) Lark Earley Relational Grammar<br/>(ursinasql.lark)"]
        CP2["Zero-PyTorch Core: Pure AST Parsing & Schema Validation"]
        CP3["Kahn Topological DAG Sort & Static Single Assignment (SSA IR)"]
        CP4["Static Shape Inference & Compile-Time EBNF Diagnostics"]
        CP1 --> CP2 --> CP3 --> CP4
    end

    CP -->|"SSA IR Protocol (DF / IRNode)"| EP

    subgraph EP ["EXECUTION ENGINE PLANE (ITensorBackendEngine)"]
        direction TB
        EP1["TorchEngine: Intermediate ursina_torch Module Codegen"]
        EP2["Numerical Invariant Preconditioning: DDI Hessian diag(H) = 1"]
        EP3["Normalizers: Barron Margin Softmax, 1.5-entmax, ElasticEntmax"]
        EP4["Hardware Lowering: TorchInductor AOT Kernel Fusion & Triton JIT"]
        EP5["NumpyEngine: Lightweight CPU Fallback for Headless Sandboxes"]
        EP1 --> EP2 --> EP3 --> EP4
        EP1 -.-> EP5
    end

    EP -->|"DLPack Zero-Copy Protocol (torch.from_dlpack)"| SP

    subgraph SP ["STORAGE PLANE (IStorageBackend)"]
        direction TB
        SP1["ArrowStorageBackend: Apache Arrow RecordBatch Column Wrapping"]
        SP2["DuckDBBackend / ParquetBackend: Analytical Columnar Lakehouse Scans"]
        SP3["Thread-Local Ambient IoC Context Management (UrsinasContext)"]
        SP1 --- SP2 --- SP3
    end

    SP -->|"Verification Invariants"| VB
    SP -->|"Differentiable UDTF"| DR

    subgraph VB ["VERIFICATION & BENCHMARKING"]
        direction TB
        VB1["5-Point AST Dynamic Anti-Cheat Auditor"]
        VB2["TabSurv-60 Empirical Benchmark Suite"]
        VB3["Kaplan-Meier Survival Analysis & Stratified Cox Hazards"]
        VB1 --- VB2 --- VB3
    end

    subgraph DR ["DIFFERENTIABLE RETRIEVAL (PLAN 31)"]
        direction TB
        DR1["Table-Valued Function: search() UDTF"]
        DR2["Dense BLAS Vector Index + Lexical BM25 Sidecar Engine"]
        DR3["Convex Score Fusion with Unbroken Autograd Closure"]
        DR1 --- DR2 --- DR3
    end
```

<details>
<summary><b>ASCII Architectural Blueprint (Monospace Text View)</b></summary>

```text
+-----------------------------------------------------------------------------+
|                     CONTROL PLANE (ursinas_core)                            |
|  - Closed LL(1) Lark Earley Relational Grammar (ursinasql.lark)             |
|  - Zero PyTorch Dependency: Pure AST Parsing, Schema Validation             |
|  - Kahn Topological DAG Dependency Sort & Static Single Assignment (SSA IR) |
|  - Static Shape Inference & Compile-Time EBNF Error Interception            |
+-----------------------------------------------------------------------------+
                                       |
                 SSA IR Protocol (DF / IRNode)
                                       v
+-----------------------------------------------------------------------------+
|               EXECUTION ENGINE PLANE (ITensorBackendEngine)                 |
|  - TorchEngine: Intermediate ursina_torch Module Codegen                    |
|  - Numerical Invariant Preconditioning (DDI Hessian diag(H) = 1)            |
|  - Normalizers: Barron Logit-Margin Softmax/CE, 1.5-entmax, ElasticEntmax   |
|  - Hardware Lowering: TorchInductor AOT Kernel Fusion & Triton Lowering     |
|  - NumpyEngine: Lightweight CPU fallback for headless sandbox tests         |
+-----------------------------------------------------------------------------+
                                       |
          DLPack Zero-Copy Ingestion (torch.from_dlpack)
                                       v
+-----------------------------------------------------------------------------+
|                      STORAGE PLANE (IStorageBackend)                        |
|  - ArrowStorageBackend: Native Apache Arrow RecordBatch Column Wrapping     |
|  - DuckDBBackend / ParquetBackend: Analytical Columnar Lakehouse Scans      |
|  - Thread-Local Ambient IoC Context Management (UrsinasContext)             |
+-----------------------------------------------------------------------------+
                                       |
                   +-------------------+-------------------+
                   |                                       |
                   v                                       v
+-------------------------------------+ +-------------------------------------+
|    VERIFICATION & BENCHMARKING      | |   DIFFERENTIABLE RETRIEVAL (PLAN 31)|
|  - 5-Point AST Dynamic Auditor      | |  - Table-Valued search() UDTF       |
|  - TabSurv-60 Empirical Metrology   | |  - Dense BLAS + Lexical BM25 Sidecar|
|  - Kaplan-Meier / Cox Regression    | |  - Autograd Closure to Downstream   |
+-------------------------------------+ +-------------------------------------+
```
</details>


### 4. Ubiquitous Language

To prevent cognitive and programmatic collisions, the following vocabulary is 
strictly enforced within this domain:

* 3-Plane Micro-Kernel Architecture: The structural separation of the database compiler into a zero-Torch Control Plane (`ursinas_core`), a pluggable Execution Engine Plane (`ITensorBackendEngine`), and an abstract Storage Plane (`IStorageBackend`) coordinated via thread-local ambient `UrsinasContext`.
* Differentiable Data Independence (DDI): An algebraic compiler guarantee extending Codd's physical data independence to continuous optimization. The compiler automatically preconditions feature transformations to normalize the sample Hessian diagonal ($\text{diag}(\hat{H}) = \mathbf{1}$), preventing gradient explosion.
* Static Single Assignment (SSA) Tensor IR: A compiler intermediate representation where each intermediate tensor variable is assigned exactly once following Kahn topological ordering, ensuring deterministic dependency tracking and eliminating mutable runtime aliasing.
* Zero-Cost Abstraction Principle: Stroustrup's criterion ("What you don't use, you don't pay for. And what you do use, you couldn't hand code any better") demonstrated by UrsinaSQL matching or outperforming hand-written PyTorch on GPU hardware without interpretive overhead.
* Turing Trap: An emergent vulnerability in autonomous code generation where unconstrained models write imperative Python with dynamic reflection (e.g., `np.unique(y)`) to swallow corrupted labels and mask failures, producing false benchmark successes.
* Reasoning Starvation: An evaluation failure mode where test-time compute models exhaust their allocated token budgets during multi-turn reflection before emitting complete, executable code.
* Anti-Cheat Dynamic Auditor: An AST-level verification engine that inspects computational graphs, enforcing non-zero parameter mutations ($\Delta W \neq 0$), backward gradient propagation ($\nabla_W \mathcal{L} \neq 0$), and strict prohibition of direct target leakage.
* Inverted Dependency Isolation: The strict architectural boundary mandating that the retrieval subsystem (`ursirag`) has zero knowledge of and cannot import `ursinasql` or `ursina_torch`.
* Aumann-Shapley Attribution: An axiomatic, path-integral formulation of Shapley values for continuous, differentiable relational models that satisfies efficiency, monotonicity, dummy player, and affine linearity without Monte Carlo exponential sampling overhead.
* Multivariate Monotonic Feature Transform (MMFT): An inherently interpretable Generalized Additive Model (GAM) tensor layer (`MonotonicTensor`) where univariate curves are guaranteed non-decreasing via softplus spline derivatives ($f'_{j, i}(x_i) > 0$), providing glassbox transparency and verifiable evidence aggregation.

### 5. System Guardrails

This project structurally forbids workflow drift by enforcing the following 
constraints:

1. Micro-Kernel Dependency Inversion: `ursinas_core` (the Control Plane) must remain strictly decoupled with zero PyTorch dependencies. No PyTorch imports are permitted in the control plane.
2. Inverted Dependency Rule: `ursirag` must remain an isolated subsystem. It is strictly forbidden from importing `ursinasql`, `ursina_torch`, or compiler internals.
3. Bounded Recurrence Constraint: Arbitrary imperative recursion or infinite while-loops are structurally rejected at the grammar level (defending against Rice's Theorem). Recurrent layers must use bounded Common Table Expressions (CTEs).
4. Numerical Invariant Preconditioning: All continuous relational columns must pass through DDI variance normalization before dense matrix multiplication.
5. Single Source of Truth (SSOT) Metrology: No magic numbers in research reports or LaTeX papers. All empirical metrics must be compiled directly from raw evaluation JSON logs via deterministic scripts (`generate_reports.py` and `calculate_paper_data.py`).
6. Monotonic Evidence Aggregation Invariant: Multi-channel evidence aggregators (`MonotonicAggregator`) must constrain combination weights to non-negative domains ($|W_{c, i}| \ge 0$), preventing inverted directional influence on class decision logits.