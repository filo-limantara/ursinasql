# UrsinaSQL 3-Plane Micro-Kernel Architecture Specification

> **Specification Version:** `0.9.0-core`  
> **Effective Date:** October 2026  
> **Authoritative Baseline:** Plan 31 (Differentiable Information Retrieval), Plan 32 (3-Plane Micro-Kernel Architecture), Papers 21–24 Empirical Benchmarks

---

## 1. System Vision & Foundational Tenets

UrsinaSQL is an end-to-end differentiable neuro-symbolic query execution system. It bridges declarative relational algebra (extended ANSI SQL) and continuous deep learning execution by compiling queries directly into Static Single Assignment (SSA) intermediate representations, PyTorch `nn.Module` forward passes, and hardware-accelerated OpenAI Triton / TorchInductor GPU kernels.

```
       Declarative SQL Specification (Extended ANSI + Neural UDTFs)
                                     │
                                     ▼
                5-Stage Lowering & Anti-Cheat Pipeline
                                     │
                                     ▼
           Static Single Assignment (SSA) Intermediate Representation
                                     │
                                     ▼
                  PyTorch nn.Module Dynamic Forward Codegen
                                     │
                                     ▼
             Hardware Acceleration (TorchInductor / OpenAI Triton)
```

### Core Architecture Tenets

1. **Differentiable Data Independence (DDI):** Physical execution strategy (sparse vs. dense tensors, Inductor kernel fusions, zero-copy DLPack memory transfers) is decoupled from declarative query logic.
2. **3-Plane Micro-Kernel Separation of Concerns (Plan 32):** The system strictly enforces the Dependency Inversion Principle (DIP). Core interfaces and domain contracts reside in `ursinas_core`, with zero dependencies on concrete execution frameworks or storage drivers.
3. **5-Point Anti-Cheat Security Auditor (SEC-5):** Every generated code string and AST undergoes mandatory static auditing before execution, strictly forbidding arbitrary code execution, dynamic imports, unwhitelisted builtins, and tensor memory escapes.
4. **Zero-Copy Memory Interoperability:** Memory bridges between tabular stores (Arrow/Parquet) and deep learning tensors (PyTorch/Triton) operate via zero-copy Apache Arrow buffers and the DLPack (`__dlpack__`) protocol.
5. **Deterministic & Non-Collapsing Recursion:** Execution trees and nested subqueries are structurally bounded, guaranteeing mathematical convergence without AST collapse or recursion overflows.

---

## 2. The 3-Plane Micro-Kernel Architecture (Plan 32)

UrsinaSQL organizes responsibilities into three decoupled, acyclic planes:

```
┌────────────────────────────────────────────────────────────────────────┐
│                        PLANE 1: INTERFACE & QUERY                      │
│                                                                        │
│   • PEP 249 DB-API 2.0 (ursinas_dbapi, ursinasql)                     │
│   • Extended Grammar Dialect (ursinasqlv2.py)                          │
│   • Dual-Engine Parsing: SQLGlot AST + Lark Earley Parser (AOT)        │
│   • Fast-Path Dispatcher (skip_lark=True)                              │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │ Extended AST
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│                   PLANE 2: EXECUTION & TRANSFORMATION                  │
│                                                                        │
│   • Session Context & Kernel Orchestration (UrsinasContext)            │
│   • 5-Point Static Security Auditor (SEC-5 AST Verification)           │
│   • SSA Intermediate Representation Graph (CTX, IRNode, DF)            │
│   • Dynamic nn.Module Codegen & Parameter Binding                      │
│   • JIT Compilation & Kernel Lowering (TorchInductor, Triton)          │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │ Abstract Protocols (DIP)
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│               PLANE 3: STORAGE & ACCELERATION ENGINE                   │
│                                                                        │
│   • Domain Contracts & Protocols (protocols.py, interfaces.py)         │
│   • Abstract Tensor Engine Protocol (ITensorBackendEngine)             │
│   • Abstract Storage Engine Protocol (IStorageBackend, Catalog)        │
│   • Plan 31 Search Engine: search() UDTF (Dense + BM25 Fusion)         │
│   • Zero-Copy Memory Buffers (Apache Arrow IPC, DLPack, VFS)           │
└────────────────────────────────────────────────────────────────────────┘
```

### Plane 1: Interface & Query Plane
- **`ursinas_dbapi` & `ursinasql`:** Full implementation of Python Database API Specification v2.0 (PEP 249). Exposes `connect()`, `UrsinasConnection`, `UrsinasCursor`, and `fetchdf()`.
- **`ursina_sql.ursinasqlv2`:** SQLGlot dialect extensions adding first-class syntax for deep learning:
  - `CONFIG(epochs=..., lr=..., optimizer=..., classtype=...)`
  - `WITH PARAMETERS p(w1 = Tensor(4, 8), b1 = Tensor(8))`
  - `OPTIMIZED TABLE t(...)`
  - `MATMUL(a, b)`
  - `DOT JOIN t ON (...) MATCH (...)`
  - `search(query_text, table_name, top_k, alpha)`
- **`ursina_sql.ursinasql.lark`:** High-precision Lark grammar providing formal validation and Earley parsing for extended neuro-symbolic grammar.
- **Fast-Path AST Execution:** Allows bypassing the grammar validation stage (`skip_lark=True`) to achieve sub-millisecond query lowering.

### Plane 2: Execution & Transformation Plane
- **`UrsinasContext`:** Central orchestrator holding active database sessions, tensor registries, and compilation caches.
- **`ursina_sql.transpiler.SQLGlotPPTranspiler`:** Walks the extended SQLGlot AST and emits symbolic Python intermediate code.
- **`ursina_torch.ssa`:** Constructs the Static Single Assignment (SSA) intermediate representation:
  - `CTX`: Symbol table and operations log managing the dependency DAG.
  - `IRNode`: Quadruple representation `{target_id, op_type, func_name, inputs, params}`.
  - `DF`: Differentiable symbolic dataframe holding column metadata and shape tracking.
- **Dynamic `nn.Module` Codegen:** Compiles the SSA graph into an executable PyTorch `nn.Module` subclass with typed parameters (`nn.Parameter`), forward methods, and loss functions.
- **TorchInductor & Triton Integration:** Passes generated modules into `torch.compile(mode="reduce-overhead")`, generating fused C/PTX Triton GPU kernels.

### Plane 3: Storage & Acceleration Engine Plane
- **`src/ursinas_core/protocols.py`:** Formal runtime-checkable Python `Protocol` contracts enforcing Dependency Inversion:
  - `ITensorBackendEngine`: Abstract tensor IR execution and parameter management.
  - `IStorageBackend`: Abstract table persistence, column projection, and WAL transactions.
  - `IRelationDataFrame`: Abstract protocol for tabular data with `.to_tensor()` and `.to_pandas()`.
  - `INormalizer`: Continuous probability normalizers (`softmax`, `sparsemax`, `entmax15`).
  - `IColumnSchema`, `ITableMetadata`, `IPartitionInfo`: Storage schemas and metadata contracts.
- **`src/ursinas_core/retrieval/` & `fusion.py` (Plan 31):** Differentiable search subsystem combining dense embeddings and BM25 scores with continuous rank aggregation.
- **Zero-Copy Memory Layer:** Data transfers utilize Arrow RecordBatches and PyTorch tensor storage with zero intermediate serialization.

---

## 3. The 5-Stage Lowering Pipeline

```mermaid
flowchart TD
    S1["1. Lexing & Syntax Parsing\n(SQLGlot + Lark Earley Parser)"] --> S2["2. Semantic & Security Audit\n(SEC-5 AST Auditor)"]
    S2 --> S3["3. IR Lowering\n(Extended AST → SSA Graph)"]
    S3 --> S4["4. Forward Pass Codegen\n(SSA Graph → PyTorch nn.Module)"]
    S4 --> S5["5. JIT / Kernel Lowering\n(TorchInductor / OpenAI Triton GPU)"]
```

### Stage 1: Lexing & Syntax Parsing
The incoming SQL query string is ingested by the parser. In dual-pipeline mode, Lark performs formal grammar validation while SQLGlot produces the AST with dialect-specific AST nodes (`ConfigBlock`, `WithParameters`, `DotJoin`, `Matmul`). In high-throughput production mode (`skip_lark=True`), the Lark stage is skipped for sub-millisecond execution.

### Stage 2: Semantic Validation & 5-Point Anti-Cheat Auditor (SEC-5)
Before code generation or execution, the transpiler runs the SEC-5 auditor:
1. **Forbidden Primitives:** Rejects AST nodes invoking `eval()`, `exec()`, `compile()`, or `__import__`.
2. **Namespace Confinement:** Disallows access to private attributes (`_` or `__`), `globals()`, `locals()`, or system modules (`sys`, `os`, `subprocess`).
3. **Tensor Invariant Verification:** Validates matrix dimension compatibility and rank constraints before graph construction.
4. **Differentiable Data Independence (DDI):** Ensures pure functional semantics without side effects or unmanaged global state mutations.
5. **Memory Safety:** Enforces strict boundary checks on all external array ingestion buffers.

### Stage 3: Intermediate Representation (IR) Lowering
The transpiler emits symbolic graph operations into the `CTX` graph context:
- Every DataFrame and scalar tensor assignment creates an immutable SSA node `IRNode`.
- Relational operators (`SELECT`, `WHERE`, `JOIN`) are converted into algebraic tensor primitives (boolean masking, gather, scatter, matmul).
- The resulting DAG eliminates common subexpressions and prunes dead execution paths.

### Stage 4: Dynamic Forward Pass Codegen
`CTX.compile()` iterates over the topological sort of the SSA graph:
- Named parameters from `WITH PARAMETERS` are declared as `self.<param> = nn.Parameter(...)`.
- Intermediate operations are serialized as Python expressions inside `def forward(self, *inputs):`.
- Sklearn-compatible training routines (`fit`, `predict`, `score`) are attached based on the `CONFIG` directive.

### Stage 5: JIT & Kernel Lowering (TorchInductor / Triton)
The generated `nn.Module` forward pass is ingested by TorchDynamo:
- Operations are lowered into the TorchInductor AOT Autograd graph.
- Pointwise, reduction, and matrix operations are fused into custom OpenAI Triton GPU kernels.
- Memory access patterns are coalesced to maximize GPU SRAM bandwidth utilization.

---

## 4. Plan 31: Differentiable Information Retrieval (`search()` UDTF)

UrsinaSQL natively integrates differentiable neural retrieval into the relational algebra via the `search()` User-Defined Table Function (UDTF).

### SQL Specification
```sql
SELECT 
    d.doc_id,
    d.title,
    s.score,
    s.dense_score,
    s.sparse_score
FROM search('neural query optimization', 'documents', top_k=10, alpha=0.7) s
JOIN documents d ON s.doc_id = d.doc_id
WHERE s.score >= 0.75
ORDER BY s.score DESC;
```

### Hybrid Scoring Formulation
The retrieval engine combines dense semantic similarity and sparse lexical signals:

$$\text{Score}(q, d) = \alpha \cdot \text{Sim}_{\text{dense}}(\mathbf{E}(q), \mathbf{E}(d)) + (1 - \alpha) \cdot \text{Score}_{\text{BM25}}(q, d)$$

Where:
- $\mathbf{E}(\cdot)$ is a dense embedding representation.
- $\text{Sim}_{\text{dense}}$ is normalized cosine similarity $\in [0, 1]$.
- $\text{Score}_{\text{BM25}}$ is min-max normalized BM25 score $\in [0, 1]$.
- $\alpha \in [0, 1]$ is the convex interpolation parameter, which can be declared as a learnable parameter in `WITH PARAMETERS`.

### Differentiable Top-$K$ Normalization
Rather than using hard non-differentiable sorting, the ranking output can be passed through continuous probability normalizers (`INormalizer`):
- Softmax: $\sigma(\mathbf{z})_i = \frac{e^{z_i / \tau}}{\sum_j e^{z_j / \tau}}$
- Sparsemax: Euclidean projection onto the probability simplex (producing exact zeros for irrelevant candidates).
- Entmax-1.5: Tsallis-entropy-based continuous projection balancing sparsity and gradient smoothness.

---

## 5. Plan 32: Core Contracts & Dependency Inversion

All components adhere to strict interface contracts defined in `src/ursinas_core/protocols.py`:

| Protocol | Scope | Primary Invariants |
|---|---|---|
| `ITensorBackendEngine` | Tensor Execution | Encapsulates graph compilation, parameter registration, and relation DataFrame construction without direct PyTorch binding. |
| `IStorageBackend` | Table & Index Storage | Manages table persistence, columnar slicing, vector storage, and WAL transactions. |
| `IRelationDataFrame` | Differentiable Relational DF | Implements zero-copy conversion to `.to_tensor()` and `.to_pandas()` with shape/column tracking. |
| `IBaseCTX` | SSA Graph Context | Monotonically assigns node IDs, tracks operation log, and maintains input variable namespaces. |
| `IRNodeProtocol` | SSA Node Representation | Immutable quadruple storing `target_id`, `op_type`, `func_name`, `inputs`, `params`. |
| `INormalizer` | Continuous Normalization | Computes differentiable distributions over logits across specified tensor dimensions. |
| `IColumnSchema` | Column Typing | Tracks column identifier, datatype (`ColumnType`), nullability, and dictionary encoding ID. |

These protocols allow UrsinaSQL to swap execution backends (e.g., PyTorch, JAX, Triton, or simulated tensor engines) with zero modifications to the query parser or SQL transpiler.

---

## 6. Empirical Performance Characteristics (SSOT Benchmarks)

Empirical measurements verified across Publication Papers 21–24 demonstrate the efficiency of the UrsinaSQL lowering pipeline:

### 1. End-to-End Compilation Latency Breakdown
Cold-compilation overhead across 1,000 benchmark queries:

| Pipeline Stage | Latency Share (%) | Purpose |
|---|---|---|
| **Lexer & Lark Grammar Validation** | **83.45%** | Formal Earley grammar validation and syntactic verification |
| **AST Traversal & Walk Dispatch** | **0.14%** | Recursive AST visitor emitting symbolic code |
| **SSA Intermediate Lowering** | **0.12%** | Building DAG, symbol resolution, dead-code elimination |
| **TorchInductor / Triton Compilation** | **16.28%** | Fusing GPU kernels, lowering to PTX/C |

> **Key Optimization:** By utilizing the fast-path AST execution mode (`skip_lark=True`), the 83.45% parsing overhead is completely eliminated, yielding an end-to-end transpilation latency of **under 1.0 millisecond**.

### 2. Recursion Depth & Anti-Collapse Invariance
In stress tests evaluating nested subquery depths from $D=1$ to $D=64$:
- **Structural Collapse:** 0% (zero AST degeneration or variable name collisions).
- **Test Pass Rate:** 100% across all 8 empirical paper suites (`exp1`, `exp2`, `exp3a`–`exp3d`, `exp4`).
- **Memory Overhead:** Scales strictly linearly $O(N)$ with subquery depth without exponential graph explosion.

---

## 7. Active Codebase Architecture Map

```
ursina_dev/
├── ursinasql.py                    # Root public facade (import ursinasql as db)
├── ursinas_dbapi.py                # PEP 249 DB-API 2.0 implementation
├── ARCHITECTURE.md                 # Authoritative 3-plane architecture specification
├── README.md                       # Comprehensive project README (template v1.0.0)
│
├── ursina_sql/                     # Plane 1 & 2: Grammar, Transpiler, Execution
│   ├── __init__.py
│   ├── ursinasqlv2.py              # Extended SQLGlot dialect & custom AST nodes
│   ├── ursinasql.lark              # High-precision Lark Earley grammar
│   ├── transpiler.py               # SQLGlotPPTranspiler (AST → Python codegen)
│   ├── executor.py                 # URSINASQLContext, Connection, Result
│   ├── embeddings.py               # Vector embedding bridges
│   ├── ops.py                      # Custom operator plugin registry
│   └── ursinasql_templates/        # Jinja2 execution templates
│
├── src/
│   ├── ursinas_core/               # Plane 3: Micro-Kernel Protocols & Storage
│   │   ├── __init__.py
│   │   ├── protocols.py            # Abstract runtime protocols (DIP contracts)
│   │   ├── interfaces.py           # Concrete schemas (ColumnSchema, TableMetadata)
│   │   ├── context.py              # Base SSA CTX and UrsinasContext
│   │   ├── df.py                   # BaseDF and differentiable DataFrame abstractions
│   │   ├── storage.py              # IStorageBackend implementations
│   │   ├── fusion.py               # Reciprocal rank & convex fusion engines
│   │   └── retrieval/              # Plan 31 search() UDTF implementation
│   │
│   └── ursina_torch/               # Plane 2: PyTorch SSA & Execution Engine
│       ├── __init__.py
│       ├── ssa.py                  # PyTorch SSA IR graph & nn.Module codegen
│       ├── dataframe.py            # Differentiable tensor DataFrame wrapper
│       ├── conversion.py           # Zero-copy DLPack and Arrow data ingestion
│       └── training.py             # Scikit-learn compatible training orchestrators
│
├── tests/                          # Rigorous verification test suites
│   ├── paper2/                     # Papers 21–24 empirical benchmark suites
│   │   ├── test_exp1_compiler_overhead.py
│   │   ├── test_exp2_depth.py
│   │   ├── test_exp3a_fault_localization.py
│   │   ├── test_exp3b_stats.py
│   │   ├── test_exp3c_ast_overhead.py
│   │   ├── test_exp3d_aot_breakdown.py
│   │   ├── test_exp3d_aot_no_lark_breakdown.py
│   │   └── test_exp4_agentic_convergence.py
│   └── v2/                         # Storage, engine, and grammar unit tests
│
└── paper/                          # Publication paper templates & rendering
    ├── calculate_paper_data.py     # Single Source of Truth (SSOT) metrics extractor
    ├── render_papers.py            # Jinja2 LaTeX paper renderer
    ├── compile.bat                 # English paper PDF compilation pipeline
    └── compile_ind.bat             # Indonesian paper PDF compilation pipeline
```
