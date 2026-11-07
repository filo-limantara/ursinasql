# UrsinaSQL Core (`ursinas-core`)

The pure, dependency-free Micro-Kernel of the **UrsinaSQL** ecosystem.

## Architectural Role: The Control Plane
`ursinas_core` provides the foundational abstractions for relational neuro-symbolic analytics with **ZERO PyTorch dependency**:
- **IRNode / Schema:** Framework-agnostic Static Single Assignment (SSA) relational IR primitives.
- **UrsinasContext & BackendRegistry:** Inversion-of-Control (IoC) dependency injection container for pluggable compute (e.g. `ursina_torch`) and storage backends (e.g. `ursirag`).
- **BaseStorageEngine & VFS:** Abstract and concrete virtual filesystem engines backed by Solidthon.
- **Global Dictionary & Partition Manifests:** Cross-shard integer dictionary coordination and `.urs` metadata schemas.

## Installation
```bash
pip install ursinas-core
```
