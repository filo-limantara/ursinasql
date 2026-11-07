# Ursina-Torch: UrsinaSQL Compute Engine

**Ursina-Torch** is the high-performance differentiable compute engine for UrsinaSQL. It provides SSA Tensor IR compilation, Dynamic Dimensional Inference (DDI) auto-scaling, TorchInductor AOT code generation, and sparse continuous normalizers (`entmax15`, `sparsemax`).

## Key Features

- **SSA Tensor IR:** Differentiable Single Static Assignment computational graph representation.
- **Relational DataFrame:** Differentiable DataFrame abstractions (`ursina_torch.DataFrame`) executing PyTorch operations natively.
- **Continuous Sparsity:** Built-in exact polynomial solvers for `entmax15` and `sparsemax`.
- **Inversion of Control (IoC):** Plugs seamlessly into `ursinas-core` via PEP 621 entry points (`ursinas_core.tensor_backends`).

## Installation

```bash
pip install ursina-torch
```

## Usage

```python
import ursina_torch as ut

# Instantiate backend engine
engine = ut.TorchEngine()
print(f"Loaded compute engine: {engine.name}")
```
