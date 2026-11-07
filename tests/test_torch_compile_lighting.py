import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pytest
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import lightning
from lightning.fabric import Fabric

# Unmask triton if previously set to None by conftest
if sys.modules.get("triton") is None:
    del sys.modules["triton"]
import triton

import ursinas_dbapi as db
from ursina_torch.training import setup_inductor_environment, TrainingSpec


def test_01_inductor_environment_setup():
    """Validate environment, C++ toolchain, CUDA, Lightning, and Triton versions."""
    cuda_ver = torch.version.cuda
    cuda_avail = torch.cuda.is_available()
    device_name = torch.cuda.get_device_name(0) if cuda_avail else "CPU (CUDA unavailable)"
    lightning_ver = getattr(lightning, "__version__", "unknown")
    triton_ver = getattr(triton, "__version__", "unknown")

    print("\n" + "=" * 65)
    print(" [SYSTEM & RUNTIME COMPILATION ENVIRONMENT]")
    print(f"  - Python Version:     {sys.version.split()[0]}")
    print(f"  - PyTorch Version:    {torch.__version__}")
    print(f"  - CUDA Version:       {cuda_ver} (Available: {cuda_avail})")
    print(f"  - Primary Device:     {device_name}")
    print(f"  - Lightning Version:  {lightning_ver}")
    print(f"  - Triton Version:     {triton_ver}")
    print("=" * 65 + "\n", flush=True)

    assert lightning_ver != "unknown", "Lightning version could not be determined"
    assert triton_ver != "unknown", "Triton version could not be determined"

    is_ready = setup_inductor_environment()
    assert is_ready, "C++ compiler environment (MSVC cl.exe on Windows, gcc/clang on Linux/Mac) is not available"
    
    # Verify short cache directories exist on Windows to prevent MAX_PATH (260 char) overflows
    if sys.platform == "win32":
        triton_cache = os.environ.get("TRITON_CACHE_DIR")
        assert triton_cache and os.path.exists(triton_cache), f"TRITON_CACHE_DIR does not exist: {triton_cache}"
        inductor_cache = os.environ.get("TORCHINDUCTOR_CACHE_DIR")
        assert inductor_cache and os.path.exists(inductor_cache), f"TORCHINDUCTOR_CACHE_DIR does not exist: {inductor_cache}"


def test_02_lightning_fabric_device_management():
    """Validate that Lightning Fabric successfully initializes, detects devices, and manages tensors."""
    accelerator = "cuda" if torch.cuda.is_available() else "cpu"
    fabric = Fabric(accelerator=accelerator, devices=1)
    fabric.launch()
    
    model = nn.Linear(4, 2)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    model, optimizer = fabric.setup(model, optimizer)
    
    x = torch.randn(8, 4)
    x = fabric.to_device(x)
    out = model(x)
    loss = out.sum()
    fabric.backward(loss)
    optimizer.step()
    
    assert out.shape == (8, 2), f"Unexpected output shape: {out.shape}"
    assert not torch.isnan(loss), "Loss is NaN"
    assert x.device == fabric.device, f"Tensor device {x.device} does not match Fabric device {fabric.device}"


def test_03_torch_compile_inductor_native():
    """Validate native torch.compile with inductor backend on the active device."""
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    class SimpleNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(4, 16)
            self.act = nn.ReLU()
            self.fc2 = nn.Linear(16, 2)
        def forward(self, x):
            return self.fc2(self.act(self.fc1(x)))
            
    model = SimpleNet().to(device)
    compiled_model = torch.compile(model, backend="inductor", mode="default")
    
    x = torch.randn(16, 4, device=device)
    y = torch.randint(0, 2, (16,), device=device)
    optimizer = torch.optim.Adam(compiled_model.parameters(), lr=0.01)
    criterion = nn.CrossEntropyLoss()
    
    initial_loss = None
    for i in range(5):
        optimizer.zero_grad()
        out = compiled_model(x)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()
        if i == 0:
            initial_loss = loss.item()
            
    final_loss = loss.item()
    assert out.shape == (16, 2), f"Unexpected output shape: {out.shape}"
    assert not torch.isnan(loss), "Loss is NaN"
    assert final_loss <= initial_loss + 1e-4, f"Loss did not decrease: {initial_loss} -> {final_loss}"


def test_04_ursinasql_fabric_and_compile_end_to_end():
    """Validate UrsinaSQL full query execution combining Lightning Fabric and compile optimization."""
    torch.manual_seed(42)
    np.random.seed(42)
    
    # Linearly separable synthetic binary classification dataset
    N = 100
    X1 = np.random.randn(N // 2, 4) + 2.0
    X2 = np.random.randn(N // 2, 4) - 2.0
    X = np.vstack([X1, X2]).astype(np.float32)
    y = np.array([0] * (N // 2) + [1] * (N // 2), dtype=np.int64)
    
    perm = np.random.permutation(N)
    X, y = X[perm], y[perm]
    
    df_features = pd.DataFrame(X, columns=["f1", "f2", "f3", "f4"])
    df_target = pd.DataFrame({"target": y})
    
    conn = db.connect(":memory:")
    conn.register("df_features", df_features)
    conn.register("df_target", df_target)
    
    query = """
    config {
        model_mode = 'train',
        optimizer = 'adam',
        lr = 0.05,
        epochs = 25,
        use_fabric = True,
        loss_id = 'loss_calc'
    }
    with parameters p as (
        Optimized Linear(4, 16, bias=True) fc1,
        Optimized Linear(16, 2, bias=True) fc2
    ),
    forward as (
        select p.fc2(relu(p.fc1(x.*))) as logits from df_features x
    ),
    loss_calc as (
        select cross_entropy(forward.logits, df_target.target) as loss_calc from forward
    )
    select * from forward
    """
    
    res = conn.execute(query)
    model = res.get_dataframe()
    assert model is not None, "Model was not produced by UrsinaSQL"
    
    # Validate loss history tracking
    assert hasattr(model, "loss_history"), "Model missing loss_history"
    assert len(model.loss_history) == 25, f"Expected 25 epochs in history, got {len(model.loss_history)}"
    assert model.loss_history[-1] < model.loss_history[0], f"Training loss did not decrease: {model.loss_history[0]} -> {model.loss_history[-1]}"
    
    # Validate inference
    model.eval()
    with torch.no_grad():
        dev = next(model.parameters()).device if list(model.parameters()) else torch.device("cpu")
        test_x = torch.tensor(X[:20], dtype=torch.float32, device=dev)
        out = model(df_features=test_x)
        if isinstance(out, tuple):
            out = out[0]
        preds = out.argmax(dim=-1).cpu().numpy()
        
    acc = (preds == y[:20]).mean()
    assert acc >= 0.85, f"Test inference accuracy too low: {acc:.4f}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
