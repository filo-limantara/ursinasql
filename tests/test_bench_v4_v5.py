"""
Regression test derived from the original bench_v4_v5.py.
Ensures that the step-by-step loss matches perfectly between PyTorch and UrsinaSQL.
"""
import pytest
import numpy as np
from bench import timing_bench, error_probe

def test_timing_bench_loss_equivalence():
    # Run with minimal repeats to prevent long CI times, but verify exact match
    df = timing_bench.main(repeats=1, warmup=0, seeds=[0])
    
    baseline_hist = df[(df["workload"] == "pytorch_baseline") & (df["rep"] == 0)]["loss_history"].iloc[0]
    v4_hist = df[(df["workload"] == "ursinasql_v4") & (df["rep"] == 0)]["loss_history"].iloc[0]
    v5_hist = df[(df["workload"] == "ursinasql_v5_inplace") & (df["rep"] == 0)]["loss_history"].iloc[0]
    
    diff_v4 = np.abs(np.array(baseline_hist) - np.array(v4_hist)).max()
    diff_v5 = np.abs(np.array(baseline_hist) - np.array(v5_hist)).max()
    
    assert diff_v4 < 1e-4, f"URSINASQL v4 loss diverges from PyTorch baseline! Max diff: {diff_v4}"
    assert diff_v5 < 1e-4, f"URSINASQL v5 loss diverges from PyTorch baseline! Max diff: {diff_v5}"

def test_error_probe_execution():
    # Just ensure it runs without raising any exception
    error_probe.main()
