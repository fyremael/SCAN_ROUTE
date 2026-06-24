from __future__ import annotations

import importlib.util
from types import SimpleNamespace
from pathlib import Path

import torch

import scanroute_triton.runtime as triton_runtime


def _load_stress_matrix_module():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "stress_matrix.py"
    spec = importlib.util.spec_from_file_location("stress_matrix_script", script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"unable to load module from {script_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


stress_matrix = _load_stress_matrix_module()


def _patch_soak_dependencies(monkeypatch) -> None:
    monkeypatch.setattr(stress_matrix.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        stress_matrix,
        "generate_routes",
        lambda n, k, **kwargs: torch.zeros(n, dtype=torch.long),
    )
    monkeypatch.setattr(
        stress_matrix,
        "build_schedule",
        lambda routes, num_bins, backend: SimpleNamespace(
            offsets=torch.tensor([0, routes.numel()], dtype=torch.long)
        ),
    )
    monkeypatch.setattr(stress_matrix, "pack", lambda x, sched: x)
    monkeypatch.setattr(stress_matrix, "unpack", lambda y, sched: y)
    monkeypatch.setattr(
        stress_matrix.torch,
        "randn",
        lambda *shape, device=None, dtype=None: torch.zeros(
            shape, dtype=(dtype if dtype is not None else torch.float32)
        ),
    )


def _health_check_row(checks: list[dict[str, str | float]]) -> dict[str, str | float]:
    for row in checks:
        if row.get("check") == "soak_triton_runtime_health":
            return row
    raise AssertionError("missing soak_triton_runtime_health check row")


def test_soak_runtime_health_passes_when_triton_is_healthy(monkeypatch) -> None:
    _patch_soak_dependencies(monkeypatch)
    monkeypatch.setattr(
        triton_runtime,
        "triton_runtime_status",
        lambda: {
            "triton_available": 1.0,
            "triton_runtime_ok": 1.0,
            "triton_last_failure": "",
        },
    )

    checks = stress_matrix._run_soak_stress(seed=7, schedule_loops=1, chain_loops=1)
    row = _health_check_row(checks)
    assert row["status"] == "pass"
    assert row["detail"] == "triton runtime healthy"


def test_soak_runtime_health_fails_when_triton_is_unavailable(monkeypatch) -> None:
    _patch_soak_dependencies(monkeypatch)
    monkeypatch.setattr(
        triton_runtime,
        "triton_runtime_status",
        lambda: {
            "triton_available": 0.0,
            "triton_runtime_ok": 0.0,
            "triton_last_failure": "",
        },
    )

    checks = stress_matrix._run_soak_stress(seed=11, schedule_loops=1, chain_loops=1)
    row = _health_check_row(checks)
    assert row["status"] == "fail"
    assert "unavailable" in str(row["detail"])


def test_soak_runtime_health_fails_when_runtime_is_unhealthy(monkeypatch) -> None:
    _patch_soak_dependencies(monkeypatch)
    monkeypatch.setattr(
        triton_runtime,
        "triton_runtime_status",
        lambda: {
            "triton_available": 1.0,
            "triton_runtime_ok": 0.0,
            "triton_last_failure": "RuntimeError: compiler not found",
        },
    )

    checks = stress_matrix._run_soak_stress(seed=13, schedule_loops=1, chain_loops=1)
    row = _health_check_row(checks)
    assert row["status"] == "fail"
    assert "compiler not found" in str(row["detail"])
