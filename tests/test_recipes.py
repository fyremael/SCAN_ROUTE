from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import torch

from scanroute.core.ops import unpack
from scanroute.core.schedule import build_schedule
from scanroute.recipes import (
    PackedChainBlock,
    RoutedExpertBlock,
    ScheduleReuseExpertBlock,
    no_unpack_chain,
    schedule_reuse_step,
    token_to_expert_dispatch_restore,
)


def test_token_dispatch_restore_matches_dense_reference():
    torch.manual_seed(7)
    x = torch.randn(128, 16)
    routes = torch.randint(0, 8, (128,), dtype=torch.long)
    weights = torch.randn(8, 16, 16) / 4.0
    bias = torch.randn(8, 16) * 0.01

    out = token_to_expert_dispatch_restore(
        x=x,
        routes=routes,
        weights=weights,
        bias=bias,
        num_bins=8,
        backend="torch_sort",
        unpack_policy="with_unpack",
    )
    assert out.y is not None

    ref = torch.empty_like(out.y)
    for expert_id in range(8):
        mask = routes == expert_id
        if not bool(mask.any()):
            continue
        ref[mask] = x[mask] @ weights[expert_id] + bias[expert_id]
    assert torch.allclose(out.y, ref, atol=1e-5, rtol=1e-5)


def test_no_unpack_chain_matches_with_unpack_after_restore():
    torch.manual_seed(11)
    x = torch.randn(96, 12)
    routes = torch.randint(0, 6, (96,), dtype=torch.long)
    w1 = torch.randn(6, 12, 12) / 3.0
    b1 = torch.randn(6, 12) * 0.01
    w2 = torch.randn(6, 12, 12) / 3.0
    b2 = torch.randn(6, 12) * 0.01

    out_with = no_unpack_chain(
        x=x,
        routes=routes,
        weights=[w1, w2],
        biases=[b1, b2],
        num_bins=6,
        unpack_policy="with_unpack",
    )
    out_no = no_unpack_chain(
        x=x,
        routes=routes,
        weights=[w1, w2],
        biases=[b1, b2],
        num_bins=6,
        unpack_policy="no_unpack",
    )
    assert out_with.y is not None
    assert out_no.y is None
    y_no = unpack(out_no.y_packed, out_no.schedule)
    assert torch.allclose(out_with.y, y_no, atol=1e-5, rtol=1e-5)


def test_schedule_reuse_step_uses_provided_schedule():
    torch.manual_seed(17)
    x = torch.randn(64, 10)
    routes = torch.randint(0, 5, (64,), dtype=torch.long)
    schedule = build_schedule(routes, num_bins=5, backend="torch_sort")
    weight = torch.randn(5, 10, 10) / 3.2
    bias = torch.randn(5, 10) * 0.01

    out_reuse = schedule_reuse_step(
        x=x,
        routes=routes,
        weight=weight,
        bias=bias,
        num_bins=5,
        payload_repeats=3,
        schedule_reuse_mode="reuse_if_provided",
        schedule=schedule,
        unpack_policy="with_unpack",
    )
    out_build = schedule_reuse_step(
        x=x,
        routes=routes,
        weight=weight,
        bias=bias,
        num_bins=5,
        payload_repeats=3,
        schedule_reuse_mode="never",
        unpack_policy="with_unpack",
    )
    assert out_reuse.y is not None and out_build.y is not None
    assert out_reuse.schedule is schedule
    assert torch.allclose(out_reuse.y, out_build.y, atol=1e-5, rtol=1e-5)


def test_recipe_module_wrappers_smoke():
    torch.manual_seed(23)
    x = torch.randn(128, 16)
    routes = torch.randint(0, 8, (128,), dtype=torch.long)

    routed = RoutedExpertBlock(num_experts=8, d_model=16, unpack_policy="with_unpack")
    y, sched = routed(x, routes=routes, return_schedule=True)
    assert y.shape == x.shape
    assert sched.num_bins == 8

    chain = PackedChainBlock(num_experts=8, d_model=16, unpack_policy="no_unpack")
    z = chain(x, routes=routes)
    assert z.shape == x.shape

    reuse = ScheduleReuseExpertBlock(
        num_experts=8,
        d_model=16,
        payload_repeats=3,
        unpack_policy="with_unpack",
        schedule_reuse_mode="reuse_if_provided",
    )
    y2, _ = reuse(x, routes=routes, schedule=sched, return_schedule=True)
    assert y2.shape == x.shape


def test_recipe_cli_emits_json_and_csv(tmp_path: Path):
    json_path = tmp_path / "recipe.json"
    agg_csv = tmp_path / "recipe_agg.csv"
    samples_csv = tmp_path / "recipe_samples.csv"
    cmd = [
        sys.executable,
        "-m",
        "scanroute.recipes",
        "--recipe",
        "token_to_expert_dispatch_restore",
        "--backend",
        "torch_sort",
        "--device",
        "cpu",
        "--dtype",
        "float32",
        "--n",
        "512",
        "--d",
        "32",
        "--k",
        "8",
        "--samples",
        "2",
        "--iters",
        "1",
        "--json-path",
        str(json_path),
        "--csv-path",
        str(agg_csv),
        "--samples-csv-path",
        str(samples_csv),
    ]
    result = subprocess.run(
        cmd,
        cwd=Path(__file__).resolve().parents[1],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert json_path.exists()
    assert agg_csv.exists()
    assert samples_csv.exists()
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert "aggregate" in payload
    assert payload["aggregate"]["recipe_id"] == "token_to_expert_dispatch_restore"
