"""Post-hoc group re-centring of dense fields (inrgroup/recenter.py, svf-recenter design section 1)."""
import pytest
import torch

from inrgroup import fields as FL
from inrgroup import recenter as RC
from inrgroup import svf as SVF
from inrgroup.coords import Grid
from tests.test_svf import _smooth_velocity

SHAPE = (32, 36, 28)
GRID = Grid(SHAPE, 1.0)
N = 5
INNER = (slice(3, -3),) * 3


def _interior():
    m = torch.zeros(SHAPE, dtype=torch.bool)
    m[INNER] = True
    return m


def _to_field(v):
    """[B, 3, X, Y, Z] -> [B, X, Y, Z, 3] float32."""
    return v.permute(0, 2, 3, 4, 1).float().contiguous()


def _group(device):
    """fwd_i = exp(v_i + c), inv_i = exp(-(v_i + c)) at 1 mm; v_i centred (~1.5 voxels), c common
    (~0.5 voxel): the group mean of the fwd_i is ~c, far from zero."""
    v = _smooth_velocity(N, SHAPE, 1.5, GRID.spacing, seed=4)
    v = v - v.mean(0, keepdim=True)
    c = _smooth_velocity(1, SHAPE, 0.5, GRID.spacing, seed=9)
    vel = (v + c).float().to(device)
    fwd = _to_field(SVF.integrate_svf(vel, GRID.spacing, 7))
    inv = _to_field(SVF.integrate_svf(-vel, GRID.spacing, 7))
    return fwd, inv


def _norm(t):
    return torch.linalg.vector_norm(t, dim=-1)


def test_exp_pair(device):
    z = torch.zeros(SHAPE + (3,), device=device)
    p, q = RC.exp_pair(z, GRID)
    assert torch.equal(p, z) and torch.equal(q, z)
    w = _to_field(_smooth_velocity(1, SHAPE, 1.0, GRID.spacing, seed=2))[0].to(device)
    p, q = RC.exp_pair(w, GRID)
    assert p.shape == SHAPE + (3,) and p.dtype == torch.float32 and p.is_contiguous() and q.is_contiguous()
    assert p.abs().max().item() > 0.8
    e1 = _norm(RC.compose_mm(p, q, GRID))[INNER]
    e2 = _norm(RC.compose_mm(q, p, GRID))[INNER]
    print("\nexp pair |w| 1 voxel: |p o q| max %.3g / mean %.3g, |q o p| max %.3g / mean %.3g voxel"
          % (e1.max(), e1.mean(), e2.max(), e2.mean()))
    # The floor is the trilinear resampling in the composition (it scales with |w| and does not
    # drop with more squaring steps): measured max 2.6e-3 / mean 1.4e-3 voxel here.
    assert e1.max().item() <= 5e-3 and e2.max().item() <= 5e-3
    assert e1.mean().item() <= 2e-3 and e2.mean().item() <= 2e-3
    assert torch.allclose(p, -q, atol=0.1)      # first order: p ~ -w ~ -q


def test_plan_recentering_rounds(device):
    fwd, inv = _group(device)
    m0 = RC.group_mean(fwd.cpu(), device)
    assert m0.dtype == torch.float64 and m0.device.type == device.type
    assert torch.allclose(m0, fwd.double().mean(0), atol=1e-6)
    mask = _interior()
    before = RC.centrality(m0, mask)["mean_mm"]
    assert before > 0.05
    vals = {}
    for k in (1, 2, 3):
        plan = RC.plan_recentering(m0.float(), GRID, k)
        assert len(plan.means) == k + 1 and len(plan.max_abs_w_mm) == k
        assert all(m.device.type == "cpu" and m.dtype == torch.float32 for m in plan.means)
        vals[k] = [RC.centrality(m, mask) for m in plan.means]
        means = [c["mean_mm"] for c in vals[k]]
        assert all(b < a for a, b in zip(means, means[1:])), means
    print("\ncentrality by round (interior mean / max mm): " + ", ".join(
        "r%d %.3g / %.3g" % (r, c["mean_mm"], c["max_mm"]) for r, c in enumerate(vals[3])))
    k2, k3 = vals[2][-1], vals[3][-1]
    assert k2["mean_mm"] <= 2e-3 and k2["mean_mm"] <= 0.02 * before
    assert k3["mean_mm"] < k2["mean_mm"] and k3["max_mm"] <= 0.02
    # The same round values with a K = 3 plan (rounds are independent of K).
    assert vals[3][2]["mean_mm"] == pytest.approx(k2["mean_mm"], rel=1e-6)


def test_predicted_mean_equals_applied_mean_and_pairwise_maps_kept(device):
    fwd, inv = _group(device)
    m0 = RC.group_mean(fwd, device)
    plan = RC.plan_recentering(m0.float(), GRID, 2)
    fwd2 = torch.stack([RC.compose_mm(plan.p_mm, fwd[i], GRID) for i in range(N)])
    inv2 = torch.stack([RC.compose_mm(inv[i], plan.q_mm, GRID) for i in range(N)])
    applied = fwd2.double().mean(0)
    diff = (applied.cpu() - plan.means[-1].double()).abs().max().item()
    assert diff <= 1e-5, diff
    # Pairwise maps T_i o T_j^-1 (subject j -> subject i) are kept.
    worst = 0.0
    for i in range(N):
        for j in range(N):
            if i == j:
                continue
            a = RC.compose_mm(inv[j], fwd[i], GRID)
            b = RC.compose_mm(inv2[j], fwd2[i], GRID)
            worst = max(worst, _norm(b - a)[INNER].max().item())
    # The inverse consistency of the written pairs is not worse.
    pre = [RC.pair_residual_stats(fwd[i], inv[i], GRID)["residual_mean_mm"] for i in range(N)]
    post = [RC.pair_residual_stats(fwd2[i], inv2[i], GRID)["residual_mean_mm"] for i in range(N)]
    print("\npredicted vs applied mean %.3g mm; pairwise change max %.3g voxel; residual mean pre %.4g post %.4g mm"
          % (diff, worst, max(pre), max(post)))
    assert worst <= 0.03
    assert all(b <= a + 0.01 for a, b in zip(pre, post)), (pre, post)


def test_plan_recentering_rejects_zero_rounds():
    with pytest.raises(ValueError):
        RC.plan_recentering(torch.zeros(SHAPE + (3,)), GRID, 0)
    with pytest.raises(ValueError):
        RC.plan_recentering(torch.zeros(SHAPE + (3,)), GRID, -1)


def test_pair_residual_stats_matches_invert_fixed_point(device):
    fwd, _ = _group(device)
    mask = (torch.rand(SHAPE, generator=torch.Generator().manual_seed(0)) > 0.3).to(device)
    inv, st = FL.invert_fixed_point(fwd[1], GRID, 50, 1e-5, mask)
    got = RC.pair_residual_stats(fwd[1], inv, GRID, mask)
    assert set(got) == {"residual_mean_mm", "residual_max_mm", "nonconverged_frac"}
    for k in got:
        assert got[k] == pytest.approx(st[k], rel=1e-4, abs=1e-7), k
    empty = RC.pair_residual_stats(fwd[1], inv, GRID, torch.zeros(SHAPE, dtype=torch.bool, device=device))
    assert all(v != v for v in empty.values())
    full = RC.pair_residual_stats(fwd[1], inv, GRID)
    assert full["residual_max_mm"] >= got["residual_max_mm"]


def test_centrality_mask_rules():
    m = torch.zeros(SHAPE + (3,), dtype=torch.float64)
    m[0, 0, 0] = torch.tensor([3.0, 4.0, 0.0], dtype=torch.float64)
    m[5, 5, 5, 0] = 1.0
    mask = torch.zeros(SHAPE, dtype=torch.bool)
    mask[5, 5, 5] = True
    assert RC.centrality(m, mask) == {"mean_mm": 1.0, "max_mm": 1.0, "max_all_mm": 5.0}
    allv = RC.centrality(m)
    assert allv["max_mm"] == 5.0 and allv["mean_mm"] == pytest.approx(6.0 / (32 * 36 * 28))
    assert RC.centrality(m, torch.zeros(SHAPE, dtype=torch.bool)) == allv
