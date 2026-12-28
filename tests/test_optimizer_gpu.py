# SPDX-License-Identifier: Apache-2.0
"""Phase 2: GPU optimization on a fixed tree (docs/adaptive_grid.md, "Phase 2 contract").

1. Adam parity: GPUVolumeOptimizer vs the NumPy VolumeAdamOptimizer.
2. Majorants refreshed on the GPU after optimizer steps.
3. step() allocates nothing and moves no data between host and device.
4. Multi-view inverse rendering converges with the GPU optimizer: dense, uniform tree, oracle tree.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import slangpy as spy

from falcor2_volpath_sm import (
    AdaptiveVolume,
    GPUVolumeOptimizer,
    HeterogeneousVolume,
    HomogeneousVolume,
    PRBVolpathSMIntegrator,
    VolumeAdamOptimizer,
    VolumeBundle,
    make_multiview_scene,
    make_procedural_cloud_grid,
    media_tools,
)
from falcor2_volpath_sm.adaptive import NODE_LEAF

DENSE_IDX, ADAPTIVE_IDX = 2, 3
LR, MIN_VALUE, MAX_VALUE = 0.2, 0.0, 1.5
N_STEPS = 5


# ----------------------------------------------------------------------------- helpers


def make_param_bundle(device: spy.Device) -> VolumeBundle:
    """[small dense (not optimized), homogeneous, RGB dense, adaptive]: both optimized volumes
    sit at non-zero offsets of grid_data, between untouched data."""
    rng = np.random.default_rng(7)
    pad = HeterogeneousVolume(
        sigma_t_grid=rng.uniform(0.2, 1.0, size=(3, 3, 3, 1)).astype(np.float32),
        aabb_min=(4.0, 4.0, 4.0),
        aabb_max=(5.0, 5.0, 5.0),
    )
    homo = HomogeneousVolume(aabb_min=(6.0, 6.0, 6.0), aabb_max=(7.0, 7.0, 7.0), sigma_t=0.5)
    dense = HeterogeneousVolume(
        sigma_t_grid=rng.uniform(0.05, 1.6, size=(6, 5, 4, 3)).astype(np.float32),
        scale=2.0,
        majorant_scale=1.05,
    )
    grid = rng.uniform(0.05, 1.6, size=(32, 16, 16, 1)).astype(np.float32)
    grid[16:24, 8:16, 8:16] = 0.0  # one empty depth-1 node
    adaptive = AdaptiveVolume.from_dense(
        grid, root_dims=(2, 1, 1), max_depth=1, tol=0.05, empty_eps=1e-3, scale=2.0
    )
    st = adaptive.stats()
    assert st["n_empty"] >= 1 and st["n_interior"] == 2 and st["n_bricks"] == 15, st
    # Brick 0 starts low; it is pushed below zero (clamped) so its leaf majorant drops to 0.
    adaptive.bricks[0] = rng.uniform(0.05, 0.3, size=adaptive.bricks[0].shape).astype(np.float32)
    return VolumeBundle(device=device, volumes=[pad, homo, dense, adaptive])


def make_step_grads(bundle: VolumeBundle, step: int) -> np.ndarray:
    """Full grid_grad contents for one step: noise everywhere (also outside optimized ranges),
    NaN / +-Inf entries, and constant pushes that drive values into both clamp bounds."""
    rng = np.random.default_rng(100 + step)
    n = bundle.grid_grad_buffer.size // 4
    g = rng.normal(0.0, 1.0, size=n).astype(np.float32)
    db, dc = bundle.param_range(DENSE_IDX)
    ab, ac = bundle.param_range(ADAPTIVE_IDX)
    brick = 8**3 * bundle.volumes[ADAPTIVE_IDX].channels
    g[db : db + dc // 4] = 3.0  # towards min_value
    g[db + dc // 4 : db + dc // 2] = -3.0  # towards max_value
    g[ab : ab + brick] = 5.0  # whole brick 0 -> 0
    g[ab + brick : ab + 2 * brick] = -5.0  # brick 1 -> max_value
    special = np.concatenate([np.arange(db + dc // 2, db + dc), np.arange(ab + 2 * brick, ab + ac)])
    pick = rng.choice(special, size=24, replace=False)
    g[pick[:8]] = np.nan
    g[pick[8:16]] = np.inf
    g[pick[16:]] = -np.inf
    return g


def run_gpu_steps(bundle: VolumeBundle, n_steps: int = N_STEPS):
    """N_STEPS of GPU Adam on volumes 2 and 3 with injected gradients; returns the optimizer and
    the NumPy reference parameters after each step."""
    opt = GPUVolumeOptimizer(
        bundle, lr=LR, min_value=MIN_VALUE, max_value=MAX_VALUE, volume_indices=[DENSE_IDX, ADAPTIVE_IDX]
    )
    ref_params = {i: bundle.read_params(i) for i in (DENSE_IDX, ADAPTIVE_IDX)}
    ref_opts = {
        i: VolumeAdamOptimizer(p.shape, lr=LR, min_value=MIN_VALUE, max_value=MAX_VALUE)
        for i, p in ref_params.items()
    }
    history = []
    for s in range(n_steps):
        g = make_step_grads(bundle, s)
        bundle.grid_grad_buffer.copy_from_numpy(g)
        opt.step()
        for i in ref_params:
            b, c = bundle.param_range(i)
            ref_params[i] = ref_opts[i].step(ref_params[i], g[b : b + c].reshape(ref_params[i].shape))
        history.append({i: p.copy() for i, p in ref_params.items()})
    return opt, history


# ----------------------------------------------------------------------------- 1. Adam parity


def test_adam_parity_with_numpy(device: spy.Device) -> None:
    bundle = make_param_bundle(device)
    pad_before = bundle.read_params(0)
    raw_before = bundle.grid_data_buffer.to_numpy().view(np.float32).copy()

    opt = GPUVolumeOptimizer(
        bundle, lr=LR, min_value=MIN_VALUE, max_value=MAX_VALUE, volume_indices=[DENSE_IDX, ADAPTIVE_IDX]
    )
    ref_params = {i: bundle.read_params(i) for i in (DENSE_IDX, ADAPTIVE_IDX)}
    ref_opts = {
        i: VolumeAdamOptimizer(p.shape, lr=LR, min_value=MIN_VALUE, max_value=MAX_VALUE)
        for i, p in ref_params.items()
    }
    for s in range(N_STEPS):
        g = make_step_grads(bundle, s)
        bundle.grid_grad_buffer.copy_from_numpy(g)
        opt.step()
        for i in ref_params:
            b, c = bundle.param_range(i)
            ref_params[i] = ref_opts[i].step(ref_params[i], g[b : b + c].reshape(ref_params[i].shape))
            got = bundle.read_params(i)
            np.testing.assert_allclose(got, ref_params[i], rtol=1e-5, atol=1e-6, err_msg=f"volume {i}, step {s}")
    assert opt.t == N_STEPS

    # Both clamp bounds were reached, and NaN / Inf gradients left finite parameters.
    for i in ref_params:
        p = bundle.read_params(i)
        assert np.isfinite(p).all()
        assert (p == MIN_VALUE).any() and (p == MAX_VALUE).any(), f"volume {i} did not hit both bounds"

    # Nothing outside the optimized ranges changed.
    raw_after = bundle.grid_data_buffer.to_numpy().view(np.float32)
    np.testing.assert_array_equal(bundle.read_params(0), pad_before)
    mask = np.ones(raw_after.size, dtype=bool)
    for i in ref_params:
        b, c = bundle.param_range(i)
        mask[b : b + c] = False
    np.testing.assert_array_equal(raw_after[mask], raw_before[mask])

    # reset_state restarts Adam: the next step equals a fresh NumPy optimizer's first step.
    opt.reset_state()
    assert opt.t == 0
    g = make_step_grads(bundle, 99)
    bundle.grid_grad_buffer.copy_from_numpy(g)
    start = {i: bundle.read_params(i) for i in ref_params}
    opt.step()
    for i in ref_params:
        b, c = bundle.param_range(i)
        fresh = VolumeAdamOptimizer(start[i].shape, lr=LR, min_value=MIN_VALUE, max_value=MAX_VALUE)
        expect = fresh.step(start[i], g[b : b + c].reshape(start[i].shape))
        np.testing.assert_allclose(bundle.read_params(i), expect, rtol=1e-5, atol=1e-6)


# ----------------------------------------------------------------------------- 2. Majorants


def test_majorants_after_steps(device: spy.Device) -> None:
    bundle = make_param_bundle(device)
    pad_majorant = bundle.read_majorant(0)
    run_gpu_steps(bundle)

    # Dense: VolumeDesc.majorant == compute_majorant() of the read-back grid.
    dvol = bundle.volumes[DENSE_IDX]
    dparams = bundle.read_params(DENSE_IDX)
    expect = HeterogeneousVolume(
        sigma_t_grid=dparams,
        scale=dvol.scale,
        majorant_scale=dvol.majorant_scale,
        min_majorant=dvol.min_majorant,
    ).compute_majorant()
    np.testing.assert_allclose(bundle.read_majorant(DENSE_IDX), expect, rtol=1e-6)
    assert bundle.read_majorant(0) == pad_majorant  # not optimized, not refreshed

    # Adaptive: node majorants == majorants_reference() of the read-back bricks.
    avol = bundle.volumes[ADAPTIVE_IDX]
    current = AdaptiveVolume(
        node_types=avol.node_types,
        node_indices=avol.node_indices,
        bricks=bundle.read_params(ADAPTIVE_IDX),
        root_dims=avol.root_dims,
        max_depth=avol.max_depth,
        scale=avol.scale,
        majorant_scale=avol.majorant_scale,
    )
    _, _, maj = bundle.read_nodes(ADAPTIVE_IDX)
    ref = current.majorants_reference()
    np.testing.assert_allclose(maj, ref, rtol=1e-6, atol=0.0)
    np.testing.assert_allclose(bundle.read_majorant(ADAPTIVE_IDX), float(ref.max()), rtol=1e-6)
    # The leaf of brick 0 was driven to zero, so its majorant must have dropped to 0.
    leaf0 = np.nonzero((avol.node_types == NODE_LEAF) & (avol.node_indices == 0))[0]
    assert leaf0.size == 1 and maj[leaf0[0]] == 0.0

    # sigma <= kappa at random points.
    rng = np.random.default_rng(5)
    pts = rng.uniform(-1.0, 1.0, size=(4096, 3)).astype(np.float32)
    sig_a = media_tools.eval_points(bundle, ADAPTIVE_IDX, pts)
    node, _ = current.locate_reference(pts)
    assert (sig_a <= maj[node][:, None]).all()
    sig_d = media_tools.eval_points(bundle, DENSE_IDX, pts)
    assert (sig_d <= bundle.read_majorant(DENSE_IDX)).all()


# ----------------------------------------------------------------------------- 3. No transfers


def test_step_no_realloc_no_host_transfers(device: spy.Device) -> None:
    bundle = make_param_bundle(device)
    opt = GPUVolumeOptimizer(bundle, lr=LR, max_value=MAX_VALUE)
    assert opt.volume_indices == [0, DENSE_IDX, ADAPTIVE_IDX]
    bundle.grid_grad_buffer.copy_from_numpy(make_step_grads(bundle, 0))

    def identities():
        return [
            bundle.volume_buffer,
            bundle.grid_data_buffer,
            bundle.grid_grad_buffer,
            bundle.nodes_buffer,
            opt.moment1_buffer,
            opt.moment2_buffer,
        ]

    before = identities()
    calls: list[str] = []

    # Spy on every Python-visible host<->device transfer, allocation and host sync.
    with pytest.MonkeyPatch.context() as m:
        for cls, name in [
            (spy.Buffer, "to_numpy"),
            (spy.Buffer, "copy_from_numpy"),
            (spy.Buffer, "to_torch"),
            (spy.CommandEncoder, "upload_buffer_data"),
            (spy.Device, "create_buffer"),
            (spy.Device, "wait"),
        ]:
            orig = getattr(cls, name)

            def wrapper(self, *args, _orig=orig, _label=f"{cls.__name__}.{name}", **kwargs):
                calls.append(_label)
                return _orig(self, *args, **kwargs)

            m.setattr(cls, name, wrapper)
        for _ in range(3):
            opt.step()
        recorded = list(calls)
        bundle.grid_data_buffer.to_numpy()  # positive control: the spies are live
        assert calls[len(recorded) :] == ["Buffer.to_numpy"]
    assert recorded == [], f"step() performed host transfers / allocations: {recorded}"
    assert all(a is b for a, b in zip(identities(), before))
    assert opt.t == 3

    # set_params writes in place: same buffers, optimizer state kept.
    vals = np.full(bundle.volumes[ADAPTIVE_IDX].bricks.shape, 0.5, dtype=np.float32)
    bundle.set_params(ADAPTIVE_IDX, vals)
    assert all(a is b for a, b in zip(identities(), before))
    np.testing.assert_array_equal(bundle.read_params(ADAPTIVE_IDX), vals)
    _, _, maj = bundle.read_nodes(ADAPTIVE_IDX)
    np.testing.assert_array_equal(maj, bundle.volumes[ADAPTIVE_IDX].majorants_reference())

    # A re-upload is detected: warning, fresh state.
    bundle.upload()
    with pytest.warns(RuntimeWarning, match="re-uploaded"):
        opt.step()
    assert opt.t == 1
    assert opt.moment1_buffer is not before[4]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        opt.step()
    assert opt.t == 2


# ----------------------------------------------------------------------------- 4. Convergence

CONV_RES = 32
CONV_INIT = 0.35
CONV_ROOTS = (2, 2, 2)


def _conv_volumes(device: spy.Device, kind: str, target: np.ndarray):
    kw = dict(num_views=4, width=24, height=24)
    if kind == "dense":
        return make_multiview_scene(device, np.full_like(target, CONV_INIT), **kw)[2]
    if kind == "uniform":
        # Negative tol / empty_eps: full tree, every root refined to depth 1 (64 leaves).
        adaptive = dict(root_dims=CONV_ROOTS, max_depth=1, tol=-1.0, empty_eps=-1.0)
        vols = make_multiview_scene(device, np.full_like(target, CONV_INIT), adaptive=adaptive, **kw)[2]
        assert vols.volumes[0].stats()["leaves_per_depth"] == [0, 64]
        return vols
    if kind == "oracle":
        adaptive = dict(root_dims=CONV_ROOTS, max_depth=1, tol=0.1, empty_eps=1e-3)
        vols = make_multiview_scene(device, target, adaptive=adaptive, **kw)[2]
        st = vols.volumes[0].stats()
        assert st["n_empty"] > 0 and st["n_interior"] > 0, st
        vols.set_params(0, np.full_like(vols.volumes[0].bricks, CONV_INIT))
        return vols
    raise ValueError(kind)


@pytest.mark.parametrize("kind", ["dense", "uniform", "oracle"])
def test_gpu_inverse_rendering_convergence(device: spy.Device, kind: str) -> None:
    """test09-style multi-view reconstruction with GPUVolumeOptimizer."""
    target_grid = make_procedural_cloud_grid(resolution=CONV_RES, channels=1)
    scene, cameras, target_vols = make_multiview_scene(device, target_grid, num_views=4, width=24, height=24)
    opt_vols = _conv_volumes(device, kind, target_grid)

    integ = PRBVolpathSMIntegrator.quad(device, max_depth=4, gradient_samples_per_segment=4)
    targets = [integ.render(scene, cam, target_vols, spp=128, seed=10 + i) for i, cam in enumerate(cameras)]
    opt = GPUVolumeOptimizer(opt_vols, lr=0.12, min_value=0.0, max_value=5.0)

    def eval_mse() -> float:
        errs = [
            float(np.mean((integ.render(scene, cam, opt_vols, spp=64, seed=999 + i) - tgt) ** 2))
            for i, (cam, tgt) in enumerate(zip(cameras, targets))
        ]
        return float(np.mean(errs))

    loss_before = eval_mse()
    for it in range(35):
        opt_vols.zero_grad()
        for v_idx, (cam, tgt) in enumerate(zip(cameras, targets)):
            pred = integ.render(scene, cam, opt_vols, spp=8, seed=it * 100 + v_idx)
            dL = (2.0 / pred.size) * (pred - tgt) / len(cameras)
            integ.render_backward(
                scene,
                cam,
                opt_vols,
                dL,
                spp=8,
                seed=50_000 + it * 100 + v_idx,
                alt_seed=90_000 + it * 100 + v_idx,
                zero_grad=False,
            )
        opt.step()
    loss_after = eval_mse()
    print(f"{kind}: loss {loss_before:.4e} -> {loss_after:.4e} ({loss_after / loss_before:.3f})")
    assert loss_after < 0.35 * loss_before, (
        f"GPU inverse optimization ({kind}) failed to converge: before={loss_before:.4e}, after={loss_after:.4e}"
    )
