"""六项修复的领域性质回归测试。

契约测试只保证入口返回非 None；这里固化题目列出的每个缺陷对应
修复后必须成立的不变量，防止回归。
"""

import numpy as np

import graphics.pathtrace_adaptive as mod


def test_variance_driven_allocation():
    """平坦墙面提前收敛，毛发边缘/焦散等高方差区吃满更多样本。"""
    vs = mod.variance_sample(1)
    cfg = vs["config"]
    scene = vs["scene"]
    mat = scene["material"]
    spp = vs["spp"]

    wall = float(np.median(spp[mat == mod.MAT_WALL]))
    hard = (mat == mod.MAT_CAUSTIC) | (
        (mat == mod.MAT_HAIR) & (scene["alpha"] > 0) & (scene["alpha"] < 1)
    )
    hard_spp = float(np.median(spp[hard]))

    assert wall == cfg.base_spp            # 墙面停在基准 spp
    assert hard_spp > wall                 # 高方差区获得追加配额
    assert hard_spp <= cfg.max_spp
    # 总样本数严格低于均匀 max_spp 预算
    assert int(spp.sum()) < cfg.max_spp * cfg.height * cfg.width


def test_tile_shared_stats_seam_continuity():
    """tile 边界两侧的共享统计量必须（浮点容差内）逐位相等。"""
    cfg = mod.Config()
    scene = mod.load_scene(cfg)
    rng = np.random.default_rng(cfg.seed)
    batch = mod._sample_batch(scene, cfg.base_spp, rng)
    mean = batch.mean(axis=2)
    var = batch.var(axis=2)
    lum = mean @ np.array([0.2126, 0.7152, 0.0722])
    lv = var @ np.array([0.2126, 0.7152, 0.0722])
    sh = mod.tile_shared_stats({
        "mean_map": lum,
        "var_map": lv,
        "n_map": np.full((cfg.height, cfg.width), cfg.base_spp),
        "config": cfg,
    })
    assert sh["seam_delta"] < 1e-12

    # 对称邻接盒：边界两侧像素的共享 rv 直接相等
    rv = sh["shared_rv"]
    tile = cfg.tile
    for axis in (0, 1):
        n_tiles = rv.shape[axis] // tile
        for k in range(1, n_tiles):
            edge = k * tile
            a = np.take(rv, edge - 1, axis=axis)
            b = np.take(rv, edge, axis=axis)
            assert np.allclose(a, b, atol=1e-12)


def test_adaptive_clamp_protects_highlights_and_suppresses_fireflies():
    """灯泡/金属高光零损伤，萤火虫被收窄到正常辐射度量级。"""
    ac = mod.adaptive_clamp(1)
    scene = ac["scene"]

    # 发光体与高置信镜面高光被豁免，均值不变
    assert ac["bulb_rel_change"] == 0.0
    assert ac["highlight_rel_change"] == 0.0

    # 萤火虫数量大幅下降，且残留尖峰不超过正常量级的 2 倍
    assert ac["fireflies_after"] <= max(1, ac["fireflies_before"] // 10)
    stack = ac["stack"]
    mat = scene["material"]
    fz = scene["firefly_zone"]
    residual = np.nanmax(stack[..., 0], axis=2)[fz]
    assert residual.max() < 10.0


def test_accum_atomic_thread_safety():
    """多线程并发写：计数精确、无撕裂、同帧重复写被拒、跨帧正常累计。"""
    aa = mod.accum_atomic(1)
    assert aa["actual_adds"] == aa["expected_adds"]
    assert aa["no_tearing"]
    assert aa["duplicate_rejected"]
    assert aa["cross_frame_ok"]
    assert aa["ok"]


def test_reproject_rejects_motion_silhouette():
    """运动轮廓的历史样本必须被拒绝，静态墙面保留历史，零鬼影像素。"""
    rp = mod.reproject_validate(1)
    assert rp["ghost_count"] == 0
    # 轮廓像素历史权重全部置 0
    assert np.all(rp["hist_weight"][rp["silhouette"]] == 0.0)
    # 出界（相机移动无历史来源）与表面失配是两类不同拒绝
    assert rp["in_bounds"].shape == rp["surface_ok"].shape
    # 静态墙面（法线恒定的背景）在有历史来源处全部通过校验
    scene = rp["scene"]
    wall = (scene["material"] == mod.MAT_WALL) & rp["in_bounds"]
    assert rp["hist_weight"][wall].mean() > 0.95
    # 确实存在被拒绝的运动轮廓，证明校验起了作用
    assert rp["silhouette"].sum() > 0


def test_per_channel_denoise_no_cross_channel_bleed():
    """按通道独立性：零能量通道不会因其他通道有信号而凭空产生能量。

    亮度联合滤波用同一个亮度权重归一化所有通道，红区原本为 0 的蓝
    通道会被注入能量（串色）；按通道独立归一化则严格保持为 0。
    边缘处允许空间混合，但混合只发生在同一通道内部。
    """
    h = w = 12
    image = np.zeros((h, w, 3))
    image[:, :6, 0] = 1.0          # 左半纯红
    image[:, 6:, 2] = 1.0          # 右半纯蓝
    depth = np.ones((h, w))
    normal = np.zeros((h, w, 3))
    normal[..., 2] = 1.0
    out = mod.per_channel_denoise({
        "image": image, "depth": depth, "normal": normal,
        "config": mod.Config(),
    })
    denoised = out["denoised"]

    # 红区内部（远离蓝区、滤波半径之外）：蓝通道严格保持 0
    assert denoised[2:10, 0:3, 2].max() < 1e-12
    # 蓝区内部：红通道严格保持 0
    assert denoised[2:10, 9:12, 0].max() < 1e-12
    # 边缘处即便发生空间混合，也只是同通道能量，通道总量守恒
    assert abs(denoised[..., 0].sum() - image[..., 0].sum()) < 1e-10
    assert abs(denoised[..., 2].sum() - image[..., 2].sum()) < 1e-10
    assert out["variance_reduced"]
    assert np.isfinite(denoised).all()


def test_validate_pt_all_green():
    """端到端六项性质检查整体通过。"""
    assert mod.validate_pt(1)["ok"]


def test_determinism_bit_exact():
    """同种子两次完整管线逐位一致。"""
    d = mod.determinism(1)
    assert d["bit_exact"]
    assert all(d["per_stage"].values())


def test_fallback_degrades_without_raising():
    """自适应阶段失败时降级路径返回有效帧，不抛异常。"""
    fb = mod.fallback(1)
    assert fb["degraded"]
    assert np.isfinite(fb["hdr"]).all()
    assert (fb["spp"] == mod.Config().base_spp).all()


def test_pipeline_present_outputs_uint8_frame():
    """完整管线产出合法的 0..255 uint8 显示帧。"""
    out = mod.present(1)
    ldr = out["ldr"]
    assert ldr.dtype == np.uint8
    assert ldr.ndim == 3 and ldr.shape[2] == 3
    assert ldr.min() >= 0 and ldr.max() <= 255
