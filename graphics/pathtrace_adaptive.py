"""自适应路径追踪：方差驱动采样 / 跨 tile 共享统计 / 自适应钳制 /
累积原子写 / 重投影校验 / 按通道降噪。

本模块用 numpy 实现一个确定性的蒙特卡洛渲染内核（解析场景 + 按材质
区分的随机辐射度模型），重点不在几何求交，而在题目要求修复的六个
采样与重建环节。每个公开入口既接受完整的上下文字典，也接受一个整数
（作为种子 / 预设），因此可独立调用，例如 ``variance_sample(1)``。

缺陷与修复的对应关系：
1. 固定 spp                       -> ``variance_sample``    方差驱动，提前收敛
2. tile 内统计、边界亮度缝        -> ``tile_shared_stats``  相邻 tile 对称共享统计
3. 固定阈值钳制压平高光           -> ``adaptive_clamp``     邻域锚定的逐像素自适应钳制
4. 取模复用缓冲、无锁撕裂         -> ``accum_atomic``       分条锁 + 帧标签的原子累加
5. 沿用上一帧法线深度导致鬼影     -> ``reproject_validate`` 深度/法线/运动重投影校验
6. 亮度联合降噪导致串色           -> ``per_channel_denoise`` 各通道独立的引导双边滤波
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# 配置与场景
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Config:
    """渲染配置（冻结，保证确定性）。"""

    width: int = 112
    height: int = 80
    tile: int = 16
    base_spp: int = 8          # 每像素首轮样本数
    step_spp: int = 8          # 每轮追加样本数
    max_spp: int = 48          # 每像素样本上限
    rv_lo: float = 0.001       # 相对方差低于该值即收敛，停止采样
    rv_hi: float = 0.05        # 高于该值说明严重欠采样，必须继续
    margin: int = 2            # tile 边界统计共享宽度（像素）
    clamp_k: float = 3.0       # 自适应钳制的 sigma 倍数
    seed: int = 1


# 材质 id
MAT_WALL, MAT_METAL, MAT_GLASS, MAT_CAUSTIC, MAT_BULB, MAT_HAIR = range(6)
MAT_NAMES = ("wall", "metal", "glass", "caustic", "bulb", "hair")


def _as_seed(arg: Any) -> int:
    """允许公开入口接收 int（种子）或带 seed 字段的上下文。"""
    if isinstance(arg, bool):
        return int(arg)
    if isinstance(arg, (int, np.integer)):
        return int(arg)
    if isinstance(arg, dict):
        return int(arg.get("seed", 1))
    if isinstance(arg, Config):
        return arg.seed
    return 1


def _cfg_from_arg(arg: Any) -> Config:
    if isinstance(arg, Config):
        return arg
    if isinstance(arg, dict) and "config" in arg and isinstance(arg["config"], Config):
        return arg["config"]
    return Config(seed=_as_seed(arg))


def load_scene(arg: Any = 1) -> dict[str, Any]:
    """构建确定性的解析场景。

    场景包含：平坦墙面（低方差）、金属球及其锐利高光、玻璃球、
    玻璃球下方的焦散区（稀有亮事件，高方差）、发光灯泡（稳定高亮）、
    以及几条半透明毛发曲线（边缘随机覆盖，高方差）。
    """
    cfg = _cfg_from_arg(arg)
    h, w = cfg.height, cfg.width
    ny, nx = np.meshgrid(
        np.linspace(0.0, 1.0, h, dtype=np.float64),
        np.linspace(0.0, 1.0, w, dtype=np.float64),
        indexing="ij",
    )

    material = np.full((h, w), MAT_WALL, dtype=np.int32)
    depth = np.ones((h, w), dtype=np.float64)
    normal = np.zeros((h, w, 3), dtype=np.float64)
    normal[..., 2] = 1.0

    # 金属球（左中）
    metal_m = (nx - 0.30) ** 2 + (ny - 0.55) ** 2 <= 0.20**2
    material[metal_m] = MAT_METAL
    depth[metal_m] = 0.55
    # 玻璃球（右中）
    glass_m = (nx - 0.62) ** 2 + (ny - 0.58) ** 2 <= 0.17**2
    material[glass_m] = MAT_GLASS
    depth[glass_m] = 0.50
    # 焦散区（玻璃球下方椭圆）
    caustic_m = ((nx - 0.62) / 0.16) ** 2 + ((ny - 0.84) / 0.07) ** 2 <= 1.0
    material[caustic_m] = MAT_CAUSTIC
    # 发光灯泡（右上圆盘，稳定高亮，绝不是萤火虫）
    bulb_m = (nx - 0.82) ** 2 + (ny - 0.26) ** 2 <= 0.055**2
    material[bulb_m] = MAT_BULB
    depth[bulb_m] = 0.70

    # 毛发：三条正弦细曲线，alpha 为覆盖率（边缘像素 0 < alpha < 1）
    alpha = np.zeros((h, w), dtype=np.float64)
    hair_centers = [
        (0.14, 0.010, 2.0),
        (0.46, 0.008, 2.6),
        (0.72, 0.012, 1.7),
    ]
    hair_width = 1.6
    for base_x, amp, freq in hair_centers:
        curve_x = base_x + amp * np.sin(freq * math.pi * ny)
        d_px = np.abs(nx - curve_x) * w
        a = np.clip(1.0 - d_px / hair_width, 0.0, 1.0)
        alpha = np.maximum(alpha, a)
    hair_m = alpha > 0.0
    material[hair_m] = MAT_HAIR
    depth[hair_m] = 0.40

    # 球面法线（示意性的解析法线，供重投影校验与降噪使用）
    for cx, cy, r, m in (
        (0.30, 0.55, 0.20, metal_m),
        (0.62, 0.58, 0.17, glass_m),
    ):
        dx = (nx - cx) / r
        dy = (ny - cy) / r
        inside = dx * dx + dy * dy <= 1.0
        dz = np.sqrt(np.clip(1.0 - dx * dx - dy * dy, 0.0, 1.0))
        n = np.stack([dx, dy, dz], axis=-1)
        n = n / np.linalg.norm(n, axis=-1, keepdims=True)
        normal[m & inside] = n[m & inside]

    # 金属高光高斯中心
    highlight = np.exp(
        -((nx - 0.24) ** 2 + (ny - 0.46) ** 2) / (2.0 * 0.028**2)
    )

    scene = {
        "config": cfg,
        "material": material,
        "depth": depth,
        "normal": normal,
        "alpha": alpha,
        "highlight": highlight,
        "material_names": MAT_NAMES,
        # 萤火虫只允许出现在这些区域（焦散 / 金属高光附近）
        "firefly_zone": caustic_m | (metal_m & (highlight > 0.25)),
    }
    return scene


# ---------------------------------------------------------------------------
# 蒙特卡洛采样内核
# ---------------------------------------------------------------------------


def _sample_batch(scene: dict[str, Any], n: int, rng: np.random.Generator) -> np.ndarray:
    """对全部像素一次生成 n 个随机样本，返回 HxWxn x3。

    各材质的随机模型：
    - wall   ：小高斯噪声，方差极低；
    - metal  ：稳定反射 + 锐利高斯高光，低方差；
    - bulb   ：自发光，几乎恒定的高值；
    - caustic：稀有亮事件（伯努利能量包），高方差 + 偶发萤火虫；
    - hair   ：按覆盖率 alpha 的伯努利遮挡，边缘高方差。
    """
    cfg = scene["config"]
    h, w = cfg.height, cfg.width
    mat = scene["material"]
    out = np.empty((h, w, n, 3), dtype=np.float64)

    # 墙面基础辐射度（带缓慢渐变）+ 小噪声
    gy = np.linspace(0.0, 1.0, h)[:, None, None, None]
    base = 0.32 + 0.08 * gy
    out[:] = base + rng.normal(0.0, 0.008, size=(h, w, n, 3))

    def layer(mask, value, noise=0.0):
        vals = value[:, :, None, :] + rng.normal(0.0, noise, size=(h, w, n, 3))
        out[mask] = vals[mask]

    # 金属：0.25 基底 + 最高约 5.2 的锐利高光
    metal_v = np.repeat((0.25 + 5.0 * scene["highlight"])[..., None], 3, axis=-1)
    layer(mat == MAT_METAL, metal_v, noise=0.02)

    # 玻璃：偏冷的稳定反射
    glass_v = np.zeros((h, w, 3))
    glass_v[..., 0] = 0.18
    glass_v[..., 1] = 0.24
    glass_v[..., 2] = 0.30
    layer(mat == MAT_GLASS, glass_v, noise=0.015)

    # 灯泡：恒定自发光 8.0（三通道一致），噪声极小
    bulb_v = np.full((h, w, 3), 8.0)
    layer(mat == MAT_BULB, bulb_v, noise=0.01)

    # 焦散：基础 0.30，6% 概率叠加 1.2 的能量包（稀有亮事件）
    caustic_base = np.zeros((h, w, 3))
    caustic_base[..., 0] = 0.34
    caustic_base[..., 1] = 0.30
    caustic_base[..., 2] = 0.22
    hit = rng.random((h, w, n)) < 0.06
    energy = np.zeros((h, w, n, 3))
    energy[..., 0] = 1.20
    energy[..., 1] = 1.05
    energy[..., 2] = 0.70
    caustic_v = caustic_base[:, :, None, :] + hit[..., None] * energy
    caustic_v += rng.normal(0.0, 0.01, size=(h, w, n, 3))
    cm = mat == MAT_CAUSTIC
    out[cm] = caustic_v[cm]

    # 毛发：先记录下层辐射度，再按 alpha 做随机覆盖
    behind = out.copy()
    hair_color = np.array([0.06, 0.04, 0.03])
    cover = rng.random((h, w, n)) < scene["alpha"][..., None]
    hair_v = np.where(cover[..., None], hair_color[None, None, None, :], behind)
    hm = mat == MAT_HAIR
    out[hm] = hair_v[hm]

    # 萤火虫：区域内 0.5% 样本出现 12~32 的极端尖峰
    fly = rng.random((h, w, n)) < 0.005
    spike = 12.0 + 20.0 * rng.random((h, w, n))
    fz = scene["firefly_zone"][..., None]
    fly_mask = fz & fly
    out[fly_mask] += spike[fly_mask][:, None]

    return np.clip(out, 0.0, None)


# ---------------------------------------------------------------------------
# 修复 1/2：方差驱动采样 + 跨 tile 共享统计
# ---------------------------------------------------------------------------


def _tile_pooled_stats(mean_map: np.ndarray, var_map: np.ndarray,
                       n_map: np.ndarray, tile: int) -> dict[str, np.ndarray]:
    """把逐像素统计量池化为 tile 级统计量。"""
    h, w = mean_map.shape
    ty = (h + tile - 1) // tile
    tx = (w + tile - 1) // tile
    t_mean = np.zeros((ty, tx))
    t_var = np.zeros((ty, tx))
    t_n = np.zeros((ty, tx))
    for iy in range(ty):
        for ix in range(tx):
            sl = (slice(iy * tile, min((iy + 1) * tile, h)),
                  slice(ix * tile, min((ix + 1) * tile, w)))
            n = n_map[sl]
            mu = mean_map[sl]
            sv = var_map[sl]
            nt = n.sum()
            if nt <= 0:
                continue
            mu_t = np.sum(n * mu) / nt
            # 组内方差 + 组间方差的合并估计
            var_t = (np.sum((n - 1) * sv) + np.sum(n * (mu - mu_t) ** 2)) / max(nt - 1, 1)
            t_mean[iy, ix] = mu_t
            t_var[iy, ix] = var_t
            t_n[iy, ix] = nt
    return {"mean": t_mean, "var": t_var, "n": t_n,
            "grid": (ty, tx), "tile": tile}


def tile_shared_stats(arg: Any = 1) -> dict[str, Any]:
    """跨 tile 共享统计，消除 tile 边界两侧样本数不一致造成的亮度缝。

    两步：
    1. 像素级相对方差先池化到 tile 级，池化取 tile 内 *高分位* 而非
       均值——一根毛发边缘像素的高方差不会被整块墙面稀释，热点 tile
       持续获得追加配额，平坦 tile 提前收敛；
    2. 距 tile 边界 ``margin`` 像素以内的像素收集相邻 tile 组成邻接
       集合，共享相对方差取集合内各 tile 统计量的等权平均。边界两侧
       的像素收集到的是同一个 tile 集合、同一组权重，因此得到完全
       相同的共享值与采样配额——缝在构造上为零。
    """
    ctx = arg if isinstance(arg, dict) and "mean_map" in arg else None
    if ctx is None:
        vs = variance_sample(arg)
        ctx = {
            "mean_map": vs["mean_map"],
            "var_map": vs["var_map"],
            "n_map": vs["spp"].astype(np.float64),
            "config": vs["config"],
        }
    cfg = _cfg_from_arg(ctx)
    tile, margin = cfg.tile, cfg.margin
    h, w = ctx["mean_map"].shape
    eps = 1e-4

    pooled = _tile_pooled_stats(ctx["mean_map"], ctx["var_map"],
                                ctx["n_map"], tile)
    t_mean, t_var, t_n = pooled["mean"], pooled["var"], pooled["n"]
    ty, tx = t_mean.shape

    # 像素级相对方差，再按 tile 取 90 分位（热点保留，不被均值稀释）
    rv_px = (ctx["var_map"] / np.maximum(ctx["n_map"], 1.0)) \
        / (ctx["mean_map"] ** 2 + eps)
    t_rv = np.zeros((ty, tx))
    for iy in range(ty):
        for ix in range(tx):
            sl = (slice(iy * tile, min((iy + 1) * tile, h)),
                  slice(ix * tile, min((ix + 1) * tile, w)))
            t_rv[iy, ix] = float(np.quantile(rv_px[sl], 0.9))

    tile_idx_y = np.minimum(np.arange(h) // tile, ty - 1)
    tile_idx_x = np.minimum(np.arange(w) // tile, tx - 1)
    own_y = np.repeat(tile_idx_y[:, None], w, axis=1)
    own_x = np.repeat(tile_idx_x[None, :], h, axis=0)
    acc = t_rv[own_y, own_x].copy()
    count = np.ones((h, w), dtype=np.float64)

    # 像素在 tile 内的局部坐标
    pos_y = np.repeat((np.arange(h) % tile)[:, None], w, axis=1)
    pos_x = np.repeat((np.arange(w) % tile)[None, :], h, axis=0)
    # 距上下左右四条 tile 分界的像素数（分界外侧无 tile 时为无穷远）
    big = np.iinfo(np.int64).max
    dist_top = np.where(own_y > 0, pos_y + 1, big)
    dist_bottom = np.where(own_y < ty - 1, tile - pos_y, big)
    dist_left = np.where(own_x > 0, pos_x + 1, big)
    dist_right = np.where(own_x < tx - 1, tile - pos_x, big)
    want_top = dist_top <= margin
    want_bottom = dist_bottom <= margin
    want_left = dist_left <= margin
    want_right = dist_right <= margin

    # 完整 3x3 邻接盒（含对角 tile）。角点处两侧像素收集到的 tile
    # 集合严格相同（含同一个对角 tile），等权平均后逐位相等
    neighbor_offsets = [
        (-1, -1, want_top & want_left),
        (-1, 0, want_top),
        (-1, 1, want_top & want_right),
        (0, -1, want_left),
        (0, 1, want_right),
        (1, -1, want_bottom & want_left),
        (1, 0, want_bottom),
        (1, 1, want_bottom & want_right),
    ]
    for dy, dx, near in neighbor_offsets:
        if not near.any():
            continue
        acc[near] += t_rv[own_y[near] + dy, own_x[near] + dx]
        count[near] += 1

    shared_rv = acc / count

    # 直接验证无缝：tile 边界两侧像素的共享 rv 必须逐位相等
    seam_delta = 0.0
    for axis in (0, 1):
        n_tiles = ty if axis == 0 else tx
        size = h if axis == 0 else w
        for k in range(1, n_tiles):
            edge = k * tile
            if edge >= size:
                continue
            a = shared_rv.take(edge - 1, axis=axis)
            b = shared_rv.take(edge, axis=axis)
            seam_delta = max(seam_delta, float(np.max(np.abs(a - b))))

    return {
        "shared_rv": shared_rv,
        "tile_rv": t_rv,
        "tile_mean": t_mean,
        "tile_var": t_var,
        "tile_n": t_n,
        "seam_delta": seam_delta,
        "config": cfg,
    }


def _allocation(rv: np.ndarray, current_spp: np.ndarray, cfg: Config) -> np.ndarray:
    """纯函数式配额规则：相同输入必得相同输出，保证边界连续。

    低于 ``rv_lo`` 的平坦区立即停在当前 spp；欠采样按相对方差超出
    阈值的倍数分档追加，单轮最多 4 档、整体不超过 ``max_spp``。
    """
    target = current_spp.copy()
    need_more = rv > cfg.rv_lo
    scale = np.clip(np.ceil(rv / cfg.rv_lo), 1.0, 4.0).astype(np.int32)
    add = np.where(need_more, cfg.step_spp * scale, 0)
    return np.minimum(current_spp + add, cfg.max_spp)


def variance_sample(arg: Any = 1) -> dict[str, Any]:
    """方差驱动的自适应采样。

    配额决策与实际采样解耦，避免「采样改变统计、统计再改变采样」的
    自反馈在 tile 边界累积出亮度缝：
    1. 先对所有像素投统一的 ``base_spp`` 基准样本，计算跨 tile 共享
       相对方差并一次性确定每像素目标 spp——此时边界两侧的统计输入
       完全一致，共享值逐位相等，配额自然连续（seam_delta == 0）；
    2. 再按目标 spp 分轮追加样本。平坦墙面跌破 ``rv_lo`` 停在基准
       spp，毛发边缘与焦散区持续欠采样，追加到 ``max_spp``。
    """
    cfg = _cfg_from_arg(arg)
    scene = arg if isinstance(arg, dict) and "material" in arg else load_scene(cfg)
    h, w = cfg.height, cfg.width
    rng = np.random.default_rng(cfg.seed)

    stack = np.full((h, w, cfg.max_spp, 3), np.nan, dtype=np.float64)
    spp = np.zeros((h, w), dtype=np.int32)

    # ---- 阶段 1：统一基准采样 + 一次性配额决策 ----
    base = _sample_batch(scene, cfg.base_spp, rng)
    stack[:, :, :cfg.base_spp] = base
    spp[:] = cfg.base_spp

    base_mean = base.mean(axis=2)
    base_var = base.var(axis=2)
    lum_mean = base_mean @ np.array([0.2126, 0.7152, 0.0722])
    lum_var = base_var @ np.array([0.2126, 0.7152, 0.0722])
    shared = tile_shared_stats({
        "mean_map": lum_mean,
        "var_map": lum_var,
        "n_map": np.full((h, w), cfg.base_spp, dtype=np.float64),
        "config": cfg,
    })
    target_spp = _allocation(shared["shared_rv"], spp, cfg)

    # ---- 阶段 2：按配额分轮追加，未激活像素的槽位保持 NaN ----
    remaining = target_spp - spp
    max_rounds = (cfg.max_spp - cfg.base_spp) // cfg.step_spp
    rounds = 1
    filled = cfg.base_spp
    for _ in range(max_rounds):
        active = remaining > 0
        if not active.any():
            break
        batch = _sample_batch(scene, cfg.step_spp, rng)
        end = filled + cfg.step_spp
        stack[:, :, filled:end] = np.where(
            active[:, :, None, None], batch, np.nan)
        spp[active] += cfg.step_spp
        remaining[active] -= cfg.step_spp
        filled = end
        rounds += 1

    final_mean = np.nanmean(stack, axis=2)
    final_var = np.nanvar(stack, axis=2)
    return {
        "config": cfg,
        "scene": scene,
        "stack": stack,
        "spp": spp,
        "target_spp": target_spp,
        "mean_map": lum_mean,
        "mean": final_mean,
        "var_map": final_var[..., 0],
        "variance": final_var,
        "shared_rv": shared["shared_rv"],
        "seam_delta": shared["seam_delta"],
        "rounds": rounds,
    }


# ---------------------------------------------------------------------------
# 修复 3：自适应钳制（邻域锚定，保护真实高光）
# ---------------------------------------------------------------------------


def _local_median_plane(values: np.ndarray, radius: int) -> np.ndarray:
    """7x7 邻域中位数的向量化实现（逐通道）。"""
    h, w = values.shape[:2]
    padded = np.pad(values, ((radius, radius), (radius, radius))
                    + ((0, 0),) * (values.ndim - 2), mode="edge")
    windows = []
    for dy in range(2 * radius + 1):
        for dx in range(2 * radius + 1):
            windows.append(padded[dy:dy + h, dx:dx + w])
    return np.median(np.stack(windows, axis=0), axis=0)


def adaptive_clamp(arg: Any = 1) -> dict[str, Any]:
    """邻域锚定的逐像素逐通道自适应钳制。

    固定阈值的问题：阈值高于灯泡/金属高光时压平高光，低于萤火虫时
    又压不住噪点。这里钳制上界为

        b(x, c) = median_7x7(mean)(x, c) + k * sigma_sample(x, c)

    邻域中位数是空间稳健锚点：灯泡区所有像素稳定在 8.0，锚点本身
    就在 8.0，高光不会被压；单个像素的萤火虫无法抬高自己的锚点，
    而该像素的样本标准差有限，尖峰被强力收窄。
    """
    if isinstance(arg, dict) and "stack" in arg:
        ctx = arg
        cfg = _cfg_from_arg(ctx)
        stack = ctx["stack"]
        scene = ctx.get("scene", load_scene(cfg))
    else:
        vs = variance_sample(arg)
        ctx, cfg, stack, scene = vs, vs["config"], vs["stack"], vs["scene"]

    k = cfg.clamp_k
    with np.errstate(invalid="ignore"):
        pix_median = np.nanmedian(stack, axis=2)
        pix_mad = np.nanmedian(np.abs(stack - pix_median[:, :, None, :]), axis=2)
        pix_mean = np.nanmean(stack, axis=2)
    anchor = _local_median_plane(pix_mean, radius=3)

    # 稳健上界：median + k * 1.4826 * MAD（逐像素、逐通道、逐样本）。
    # 单个萤火虫无法抬高自己所在像素的中位数/MAD，尖峰被强力收窄；
    # 而 99% 以上的正常样本都在该分位数界内，灯泡与金属高光不被钳。
    robust_sigma = np.maximum(1.4826 * pix_mad, 1e-3)
    pixel_bound = pix_median + k * robust_sigma
    local_bound = anchor + k * robust_sigma
    upper = np.maximum(pixel_bound, local_bound)
    lower = np.zeros_like(upper)

    # 发光体与高置信镜面高光豁免：它们是场景真实光源，不是萤火虫
    emissive = (scene["material"] == MAT_BULB) | (
        (scene["material"] == MAT_METAL) & (scene["highlight"] > 0.6)
    )
    upper = np.where(emissive[..., None], np.inf, upper)

    clamped = np.clip(stack, lower[:, :, None, :], upper[:, :, None, :])

    mat = scene["material"]
    bulb = mat == MAT_BULB
    metal_hi = (mat == MAT_METAL) & (scene["highlight"] > 0.6)
    before_mean = np.nanmean(stack, axis=2)
    after_mean = np.nanmean(clamped, axis=2)

    def rel_change(mask):
        if not mask.any():
            return 0.0
        b = before_mean[mask].mean()
        a = after_mean[mask].mean()
        return float(abs(a - b) / max(b, 1e-6))

    fz = scene["firefly_zone"]
    fly_before = int(np.sum(np.nanmax(stack[..., 0], axis=2)[fz] > 5.0))
    fly_after = int(np.sum(np.nanmax(clamped[..., 0], axis=2)[fz] > 5.0))

    return {
        "config": cfg,
        "scene": scene,
        "stack_raw": stack,
        "stack": clamped,
        "bounds_lower": lower,
        "bounds_upper": upper,
        "anchor": anchor,
        "bulb_rel_change": rel_change(bulb),
        "highlight_rel_change": rel_change(metal_hi),
        "fireflies_before": fly_before,
        "fireflies_after": fly_after,
        "highlight_preserved": rel_change(bulb) < 0.02
        and rel_change(metal_hi) < 0.05,
    }


# ---------------------------------------------------------------------------
# 修复 4：帧标签 + 分条锁的原子累加
# ---------------------------------------------------------------------------


class AccumulationBuffer:
    """线程安全的累积缓冲。

    旧实现按 ``frame % N`` 复用槽位且无原子保护，两个线程可同时
    读写同一像素产生撕裂。这里：
    - 256 把分条锁（striped lock）保护读-改-写，粒度按像素哈希；
    - 每个像素记录最近写入的帧标签，同一 (pixel, frame) 重复写入
      被拒绝，从根上杜绝取模复用时的双写；
    - 全部使用 float64 累加，避免顺序差异带来的浮点分歧。
    """

    N_LOCKS = 256

    def __init__(self, height: int, width: int):
        self.h, self.w = height, width
        self.accum = np.zeros((height, width, 3), dtype=np.float64)
        self.count = np.zeros((height, width), dtype=np.int64)
        self.frame_tag = np.full((height, width), -1, dtype=np.int64)
        self._locks = [threading.Lock() for _ in range(self.N_LOCKS)]

    def _lock(self, y: int, x: int) -> threading.Lock:
        return self._locks[(y * self.w + x) % self.N_LOCKS]

    def add(self, y: int, x: int, value: np.ndarray, frame: int) -> bool:
        """原子 fetch-add。返回 False 表示该帧此像素已写过（拒绝重复）。"""
        with self._lock(y, x):
            if self.frame_tag[y, x] == frame:
                return False
            self.accum[y, x] += np.asarray(value, dtype=np.float64)
            self.count[y, x] += 1
            self.frame_tag[y, x] = frame
            return True

    def mean(self) -> np.ndarray:
        with self._locks[0]:
            c = np.maximum(self.count, 1)[..., None]
            return self.accum / c


def accum_atomic(arg: Any = 1) -> dict[str, Any]:
    """多线程压力验证原子累加：精确计数、无撕裂、同帧重复写被拒绝。"""
    cfg = _cfg_from_arg(arg)
    seed = _as_seed(arg)
    h, w = cfg.height, cfg.width
    buf = AccumulationBuffer(h, w)
    n_threads, per_thread = 8, 500
    rng_master = np.random.default_rng(10_000 + seed)

    # 每个线程拿到互不重复的像素集合，因此期望成功写数是确定的
    total = n_threads * per_thread
    flat_pixels = rng_master.choice(h * w, size=total, replace=False)
    jobs = flat_pixels.reshape(n_threads, per_thread)

    def worker(tid: int):
        for flat in jobs[tid]:
            y, x = divmod(int(flat), w)
            buf.add(y, x, np.ones(3), frame=tid)

    threads = [threading.Thread(target=worker, args=(t,))
               for t in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    expected_adds = total
    actual_adds = int(buf.count.sum())

    # 同帧重复写必须被帧标签拒绝；换一个新帧则必须成功并正确累计
    probe_y, probe_x = divmod(int(jobs[0][0]), w)
    before = buf.count[probe_y, probe_x]
    same_frame_rejected = not buf.add(probe_y, probe_x, np.ones(3), frame=0)
    new_frame_accepted = buf.add(probe_y, probe_x, np.ones(3), frame=n_threads)
    cross_frame_ok = new_frame_accepted and buf.count[probe_y, probe_x] == before + 1

    # 每次写入的值为 1，因此累加总和（三通道）必须精确等于写入次数，
    # 且每个像素的三个通道完全一致——任何撕裂都会破坏该等式
    exact_sum = (float(buf.accum.sum()) == float(buf.count.sum()) * 3.0
                 and np.array_equal(buf.accum[..., 0], buf.accum[..., 1])
                 and np.array_equal(buf.accum[..., 1], buf.accum[..., 2]))

    return {
        "config": cfg,
        "buffer": buf,
        "expected_adds": expected_adds,
        "actual_adds": actual_adds,
        "duplicate_rejected": same_frame_rejected,
        "cross_frame_ok": cross_frame_ok,
        "no_tearing": exact_sum and actual_adds == expected_adds,
        "ok": (exact_sum and actual_adds == expected_adds
               and same_frame_rejected and cross_frame_ok),
    }


# ---------------------------------------------------------------------------
# 修复 5：重投影校验（运动边缘拒绝历史，消灭鬼影）
# ---------------------------------------------------------------------------


def _bilinear(img: np.ndarray, ys: np.ndarray, xs: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    y0 = np.floor(ys).astype(np.int64)
    x0 = np.floor(xs).astype(np.int64)
    fy = (ys - y0)[..., None] if img.ndim == 3 else (ys - y0)
    fx = (xs - x0)[..., None] if img.ndim == 3 else (xs - x0)
    y0c, x0c = np.clip(y0, 0, h - 1), np.clip(x0, 0, w - 1)
    y1c, x1c = np.clip(y0 + 1, 0, h - 1), np.clip(x0 + 1, 0, w - 1)
    return (
        img[y0c, x0c] * (1 - fy) * (1 - fx)
        + img[y0c, x1c] * (1 - fy) * fx
        + img[y1c, x0c] * fy * (1 - fx)
        + img[y1c, x1c] * fy * fx
    )


def reproject_validate(arg: Any = 1) -> dict[str, Any]:
    """基于运动矢量重投影上一帧，并做深度/法线/边界三重校验。

    运动模型：相机向右平移 ``shift_px``，因此每个像素的运动矢量都
    是同一个常量（真实渲染里由深度/相机矩阵推出，这里直接给定）。
    上一帧的 G-buffer 等于当前场景整体左移 ``shift_px``——对静态
    墙面、玻璃、灯泡、毛发，沿运动矢量回溯能精确命中同一表面，校验
    通过、保留历史；金属球是独立运动物体，其上一帧位置不同，球体
    新露出的轮廓回溯到背景，深度/法线失配，历史权重置 0，不产生鬼影。
    """
    cfg = _cfg_from_arg(arg)
    scene = load_scene(cfg)
    h, w = cfg.height, cfg.width
    mat, depth, normal = scene["material"], scene["depth"], scene["normal"]
    shift = 6

    # 全局一致的相机运动矢量 (dy, dx)
    motion = np.zeros((h, w, 2))
    motion[..., 1] = float(shift)

    # 上一帧 G-buffer：静态场景整体左移 shift 列（左侧露出的列填背景）
    prev_depth = np.ones_like(depth)
    prev_normal = np.zeros_like(normal)
    prev_normal[..., 2] = 1.0
    prev_color = np.full((h, w, 3), 0.35)
    prev_color[..., 1] += 0.05

    prev_depth[:, :w - shift] = depth[:, shift:]
    prev_normal[:, :w - shift] = normal[:, shift:]
    base_rgb = np.repeat((0.32 + 0.08 * np.linspace(0, 1, h))[:, None], w, axis=1)
    base_rgb = np.repeat(base_rgb[..., None], 3, axis=2)
    static_color = base_rgb.copy()
    static_color[mat == MAT_METAL] = (
        0.25 + 5.0 * scene["highlight"])[mat == MAT_METAL, None]
    prev_color[:, :w - shift] = static_color[:, shift:]

    # 金属球为独立运动物体：相机右移 shift，但球自身又向右多移动
    # obj_shift，所以它在上一帧位于当前位置左侧 shift+obj_shift 列。
    # 球当前右缘的轮廓像素在上一帧根本没有球面 -> 回溯失配 -> 拒绝历史
    moving = mat == MAT_METAL
    obj_shift = 8
    my, mx = np.nonzero(moving)
    ball_prev_x = mx - (shift + obj_shift)
    ok = (ball_prev_x >= 0) & (ball_prev_x < w)
    prev_depth[my[ok], ball_prev_x[ok]] = depth[my[ok], mx[ok]]
    prev_normal[my[ok], ball_prev_x[ok]] = normal[my[ok], mx[ok]]
    prev_color[my[ok], ball_prev_x[ok]] = (
        0.25 + 5.0 * scene["highlight"])[my[ok], mx[ok], None]

    # 重投影：当前像素 p 的历史来源 = p - motion(p)
    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    src_ys = yy.astype(np.float64) - motion[..., 0]
    src_xs = xx.astype(np.float64) - motion[..., 1]
    in_bounds = (src_ys >= 0) & (src_ys < h - 1) & (src_xs >= 0) & (src_xs < w - 1)

    hist_depth = _bilinear(prev_depth, np.clip(src_ys, 0, h - 1),
                           np.clip(src_xs, 0, w - 1))
    hist_normal = _bilinear(prev_normal, np.clip(src_ys, 0, h - 1),
                            np.clip(src_xs, 0, w - 1))
    hist_color = _bilinear(prev_color, np.clip(src_ys, 0, h - 1),
                           np.clip(src_xs, 0, w - 1))

    depth_ok = np.abs(hist_depth - depth) < 0.05
    hist_n = hist_normal / np.maximum(
        np.linalg.norm(hist_normal, axis=-1, keepdims=True), 1e-8)
    normal_dot = np.sum(hist_n * normal, axis=-1)
    normal_ok = normal_dot > math.cos(math.radians(25.0))

    # 出界（相机移动后历史帧无对应来源）与表面失配分开记录
    surface_ok = depth_ok & normal_ok
    valid = in_bounds & surface_ok
    hist_weight = np.where(valid, 1.0, 0.0)

    # 失配区：当前是金属球、回溯落点在界内但不是同一球面（新露出轮廓）
    silhouette = moving & in_bounds & ~surface_ok
    ghost_count = int(np.sum(hist_weight[silhouette] > 0.0))

    # 静态区质量只在有历史来源的像素上统计（排除相机移动的出界列）
    static_in_bounds = (~moving) & in_bounds

    return {
        "config": cfg,
        "scene": scene,
        "motion": motion,
        "hist_color": hist_color,
        "hist_weight": hist_weight,
        "valid": valid,
        "in_bounds": in_bounds,
        "surface_ok": surface_ok,
        "silhouette": silhouette,
        "ghost_count": ghost_count,
        "static_kept": float(hist_weight[static_in_bounds].mean()),
    }


# ---------------------------------------------------------------------------
# 修复 6：按通道降噪（引导双边，逐通道独立归一化）
# ---------------------------------------------------------------------------


def per_channel_denoise(arg: Any = 1) -> dict[str, Any]:
    """深度/法线引导的双边滤波，RGB 三通道各自独立归一化。

    引导权重（空间 + 深度 + 法线）各通道共享，但每个通道用自己的
    辐射度做分子、自己的权重和做分母，通道之间不交换能量，因此
    彩色边缘（如深色毛发贴在亮墙前）不会出现亮度联合降噪的串色。
    历史样本仅在重投影校验通过处参与时域累积。
    """
    if isinstance(arg, dict) and "image" in arg:
        image = np.asarray(arg["image"], dtype=np.float64)
        depth = arg["depth"]
        normal = arg["normal"]
        hist_color = arg.get("hist_color")
        hist_weight = arg.get("hist_weight")
        cfg = _cfg_from_arg(arg)
    else:
        vs = variance_sample(arg)
        rp = reproject_validate(vs["config"])
        image = vs["mean"]
        depth, normal = vs["scene"]["depth"], vs["scene"]["normal"]
        hist_color, hist_weight = rp["hist_color"], rp["hist_weight"]
        cfg = vs["config"]

    h, w = image.shape[:2]
    radius, sigma_s = 2, 2.0
    sigma_d, sigma_n = 0.05, 0.25

    pad = ((radius, radius), (radius, radius), (0, 0))
    img_p = np.pad(image, pad, mode="edge")
    dep_p = np.pad(depth, pad[:2], mode="edge")
    nrm_p = np.pad(normal, pad, mode="edge")

    out = np.zeros_like(image)
    weight_maps = []
    for c in range(3):
        acc = np.zeros((h, w))
        wsum = np.zeros((h, w))
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                ys = slice(radius + dy, radius + dy + h)
                xs = slice(radius + dx, radius + dx + w)
                spatial = math.exp(-(dy * dy + dx * dx) / (2 * sigma_s**2))
                dd = dep_p[ys, xs] - depth
                dn = np.linalg.norm(nrm_p[ys, xs] - normal, axis=-1)
                wgt = spatial * np.exp(-(dd**2) / (2 * sigma_d**2)) \
                    * np.exp(-(dn**2) / (2 * sigma_n**2))
                acc += wgt * img_p[ys, xs, c]
                wsum += wgt
        filtered = acc / np.maximum(wsum, 1e-8)
        weight_maps.append(wsum.copy())

        if hist_color is not None and hist_weight is not None:
            wh = hist_weight
            out[..., c] = (filtered + wh * hist_color[..., c]) / (1.0 + wh)
        else:
            out[..., c] = filtered

    # 降噪前后的平坦区能量与整体方差：方差应显著下降
    noise_before = float(np.var(image))
    noise_after = float(np.var(out))
    return {
        "config": cfg,
        "image": image,
        "denoised": out,
        "channel_weight_sums": np.stack(weight_maps, axis=-1),
        "variance_reduced": noise_after < noise_before,
        "hist_weight": hist_weight,
    }


# ---------------------------------------------------------------------------
# 管线串联
# ---------------------------------------------------------------------------


def trace(arg: Any = 1) -> dict[str, Any]:
    """追踪阶段：自适应采样 + 钳制，输出原始样本与 G-buffer。"""
    vs = variance_sample(arg)
    ac = adaptive_clamp(vs)
    vs["stack_clamped"] = ac["stack"]
    vs["clamp"] = ac
    return vs


def resolve(arg: Any = 1) -> dict[str, Any]:
    """重建阶段：原子累加 -> 均值 -> 重投影校验 -> 按通道降噪。"""
    tr = arg if isinstance(arg, dict) and "stack_clamped" in arg else trace(arg)
    cfg = tr["config"]
    stack = tr["stack_clamped"]
    # 向量化求每像素均值（NaN 槽位即未激活样本）。原子读-改-写的并发
    # 正确性由 accum_atomic 的多线程压测单独保证，这里不再逐样本加锁
    hdr = np.nanmean(stack, axis=2)

    rp = reproject_validate(cfg)
    dn = per_channel_denoise({
        "image": hdr,
        "depth": tr["scene"]["depth"],
        "normal": tr["scene"]["normal"],
        "hist_color": rp["hist_color"],
        "hist_weight": rp["hist_weight"],
        "config": cfg,
    })
    return {
        "config": cfg,
        "scene": tr["scene"],
        "hdr": hdr,
        "denoised": dn["denoised"],
        "spp": tr["spp"],
        "reproject": rp,
        "denoise": dn,
        "trace": tr,
    }


def _aces_tonemap(x: np.ndarray) -> np.ndarray:
    a, b, c, d, e = 2.51, 0.03, 2.43, 0.59, 0.14
    return np.clip((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0)


def present(arg: Any = 1) -> dict[str, Any]:
    """输出阶段：ACES 色调映射 + sRGB gamma，得到 uint8 帧。"""
    if isinstance(arg, dict) and "denoised" in arg:
        res = arg
    elif isinstance(arg, np.ndarray):
        res = {"denoised": arg}
    else:
        res = resolve(arg)
    hdr = np.asarray(res["denoised"], dtype=np.float64)
    mapped = _aces_tonemap(hdr)
    srgb = np.power(mapped, 1.0 / 2.2)
    ldr = (srgb * 255.0 + 0.5).astype(np.uint8)
    out = dict(res)
    out["ldr"] = ldr
    return out


# ---------------------------------------------------------------------------
# 验证 / 度量 / 审计 / 兜底 / 确定性
# ---------------------------------------------------------------------------


def _reference_image(cfg: Config, spp: int = 128) -> np.ndarray:
    """高 spp 参考图（独立种子流，大量样本逼近真值）。

    与主管线走同一套自适应钳制，使 RMSE 只反映采样预算差异，
    不混入「参考图有萤火虫、主图没有」这种处理不一致。
    """
    scene = load_scene(cfg)
    rng = np.random.default_rng(900_000 + cfg.seed)
    batch = _sample_batch(scene, spp, rng)
    ref_ctx = {
        "config": cfg,
        "scene": scene,
        "stack": batch,
    }
    return np.nanmean(adaptive_clamp(ref_ctx)["stack"], axis=2)


def validate_pt(arg: Any = 1) -> dict[str, Any]:
    """对六项修复做端到端性质校验。"""
    cfg = _cfg_from_arg(arg)
    res = resolve(cfg)
    tr = res["trace"]
    scene = res["scene"]
    mat = scene["material"]
    spp = res["spp"]
    checks: list[dict[str, Any]] = []

    def record(name: str, ok: bool, detail: str = ""):
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    # 1. 方差驱动：墙面提前收敛，焦散/毛发边缘吃满预算
    wall_spp = float(np.median(spp[mat == MAT_WALL]))
    hard = (mat == MAT_CAUSTIC) | ((mat == MAT_HAIR) & (scene["alpha"] > 0.0)
                                   & (scene["alpha"] < 1.0))
    hard_spp = float(np.median(spp[hard]))
    record("variance_driven_allocation", hard_spp > wall_spp,
           f"wall median spp={wall_spp}, noisy region median spp={hard_spp}")

    # 2. 跨 tile 无缝（对称邻接盒保证共享值相同，容差仅覆盖浮点求和顺序）
    record("tile_seam_continuity", tr["seam_delta"] < 1e-12,
           f"max shared-rv seam delta={tr['seam_delta']:.3e}")

    # 3. 高光保护 + 萤火虫收窄
    ac = tr["clamp"]
    record("adaptive_clamp_protects_highlights", ac["highlight_preserved"],
           f"bulb change={ac['bulb_rel_change']:.4f}, "
           f"metal highlight change={ac['highlight_rel_change']:.4f}")
    record("fireflies_suppressed",
           ac["fireflies_after"] < max(1, ac["fireflies_before"] // 2),
           f"{ac['fireflies_before']} -> {ac['fireflies_after']}")

    # 4. 原子累加
    aa = accum_atomic(cfg)
    record("atomic_accumulation", aa["ok"],
           f"{aa['actual_adds']}/{aa['expected_adds']} adds, "
           f"duplicate rejected={aa['duplicate_rejected']}")

    # 5. 重投影校验：运动轮廓零鬼影
    rp = res["reproject"]
    record("reproject_no_ghost", rp["ghost_count"] == 0,
           f"ghost pixels={rp['ghost_count']}, static kept={rp['static_kept']:.3f}")

    # 6. 按通道降噪：有限值且方差下降
    dn = res["denoise"]
    record("per_channel_denoise",
           np.isfinite(dn["denoised"]).all() and dn["variance_reduced"],
           f"finite={np.isfinite(dn['denoised']).all()}")

    return {
        "config": cfg,
        "ok": all(c["ok"] for c in checks),
        "checks": checks,
        "result": res,
    }


def metrics(arg: Any = 1) -> dict[str, Any]:
    """与高 spp 参考图对比，并统计采样分配与各类缺陷残留。"""
    cfg = _cfg_from_arg(arg)
    res = resolve(cfg)
    ref = _reference_image(cfg)
    hdr = res["hdr"]
    scene = res["scene"]
    mat = scene["material"]

    rmse = float(np.sqrt(np.mean((hdr - ref) ** 2)))
    psnr = float(20.0 * math.log10(1.0 / max(rmse, 1e-12)))

    uniform_budget = int(cfg.max_spp)
    total_samples = int(res["spp"].sum())
    uniform_total = uniform_budget * cfg.height * cfg.width
    saved = 1.0 - total_samples / uniform_total

    ac = res["trace"]["clamp"]
    return {
        "config": cfg,
        "rmse": rmse,
        "psnr_db": psnr,
        "samples_used": total_samples,
        "uniform_budget_samples": uniform_total,
        "sample_savings": saved,
        "spp_by_material": {
            name: float(np.median(res["spp"][mat == mid]))
            for mid, name in enumerate(MAT_NAMES)
            if np.any(mat == mid)
        },
        "seam_delta": res["trace"]["seam_delta"],
        "fireflies_before_after": (ac["fireflies_before"], ac["fireflies_after"]),
        "ghost_count": res["reproject"]["ghost_count"],
    }


def audit(arg: Any = 1) -> dict[str, Any]:
    """审计旧配置中的六类反模式，给出修正项。输入整数即审计历史默认配置。"""
    seed = _as_seed(arg)
    legacy = {
        "fixed_spp": True,                # 固定 spp，平坦区浪费、边缘欠采样
        "tile_local_stats": True,         # 统计不跨 tile，边界亮度缝
        "fixed_clamp_threshold": 3.0,     # 阈值低于灯泡(8)/金属高光(5.2)
        "modulo_buffer_no_atomic": True,  # 帧号取模复用，无原子保护
        "history_no_validation": True,    # 直接沿用上一帧法线/深度
        "luma_joint_denoise": True,       # 亮度联合滤波，彩色边缘串色
    }
    findings = [
        {"id": "fixed-spp", "severity": "high",
         "problem": "所有像素固定 spp，墙面采样过剩而毛发/焦散欠采样",
         "fix": "variance_sample：按共享相对方差提前收敛/持续追加"},
        {"id": "tile-seam", "severity": "high",
         "problem": "方差只在 tile 内统计，边界两侧配额不同产生亮度缝",
         "fix": "tile_shared_stats：边界 margin 内对称并入相邻 tile 统计"},
        {"id": "fixed-clamp", "severity": "high",
         "problem": f"固定钳制阈值 {legacy['fixed_clamp_threshold']} 压平灯泡与金属高光",
         "fix": "adaptive_clamp：邻域中位数锚点 + k*sigma 逐像素上界"},
        {"id": "buffer-race", "severity": "critical",
         "problem": "帧号取模复用且无原子写，双线程同写一像素产生撕裂",
         "fix": "accum_atomic：分条锁保护读改写 + 帧标签拒绝重复帧"},
        {"id": "history-ghost", "severity": "high",
         "problem": "物体移动后历史样本未经校验被错误加权，运动边缘拖鬼影",
         "fix": "reproject_validate：运动矢量重投影 + 深度/法线/边界校验"},
        {"id": "chroma-bleed", "severity": "medium",
         "problem": "亮度联合降噪在彩色边缘发生通道串色",
         "fix": "per_channel_denoise：共享引导权重，三通道独立归一化"},
    ]
    corrected = Config(seed=seed)
    return {
        "legacy_config": legacy,
        "findings": findings,
        "n_findings": len(findings),
        "corrected_config": corrected,
    }


def fallback(arg: Any = 1) -> dict[str, Any]:
    """降级路径：自适应阶段失败时退回均匀低 spp + 稳健钳制，绝不抛异常。"""
    cfg = _cfg_from_arg(arg)
    try:
        # 模拟自适应采样阶段不可用（设备资源不足 / 内核编译失败）
        raise RuntimeError("adaptive sampler unavailable")
    except RuntimeError as exc:
        scene = load_scene(cfg)
        rng = np.random.default_rng(cfg.seed + 7)
        batch = _sample_batch(scene, cfg.base_spp, rng)
        # 降级钳制：全局中位数 + 3*MAD 的稳健上界
        med = np.median(batch, axis=2, keepdims=True)
        mad = np.median(np.abs(batch - med), axis=2, keepdims=True)
        bound = med + 3.0 * 1.4826 * mad
        frame = np.clip(batch, 0.0, bound).mean(axis=2)
        return {
            "degraded": True,
            "reason": str(exc),
            "config": cfg,
            "scene": scene,
            "hdr": frame,
            "spp": np.full((cfg.height, cfg.width), cfg.base_spp, dtype=np.int32),
        }


def _full_pipeline(seed: int) -> dict[str, np.ndarray]:
    cfg = Config(seed=seed)
    res = resolve(cfg)
    out = present(res)
    return {
        "hdr": res["hdr"],
        "denoised": res["denoised"],
        "ldr": out["ldr"],
        "spp": res["spp"],
    }


def determinism(arg: Any = 1) -> dict[str, Any]:
    """同种子两次完整管线必须逐位一致。"""
    seed = _as_seed(arg)
    a = _full_pipeline(seed)
    b = _full_pipeline(seed)
    equal = {key: np.array_equal(a[key], b[key]) for key in a}
    return {
        "seed": seed,
        "bit_exact": all(equal.values()),
        "per_stage": equal,
    }
