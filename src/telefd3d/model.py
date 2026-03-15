from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import GridSpec3D, SimulationConfig3D


AIR = np.int8(0)
INTERIOR = np.int8(1)
H_BOUNDARY = np.int8(2)
VL_BOUNDARY = np.int8(3)
VR_BOUNDARY = np.int8(4)
VF_BOUNDARY = np.int8(5)
VB_BOUNDARY = np.int8(6)
OUTER_TRANSITION = np.int8(7)
INNER_TRANSITION = np.int8(8)


@dataclass(frozen=True)
class Model3D:
    bx: np.ndarray
    by: np.ndarray
    bz: np.ndarray
    mu_xy: np.ndarray
    mu_xz: np.ndarray
    mu_yz: np.ndarray
    eta_xx_x: np.ndarray
    eta_xx_y: np.ndarray
    eta_xx_z: np.ndarray
    eta_yy_x: np.ndarray
    eta_yy_y: np.ndarray
    eta_yy_z: np.ndarray
    eta_zz_x: np.ndarray
    eta_zz_y: np.ndarray
    eta_zz_z: np.ndarray
    surface_idx: np.ndarray
    receiver_x_idx: np.ndarray
    receiver_y_idx: int
    receiver_z_idx: np.ndarray
    source_z_idx: int
    delay_steps: np.ndarray
    category: np.ndarray
    approximation_note: str


def _harmonic2(a: float, b: float) -> float:
    if a <= 0.0 or b <= 0.0:
        return 0.0
    return 2.0 * a * b / (a + b)


def _harmonic4(a: float, b: float, c: float, d: float) -> float:
    if a <= 0.0 or b <= 0.0 or c <= 0.0 or d <= 0.0:
        return 0.0
    return 4.0 / (1.0 / a + 1.0 / b + 1.0 / c + 1.0 / d)


def build_surface_flat(grid: GridSpec3D) -> np.ndarray:
    return np.zeros((grid.nx_total, grid.ny_total), dtype=np.int64)


def build_surface_topography_extruded(cfg: SimulationConfig3D, grid: GridSpec3D) -> np.ndarray:
    x_phys = np.linspace(0.0, cfg.width_x_km, grid.nx_phys, dtype=np.float64)
    x_center = 0.5 * cfg.width_x_km
    sigma_x = max(cfg.width_x_km / (2.5 + cfg.topo_cycles_x), 1.0e-6)
    gaussian_ridge = np.exp(-0.5 * ((x_phys - x_center) / sigma_x) ** 2)
    depth_km = cfg.topo_mean_depth_km + cfg.topo_amplitude_km * gaussian_ridge
    max_depth_km = max(0.0, cfg.depth_km - 2.0 * grid.dz_m / 1_000.0)
    depth_km = np.clip(depth_km, 0.0, max_depth_km)
    depth_idx_phys = np.rint(depth_km * 1_000.0 / grid.dz_m).astype(np.int64)

    surface_line = np.zeros(grid.nx_total, dtype=np.int64)
    surface_line[grid.x0 : grid.x1] = depth_idx_phys
    surface_line[: grid.x0] = depth_idx_phys[0]
    surface_line[grid.x1 :] = depth_idx_phys[-1]

    surface_idx = np.repeat(surface_line[:, None], grid.ny_total, axis=1)
    return surface_idx


def build_surface_topography_xy(cfg: SimulationConfig3D, grid: GridSpec3D) -> np.ndarray:
    x_phys = np.linspace(0.0, cfg.width_x_km, grid.nx_phys, dtype=np.float64)
    y_phys = np.linspace(0.0, cfg.width_y_km, grid.ny_phys, dtype=np.float64)
    x_center = 0.5 * cfg.width_x_km
    y_center = 0.5 * cfg.width_y_km
    sigma_x = max(cfg.width_x_km / (2.5 + cfg.topo_cycles_x), 1.0e-6)
    sigma_y = max(cfg.width_y_km / (2.5 + cfg.topo_cycles_y), 1.0e-6)
    x_term = ((x_phys - x_center) / sigma_x)[:, None] ** 2
    y_term = ((y_phys - y_center) / sigma_y)[None, :] ** 2
    gaussian_hill = np.exp(-0.5 * (x_term + y_term))
    depth_km = (
        cfg.topo_mean_depth_km
        + cfg.topo_mean_depth_y_bias_km
        + cfg.topo_amplitude_km * gaussian_hill
        + cfg.topo_amplitude_y_km * gaussian_hill
    )

    max_depth_km = max(0.0, cfg.depth_km - 2.0 * grid.dz_m / 1_000.0)
    depth_km = np.clip(depth_km, 0.0, max_depth_km)
    depth_idx_phys = np.rint(depth_km * 1_000.0 / grid.dz_m).astype(np.int64)

    surface_idx = np.zeros((grid.nx_total, grid.ny_total), dtype=np.int64)
    surface_idx[grid.x0 : grid.x1, grid.y0 : grid.y1] = depth_idx_phys

    surface_idx[: grid.x0, grid.y0 : grid.y1] = depth_idx_phys[0:1, :]
    surface_idx[grid.x1 :, grid.y0 : grid.y1] = depth_idx_phys[-1:, :]
    surface_idx[:, : grid.y0] = surface_idx[:, grid.y0 : grid.y0 + 1]
    surface_idx[:, grid.y1 :] = surface_idx[:, grid.y1 - 1 : grid.y1]
    return surface_idx


def classify_grid_points(surface_idx: np.ndarray, grid: GridSpec3D) -> np.ndarray:
    nx, ny = surface_idx.shape
    nz = grid.nz_total
    category = np.full((nx, ny, nz), INTERIOR, dtype=np.int8)

    for i in range(nx):
        for j in range(ny):
            s = int(surface_idx[i, j])
            if s > 0:
                category[i, j, :s] = AIR

    for i in range(nx):
        for j in range(ny):
            s = int(surface_idx[i, j])
            for k in range(s, nz):
                air_u = (k == 0) or (k - 1 < surface_idx[i, j])
                air_l = False if i == 0 else k < surface_idx[i - 1, j]
                air_r = False if i == nx - 1 else k < surface_idx[i + 1, j]
                air_f = False if j == 0 else k < surface_idx[i, j - 1]
                air_b = False if j == ny - 1 else k < surface_idx[i, j + 1]
                lateral_count = int(air_l) + int(air_r) + int(air_f) + int(air_b)

                if air_u and lateral_count == 0:
                    category[i, j, k] = H_BOUNDARY
                elif air_u:
                    category[i, j, k] = OUTER_TRANSITION
                elif lateral_count == 0:
                    category[i, j, k] = INTERIOR
                elif lateral_count > 1:
                    category[i, j, k] = INNER_TRANSITION
                elif air_l:
                    category[i, j, k] = VL_BOUNDARY
                elif air_r:
                    category[i, j, k] = VR_BOUNDARY
                elif air_f:
                    category[i, j, k] = VF_BOUNDARY
                else:
                    category[i, j, k] = VB_BOUNDARY
    return category


def build_plane_source_delay_steps(cfg: SimulationConfig3D, grid: GridSpec3D) -> np.ndarray:
    x_km = np.arange(grid.nx_total, dtype=np.float64) * grid.dx_m / 1_000.0
    y_km = np.arange(grid.ny_total, dtype=np.float64) * grid.dy_m / 1_000.0
    x_mid = 0.5 * (x_km[0] + x_km[-1])
    y_mid = 0.5 * (y_km[0] + y_km[-1])

    theta = np.deg2rad(cfg.incident_theta_from_z_deg)
    azimuth = np.deg2rad(cfg.incident_azimuth_deg)
    if cfg.layer_interface_depth_km is not None and cfg.source_depth_km > cfg.layer_interface_depth_km:
        vp_km_s = cfg.lower_vp_m_s / 1_000.0
    else:
        vp_km_s = cfg.vp_m_s / 1_000.0

    px_s_per_km = np.sin(theta) * np.cos(azimuth) / max(vp_km_s, 1e-9)
    py_s_per_km = np.sin(theta) * np.sin(azimuth) / max(vp_km_s, 1e-9)
    delay_s = px_s_per_km * (x_km[:, None] - x_mid) + py_s_per_km * (y_km[None, :] - y_mid)
    delay_s -= delay_s.min()
    return np.rint(delay_s / grid.dt_s).astype(np.int64)


def build_source_z_index(cfg: SimulationConfig3D, grid: GridSpec3D, surface_idx: np.ndarray) -> int:
    source_depth_cells = max(1, int(round(cfg.source_depth_km * 1_000.0 / grid.dz_m)))
    min_below_surface = int(surface_idx.max()) + 2
    if cfg.layer_interface_depth_km is not None:
        interface_cells = int(round(cfg.layer_interface_depth_km * 1_000.0 / grid.dz_m))
        source_depth_cells = max(source_depth_cells, interface_cells + 2)
    return int(min(max(source_depth_cells, min_below_surface), grid.nz_phys - 2))


def build_surface_receivers(grid: GridSpec3D, surface_idx: np.ndarray) -> tuple[np.ndarray, int, np.ndarray]:
    receiver_x_idx = np.arange(grid.nx_total, dtype=np.int64)
    receiver_y_idx = int(grid.nby + grid.ny_phys // 2)
    receiver_z_idx = np.clip(surface_idx[:, receiver_y_idx], 0, grid.nz_total - 2).astype(np.int64)
    return receiver_x_idx, receiver_y_idx, receiver_z_idx


def _build_center_material(cfg: SimulationConfig3D, grid: GridSpec3D, surface_idx: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lam0 = cfg.rho_kg_m3 * (cfg.vp_m_s**2 - 2.0 * cfg.vs_m_s**2)
    mu0 = cfg.rho_kg_m3 * cfg.vs_m_s**2
    b0 = 1.0 / cfg.rho_kg_m3
    lam1 = cfg.lower_rho_kg_m3 * (cfg.lower_vp_m_s**2 - 2.0 * cfg.lower_vs_m_s**2)
    mu1 = cfg.lower_rho_kg_m3 * cfg.lower_vs_m_s**2
    b1 = 1.0 / cfg.lower_rho_kg_m3

    lam = np.full((grid.nx_total, grid.ny_total, grid.nz_total), lam0, dtype=np.float64)
    mu = np.full((grid.nx_total, grid.ny_total, grid.nz_total), mu0, dtype=np.float64)
    b = np.full((grid.nx_total, grid.ny_total, grid.nz_total), b0, dtype=np.float64)

    if cfg.layer_interface_depth_km is not None:
        interface_idx = int(round(cfg.layer_interface_depth_km * 1_000.0 / grid.dz_m))
        interface_idx = min(max(interface_idx, 1), grid.nz_total - 1)
        lam[:, :, interface_idx:] = lam1
        mu[:, :, interface_idx:] = mu1
        b[:, :, interface_idx:] = b1

    for i in range(grid.nx_total):
        for j in range(grid.ny_total):
            s = int(surface_idx[i, j])
            if s > 0:
                lam[i, j, :s] = 0.0
                mu[i, j, :s] = 0.0
                b[i, j, :s] = 0.0
    return lam, mu, b


def _build_pm_parameters(
    lam: np.ndarray,
    mu: np.ndarray,
    b: np.ndarray,
    category: np.ndarray,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    nx, ny, nz = lam.shape
    eps = 1.0e-12

    bx = np.zeros((nx - 1, ny, nz), dtype=np.float64)
    for i in range(nx - 1):
        for j in range(ny):
            for k in range(nz):
                bx[i, j, k] = _harmonic2(b[i, j, k], b[i + 1, j, k])

    by = np.zeros((nx, ny - 1, nz), dtype=np.float64)
    for i in range(nx):
        for j in range(ny - 1):
            for k in range(nz):
                by[i, j, k] = _harmonic2(b[i, j, k], b[i, j + 1, k])

    bz = np.zeros((nx, ny, nz - 1), dtype=np.float64)
    for i in range(nx):
        for j in range(ny):
            for k in range(nz - 1):
                bz[i, j, k] = _harmonic2(b[i, j, k], b[i, j, k + 1])

    mu_xy = np.zeros((nx - 1, ny - 1, nz), dtype=np.float64)
    for i in range(nx - 1):
        for j in range(ny - 1):
            for k in range(nz):
                mu_xy[i, j, k] = _harmonic4(mu[i, j, k], mu[i + 1, j, k], mu[i, j + 1, k], mu[i + 1, j + 1, k])

    mu_xz = np.zeros((nx - 1, ny, nz - 1), dtype=np.float64)
    for i in range(nx - 1):
        for j in range(ny):
            for k in range(nz - 1):
                mu_xz[i, j, k] = _harmonic4(mu[i, j, k], mu[i + 1, j, k], mu[i, j, k + 1], mu[i + 1, j, k + 1])

    mu_yz = np.zeros((nx, ny - 1, nz - 1), dtype=np.float64)
    for i in range(nx):
        for j in range(ny - 1):
            for k in range(nz - 1):
                mu_yz[i, j, k] = _harmonic4(mu[i, j, k], mu[i, j + 1, k], mu[i, j, k + 1], mu[i, j + 1, k + 1])

    eta_xx_x = np.zeros((nx, ny, nz), dtype=np.float64)
    eta_xx_y = np.zeros((nx, ny, nz), dtype=np.float64)
    eta_xx_z = np.zeros((nx, ny, nz), dtype=np.float64)
    eta_yy_x = np.zeros((nx, ny, nz), dtype=np.float64)
    eta_yy_y = np.zeros((nx, ny, nz), dtype=np.float64)
    eta_yy_z = np.zeros((nx, ny, nz), dtype=np.float64)
    eta_zz_x = np.zeros((nx, ny, nz), dtype=np.float64)
    eta_zz_y = np.zeros((nx, ny, nz), dtype=np.float64)
    eta_zz_z = np.zeros((nx, ny, nz), dtype=np.float64)

    solid = category != AIR
    eta_xx_x[solid] = lam[solid] + 2.0 * mu[solid]
    eta_xx_y[solid] = lam[solid]
    eta_xx_z[solid] = lam[solid]
    eta_yy_x[solid] = lam[solid]
    eta_yy_y[solid] = lam[solid] + 2.0 * mu[solid]
    eta_yy_z[solid] = lam[solid]
    eta_zz_x[solid] = lam[solid]
    eta_zz_y[solid] = lam[solid]
    eta_zz_z[solid] = lam[solid] + 2.0 * mu[solid]

    alpha = np.zeros((nx, ny, nz), dtype=np.float64)
    beta = np.zeros((nx, ny, nz), dtype=np.float64)
    denom = lam + 2.0 * mu + eps
    alpha[solid] = 2.0 * mu[solid] * (lam[solid] + mu[solid]) / denom[solid]
    beta[solid] = 2.0 * lam[solid] * mu[solid] / denom[solid]

    h_mask = category == H_BOUNDARY
    eta_xx_x[h_mask] = alpha[h_mask]
    eta_xx_y[h_mask] = beta[h_mask]
    eta_xx_z[h_mask] = 0.0
    eta_yy_x[h_mask] = beta[h_mask]
    eta_yy_y[h_mask] = alpha[h_mask]
    eta_yy_z[h_mask] = 0.0
    eta_zz_x[h_mask] = 0.0
    eta_zz_y[h_mask] = 0.0
    eta_zz_z[h_mask] = 0.0

    vlvr_mask = (category == VL_BOUNDARY) | (category == VR_BOUNDARY)
    eta_xx_x[vlvr_mask] = 0.0
    eta_xx_y[vlvr_mask] = 0.0
    eta_xx_z[vlvr_mask] = 0.0
    eta_yy_x[vlvr_mask] = 0.0
    eta_yy_y[vlvr_mask] = alpha[vlvr_mask]
    eta_yy_z[vlvr_mask] = beta[vlvr_mask]
    eta_zz_x[vlvr_mask] = 0.0
    eta_zz_y[vlvr_mask] = beta[vlvr_mask]
    eta_zz_z[vlvr_mask] = alpha[vlvr_mask]

    vfvb_mask = (category == VF_BOUNDARY) | (category == VB_BOUNDARY)
    eta_xx_x[vfvb_mask] = alpha[vfvb_mask]
    eta_xx_y[vfvb_mask] = 0.0
    eta_xx_z[vfvb_mask] = beta[vfvb_mask]
    eta_yy_x[vfvb_mask] = 0.0
    eta_yy_y[vfvb_mask] = 0.0
    eta_yy_z[vfvb_mask] = 0.0
    eta_zz_x[vfvb_mask] = beta[vfvb_mask]
    eta_zz_y[vfvb_mask] = 0.0
    eta_zz_z[vfvb_mask] = alpha[vfvb_mask]

    outer_mask = category == OUTER_TRANSITION
    eta_xx_x[outer_mask] = 0.0
    eta_xx_y[outer_mask] = 0.0
    eta_xx_z[outer_mask] = 0.0
    eta_yy_x[outer_mask] = 0.0
    eta_yy_y[outer_mask] = 0.0
    eta_yy_z[outer_mask] = 0.0
    eta_zz_x[outer_mask] = 0.0
    eta_zz_y[outer_mask] = 0.0
    eta_zz_z[outer_mask] = 0.0

    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                cat = category[i, j, k]
                if cat == H_BOUNDARY:
                    if i < nx - 1 and bx[i, j, k] > 0.0:
                        bx[i, j, k] *= 2.0
                    if j < ny - 1 and by[i, j, k] > 0.0:
                        by[i, j, k] *= 2.0
                    if i < nx - 1 and k < nz - 1 and mu_xz[i, j, k] > 0.0:
                        mu_xz[i, j, k] *= 2.0
                    if j < ny - 1 and k < nz - 1 and mu_yz[i, j, k] > 0.0:
                        mu_yz[i, j, k] *= 2.0
                elif cat == VL_BOUNDARY or cat == VR_BOUNDARY:
                    if j < ny - 1 and by[i, j, k] > 0.0:
                        by[i, j, k] *= 2.0
                    if k < nz - 1 and bz[i, j, k] > 0.0:
                        bz[i, j, k] *= 2.0
                    if i < nx - 1 and j < ny - 1 and mu_xy[i, j, k] > 0.0:
                        mu_xy[i, j, k] *= 2.0
                    if i < nx - 1 and k < nz - 1 and mu_xz[i, j, k] > 0.0:
                        mu_xz[i, j, k] *= 2.0
                elif cat == VF_BOUNDARY or cat == VB_BOUNDARY:
                    if i < nx - 1 and bx[i, j, k] > 0.0:
                        bx[i, j, k] *= 2.0
                    if k < nz - 1 and bz[i, j, k] > 0.0:
                        bz[i, j, k] *= 2.0
                    if i < nx - 1 and j < ny - 1 and mu_xy[i, j, k] > 0.0:
                        mu_xy[i, j, k] *= 2.0
                    if j < ny - 1 and k < nz - 1 and mu_yz[i, j, k] > 0.0:
                        mu_yz[i, j, k] *= 2.0
                elif cat == OUTER_TRANSITION:
                    if i < nx - 1 and bx[i, j, k] > 0.0:
                        bx[i, j, k] *= 2.0
                    if j < ny - 1 and by[i, j, k] > 0.0:
                        by[i, j, k] *= 2.0
                    if k < nz - 1 and bz[i, j, k] > 0.0:
                        bz[i, j, k] *= 2.0
                    if i < nx - 1 and j < ny - 1 and mu_xy[i, j, k] > 0.0:
                        mu_xy[i, j, k] *= 0.5
                    if i < nx - 1 and k < nz - 1 and mu_xz[i, j, k] > 0.0:
                        mu_xz[i, j, k] *= 0.5
                    if j < ny - 1 and k < nz - 1 and mu_yz[i, j, k] > 0.0:
                        mu_yz[i, j, k] *= 0.5
                elif cat == INNER_TRANSITION:
                    if i < nx - 1 and bx[i, j, k] > 0.0:
                        bx[i, j, k] *= 2.0
                    if j < ny - 1 and by[i, j, k] > 0.0:
                        by[i, j, k] *= 2.0
                    if k < nz - 1 and bz[i, j, k] > 0.0:
                        bz[i, j, k] *= 2.0

    return (
        bx,
        by,
        bz,
        mu_xy,
        mu_xz,
        mu_yz,
        eta_xx_x,
        eta_xx_y,
        eta_xx_z,
        eta_yy_x,
        eta_yy_y,
        eta_yy_z,
        eta_zz_x,
        eta_zz_y,
        eta_zz_z,
    )


def build_model(cfg: SimulationConfig3D, grid: GridSpec3D, case_name: str) -> Model3D:
    if case_name == "flat":
        surface_idx = build_surface_flat(grid)
        approximation_note = (
            "Flat free surface handled by PM-style constitutive-parameter redefinition "
            "on a second-order 3D staggered grid, with CPML on the side and bottom boundaries."
        )
    elif case_name == "topography":
        surface_idx = build_surface_topography_extruded(cfg, grid)
        approximation_note = (
            "Topography is represented on a regular grid as a smooth Gaussian ridge extruded along y. "
            "Boundary coefficients are redefined in a Cao2018-style PM workflow with "
            "a simplified 3D transition-zone classification."
        )
    elif case_name == "topography_xy":
        surface_idx = build_surface_topography_xy(cfg, grid)
        approximation_note = (
            "Topography varies in both x and y as a smooth elliptical Gaussian hill on a regular Cartesian grid. "
            "Boundary coefficients are redefined in a Cao2018-style PM workflow with "
            "a simplified 3D transition-zone classification."
        )
    else:
        raise ValueError(f"Unsupported case_name: {case_name}")

    lam, mu, b = _build_center_material(cfg, grid, surface_idx)
    category = classify_grid_points(surface_idx, grid)
    (
        bx,
        by,
        bz,
        mu_xy,
        mu_xz,
        mu_yz,
        eta_xx_x,
        eta_xx_y,
        eta_xx_z,
        eta_yy_x,
        eta_yy_y,
        eta_yy_z,
        eta_zz_x,
        eta_zz_y,
        eta_zz_z,
    ) = _build_pm_parameters(lam, mu, b, category)
    receiver_x_idx, receiver_y_idx, receiver_z_idx = build_surface_receivers(grid, surface_idx)
    source_z_idx = build_source_z_index(cfg, grid, surface_idx)
    delay_steps = build_plane_source_delay_steps(cfg, grid)

    return Model3D(
        bx=bx,
        by=by,
        bz=bz,
        mu_xy=mu_xy,
        mu_xz=mu_xz,
        mu_yz=mu_yz,
        eta_xx_x=eta_xx_x,
        eta_xx_y=eta_xx_y,
        eta_xx_z=eta_xx_z,
        eta_yy_x=eta_yy_x,
        eta_yy_y=eta_yy_y,
        eta_yy_z=eta_yy_z,
        eta_zz_x=eta_zz_x,
        eta_zz_y=eta_zz_y,
        eta_zz_z=eta_zz_z,
        surface_idx=surface_idx,
        receiver_x_idx=receiver_x_idx,
        receiver_y_idx=receiver_y_idx,
        receiver_z_idx=receiver_z_idx,
        source_z_idx=source_z_idx,
        delay_steps=delay_steps,
        category=category,
        approximation_note=approximation_note,
    )
