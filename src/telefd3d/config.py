from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class SimulationConfig3D:
    width_x_km: float = 10.0
    width_y_km: float = 10.0
    depth_km: float = 6.0
    vp_m_s: float = 3200.0
    vs_m_s: float = 1850.0
    rho_kg_m3: float = 2400.0
    layer_interface_depth_km: float | None = None
    lower_vp_m_s: float = 3800.0
    lower_vs_m_s: float = 2200.0
    lower_rho_kg_m3: float = 2550.0
    f0_hz: float = 0.35
    tmax_s: float = 20.0
    incident_theta_from_z_deg: float = 20.0
    incident_azimuth_deg: float = 30.0
    source_scale: float = 4.0e5
    source_depth_km: float = 2.0
    dx_m: float = 125.0
    dy_m: float = 125.0
    dz_m: float = 125.0
    cfl: float = 0.22
    n_snapshots: int = 40
    pml_cells_x: int = 8
    pml_cells_y: int = 8
    pml_cells_z: int = 8
    pml_reflect_coeff: float = 1.0e-6
    pml_power: int = 2
    pml_kappa_max: float = 1.0
    topo_amplitude_km: float = 0.8
    topo_mean_depth_km: float = 0.8
    topo_cycles_x: float = 1.5
    topo_amplitude_y_km: float = 0.35
    topo_mean_depth_y_bias_km: float = 0.0
    topo_cycles_y: float = 1.0


@dataclass(frozen=True)
class GridSpec3D:
    dx_m: float
    dy_m: float
    dz_m: float
    dt_s: float
    nt: int
    nx_phys: int
    ny_phys: int
    nz_phys: int
    nbx: int
    nby: int
    nbz: int
    nx_total: int
    ny_total: int
    nz_total: int

    @property
    def x0(self) -> int:
        return self.nbx

    @property
    def x1(self) -> int:
        return self.nbx + self.nx_phys

    @property
    def y0(self) -> int:
        return self.nby

    @property
    def y1(self) -> int:
        return self.nby + self.ny_phys

    @property
    def z0(self) -> int:
        return 0

    @property
    def z1(self) -> int:
        return self.nz_phys


def max_vp_m_s(cfg: SimulationConfig3D) -> float:
    return max(float(cfg.vp_m_s), float(cfg.lower_vp_m_s))


def build_grid(cfg: SimulationConfig3D) -> GridSpec3D:
    width_x_m = cfg.width_x_km * 1_000.0
    width_y_m = cfg.width_y_km * 1_000.0
    depth_m = cfg.depth_km * 1_000.0

    nx_phys = max(8, int(math.ceil(width_x_m / cfg.dx_m)))
    ny_phys = max(8, int(math.ceil(width_y_m / cfg.dy_m)))
    nz_phys = max(8, int(math.ceil(depth_m / cfg.dz_m)))

    nbx = max(4, int(cfg.pml_cells_x))
    nby = max(4, int(cfg.pml_cells_y))
    nbz = max(4, int(cfg.pml_cells_z))

    nx_total = nx_phys + 2 * nbx
    ny_total = ny_phys + 2 * nby
    nz_total = nz_phys + nbz

    vmax = max_vp_m_s(cfg)
    dt_stable = cfg.cfl * min(cfg.dx_m, cfg.dy_m, cfg.dz_m) / (math.sqrt(3.0) * vmax)
    nt = max(320, int(math.ceil(cfg.tmax_s / dt_stable)))
    dt_s = cfg.tmax_s / nt

    return GridSpec3D(
        dx_m=float(cfg.dx_m),
        dy_m=float(cfg.dy_m),
        dz_m=float(cfg.dz_m),
        dt_s=dt_s,
        nt=nt,
        nx_phys=nx_phys,
        ny_phys=ny_phys,
        nz_phys=nz_phys,
        nbx=nbx,
        nby=nby,
        nbz=nbz,
        nx_total=nx_total,
        ny_total=ny_total,
        nz_total=nz_total,
    )
