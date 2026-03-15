from __future__ import annotations

import numpy as np
from numba import jit


@jit(nopython=True, cache=True)
def _run_fd_3d_cpml_core(
    bx: np.ndarray,
    by: np.ndarray,
    bz: np.ndarray,
    mu_xy: np.ndarray,
    mu_xz: np.ndarray,
    mu_yz: np.ndarray,
    eta_xx_x: np.ndarray,
    eta_xx_y: np.ndarray,
    eta_xx_z: np.ndarray,
    eta_yy_x: np.ndarray,
    eta_yy_y: np.ndarray,
    eta_yy_z: np.ndarray,
    eta_zz_x: np.ndarray,
    eta_zz_y: np.ndarray,
    eta_zz_z: np.ndarray,
    receiver_y_idx: int,
    receiver_z_idx: np.ndarray,
    delay_steps: np.ndarray,
    wav: np.ndarray,
    a_x_center: np.ndarray,
    b_x_center: np.ndarray,
    kappa_x_center: np.ndarray,
    a_x_half: np.ndarray,
    b_x_half: np.ndarray,
    kappa_x_half: np.ndarray,
    a_y_center: np.ndarray,
    b_y_center: np.ndarray,
    kappa_y_center: np.ndarray,
    a_y_half: np.ndarray,
    b_y_half: np.ndarray,
    kappa_y_half: np.ndarray,
    a_z_center: np.ndarray,
    b_z_center: np.ndarray,
    kappa_z_center: np.ndarray,
    a_z_half: np.ndarray,
    b_z_half: np.ndarray,
    kappa_z_half: np.ndarray,
    dx: float,
    dy: float,
    dz: float,
    dt: float,
    source_z_idx: int,
    n_snapshots: int,
    snap_vz: np.ndarray,
    seismo_vz: np.ndarray,
    snap_it: np.ndarray,
) -> None:
    nt = wav.shape[0]
    nx, ny, nz = eta_xx_x.shape

    vx = np.zeros((nx - 1, ny, nz))
    vy = np.zeros((nx, ny - 1, nz))
    vz = np.zeros((nx, ny, nz - 1))

    sxx = np.zeros((nx, ny, nz))
    syy = np.zeros((nx, ny, nz))
    szz = np.zeros((nx, ny, nz))
    sxy = np.zeros((nx - 1, ny - 1, nz))
    sxz = np.zeros((nx - 1, ny, nz - 1))
    syz = np.zeros((nx, ny - 1, nz - 1))

    memo_dvx_x = np.zeros((nx, ny, nz))
    memo_dvy_y = np.zeros((nx, ny, nz))
    memo_dvz_z = np.zeros((nx, ny, nz))

    memo_dvx_y = np.zeros((nx - 1, ny - 1, nz))
    memo_dvy_x = np.zeros((nx - 1, ny - 1, nz))
    memo_dvx_z = np.zeros((nx - 1, ny, nz - 1))
    memo_dvz_x = np.zeros((nx - 1, ny, nz - 1))
    memo_dvy_z = np.zeros((nx, ny - 1, nz - 1))
    memo_dvz_y = np.zeros((nx, ny - 1, nz - 1))

    memo_dsxx_x = np.zeros((nx - 1, ny, nz))
    memo_dsxy_y = np.zeros((nx - 1, ny, nz))
    memo_dsxz_z = np.zeros((nx - 1, ny, nz))
    memo_dsxy_x = np.zeros((nx, ny - 1, nz))
    memo_dsyy_y = np.zeros((nx, ny - 1, nz))
    memo_dsyz_z = np.zeros((nx, ny - 1, nz))
    memo_dsxz_x = np.zeros((nx, ny, nz - 1))
    memo_dsyz_y = np.zeros((nx, ny, nz - 1))
    memo_dszz_z = np.zeros((nx, ny, nz - 1))

    n_snapshots = max(1, n_snapshots)
    t_step = max(1, nt // n_snapshots)
    snap_ind = 0

    for it in range(nt):
        for i in range(nx):
            for j in range(ny):
                for k in range(nz):
                    if (
                        eta_xx_x[i, j, k] == 0.0
                        and eta_xx_y[i, j, k] == 0.0
                        and eta_xx_z[i, j, k] == 0.0
                        and eta_yy_x[i, j, k] == 0.0
                        and eta_yy_y[i, j, k] == 0.0
                        and eta_yy_z[i, j, k] == 0.0
                        and eta_zz_x[i, j, k] == 0.0
                        and eta_zz_y[i, j, k] == 0.0
                        and eta_zz_z[i, j, k] == 0.0
                    ):
                        continue

                    dvx_dx = 0.0
                    dvy_dy = 0.0
                    dvz_dz = 0.0

                    if i > 0 and i < nx - 1:
                        dvx_dx = (vx[i, j, k] - vx[i - 1, j, k]) / dx
                    if j > 0 and j < ny - 1:
                        dvy_dy = (vy[i, j, k] - vy[i, j - 1, k]) / dy
                    if k > 0 and k < nz - 1:
                        dvz_dz = (vz[i, j, k] - vz[i, j, k - 1]) / dz

                    memo_dvx_x[i, j, k] = b_x_half[i] * memo_dvx_x[i, j, k] + a_x_half[i] * dvx_dx
                    memo_dvy_y[i, j, k] = b_y_half[j] * memo_dvy_y[i, j, k] + a_y_half[j] * dvy_dy
                    memo_dvz_z[i, j, k] = b_z_half[k] * memo_dvz_z[i, j, k] + a_z_half[k] * dvz_dz

                    dvx_dx = dvx_dx / kappa_x_half[i] + memo_dvx_x[i, j, k]
                    dvy_dy = dvy_dy / kappa_y_half[j] + memo_dvy_y[i, j, k]
                    dvz_dz = dvz_dz / kappa_z_half[k] + memo_dvz_z[i, j, k]

                    sxx[i, j, k] += dt * (
                        eta_xx_x[i, j, k] * dvx_dx
                        + eta_xx_y[i, j, k] * dvy_dy
                        + eta_xx_z[i, j, k] * dvz_dz
                    )
                    syy[i, j, k] += dt * (
                        eta_yy_x[i, j, k] * dvx_dx
                        + eta_yy_y[i, j, k] * dvy_dy
                        + eta_yy_z[i, j, k] * dvz_dz
                    )
                    szz[i, j, k] += dt * (
                        eta_zz_x[i, j, k] * dvx_dx
                        + eta_zz_y[i, j, k] * dvy_dy
                        + eta_zz_z[i, j, k] * dvz_dz
                    )

        for i in range(nx - 1):
            for j in range(ny - 1):
                for k in range(nz):
                    if mu_xy[i, j, k] <= 0.0:
                        continue
                    dvx_dy = (vx[i, j + 1, k] - vx[i, j, k]) / dy
                    dvy_dx = (vy[i + 1, j, k] - vy[i, j, k]) / dx

                    memo_dvx_y[i, j, k] = b_y_half[j] * memo_dvx_y[i, j, k] + a_y_half[j] * dvx_dy
                    memo_dvy_x[i, j, k] = b_x_half[i] * memo_dvy_x[i, j, k] + a_x_half[i] * dvy_dx

                    dvx_dy = dvx_dy / kappa_y_half[j] + memo_dvx_y[i, j, k]
                    dvy_dx = dvy_dx / kappa_x_half[i] + memo_dvy_x[i, j, k]
                    sxy[i, j, k] += dt * mu_xy[i, j, k] * (dvx_dy + dvy_dx)

        for i in range(nx - 1):
            for j in range(ny):
                for k in range(nz - 1):
                    if mu_xz[i, j, k] <= 0.0:
                        continue
                    dvx_dz = (vx[i, j, k + 1] - vx[i, j, k]) / dz
                    dvz_dx = (vz[i + 1, j, k] - vz[i, j, k]) / dx

                    memo_dvx_z[i, j, k] = b_z_half[k] * memo_dvx_z[i, j, k] + a_z_half[k] * dvx_dz
                    memo_dvz_x[i, j, k] = b_x_half[i] * memo_dvz_x[i, j, k] + a_x_half[i] * dvz_dx

                    dvx_dz = dvx_dz / kappa_z_half[k] + memo_dvx_z[i, j, k]
                    dvz_dx = dvz_dx / kappa_x_half[i] + memo_dvz_x[i, j, k]
                    sxz[i, j, k] += dt * mu_xz[i, j, k] * (dvx_dz + dvz_dx)

        for i in range(nx):
            for j in range(ny - 1):
                for k in range(nz - 1):
                    if mu_yz[i, j, k] <= 0.0:
                        continue
                    dvy_dz = (vy[i, j, k + 1] - vy[i, j, k]) / dz
                    dvz_dy = (vz[i, j + 1, k] - vz[i, j, k]) / dy

                    memo_dvy_z[i, j, k] = b_z_half[k] * memo_dvy_z[i, j, k] + a_z_half[k] * dvy_dz
                    memo_dvz_y[i, j, k] = b_y_half[j] * memo_dvz_y[i, j, k] + a_y_half[j] * dvz_dy

                    dvy_dz = dvy_dz / kappa_z_half[k] + memo_dvy_z[i, j, k]
                    dvz_dy = dvz_dy / kappa_y_half[j] + memo_dvz_y[i, j, k]
                    syz[i, j, k] += dt * mu_yz[i, j, k] * (dvy_dz + dvz_dy)

        for i in range(nx):
            for j in range(ny):
                src_it = it - delay_steps[i, j]
                if (
                    src_it >= 0
                    and src_it < nt
                    and source_z_idx >= 0
                    and source_z_idx < nz
                    and (
                        eta_xx_x[i, j, source_z_idx] > 0.0
                        or eta_yy_y[i, j, source_z_idx] > 0.0
                        or eta_zz_z[i, j, source_z_idx] > 0.0
                    )
                ):
                    amp = wav[src_it]
                    sxx[i, j, source_z_idx] += amp
                    syy[i, j, source_z_idx] += amp
                    szz[i, j, source_z_idx] += amp

        for i in range(nx - 1):
            for j in range(ny):
                for k in range(nz):
                    if bx[i, j, k] <= 0.0:
                        continue
                    dsxx_dx = (sxx[i + 1, j, k] - sxx[i, j, k]) / dx

                    if j == 0:
                        dsxy_dy = sxy[i, 0, k] / dy
                    elif j < ny - 1:
                        dsxy_dy = (sxy[i, j, k] - sxy[i, j - 1, k]) / dy
                    else:
                        dsxy_dy = -sxy[i, j - 1, k] / dy

                    if k == 0:
                        dsxz_dz = sxz[i, j, 0] / dz
                    elif k < nz - 1:
                        dsxz_dz = (sxz[i, j, k] - sxz[i, j, k - 1]) / dz
                    else:
                        dsxz_dz = -sxz[i, j, k - 1] / dz

                    memo_dsxx_x[i, j, k] = b_x_center[i] * memo_dsxx_x[i, j, k] + a_x_center[i] * dsxx_dx
                    memo_dsxy_y[i, j, k] = b_y_half[j] * memo_dsxy_y[i, j, k] + a_y_half[j] * dsxy_dy
                    memo_dsxz_z[i, j, k] = b_z_half[k] * memo_dsxz_z[i, j, k] + a_z_half[k] * dsxz_dz

                    dsxx_dx = dsxx_dx / kappa_x_center[i] + memo_dsxx_x[i, j, k]
                    dsxy_dy = dsxy_dy / kappa_y_half[j] + memo_dsxy_y[i, j, k]
                    dsxz_dz = dsxz_dz / kappa_z_half[k] + memo_dsxz_z[i, j, k]

                    vx[i, j, k] += dt * bx[i, j, k] * (dsxx_dx + dsxy_dy + dsxz_dz)

        for i in range(nx):
            for j in range(ny - 1):
                for k in range(nz):
                    if by[i, j, k] <= 0.0:
                        continue
                    if i == 0:
                        dsxy_dx = sxy[0, j, k] / dx
                    elif i < nx - 1:
                        dsxy_dx = (sxy[i, j, k] - sxy[i - 1, j, k]) / dx
                    else:
                        dsxy_dx = -sxy[i - 1, j, k] / dx

                    dsyy_dy = (syy[i, j + 1, k] - syy[i, j, k]) / dy

                    if k == 0:
                        dsyz_dz = syz[i, j, 0] / dz
                    elif k < nz - 1:
                        dsyz_dz = (syz[i, j, k] - syz[i, j, k - 1]) / dz
                    else:
                        dsyz_dz = -syz[i, j, k - 1] / dz

                    memo_dsxy_x[i, j, k] = b_x_half[i] * memo_dsxy_x[i, j, k] + a_x_half[i] * dsxy_dx
                    memo_dsyy_y[i, j, k] = b_y_center[j] * memo_dsyy_y[i, j, k] + a_y_center[j] * dsyy_dy
                    memo_dsyz_z[i, j, k] = b_z_half[k] * memo_dsyz_z[i, j, k] + a_z_half[k] * dsyz_dz

                    dsxy_dx = dsxy_dx / kappa_x_half[i] + memo_dsxy_x[i, j, k]
                    dsyy_dy = dsyy_dy / kappa_y_center[j] + memo_dsyy_y[i, j, k]
                    dsyz_dz = dsyz_dz / kappa_z_half[k] + memo_dsyz_z[i, j, k]

                    vy[i, j, k] += dt * by[i, j, k] * (dsxy_dx + dsyy_dy + dsyz_dz)

        for i in range(nx):
            for j in range(ny):
                for k in range(nz - 1):
                    if bz[i, j, k] <= 0.0:
                        continue
                    if i == 0:
                        dsxz_dx = sxz[0, j, k] / dx
                    elif i < nx - 1:
                        dsxz_dx = (sxz[i, j, k] - sxz[i - 1, j, k]) / dx
                    else:
                        dsxz_dx = -sxz[i - 1, j, k] / dx

                    if j == 0:
                        dsyz_dy = syz[i, 0, k] / dy
                    elif j < ny - 1:
                        dsyz_dy = (syz[i, j, k] - syz[i, j - 1, k]) / dy
                    else:
                        dsyz_dy = -syz[i, j - 1, k] / dy

                    dszz_dz = (szz[i, j, k + 1] - szz[i, j, k]) / dz

                    memo_dsxz_x[i, j, k] = b_x_half[i] * memo_dsxz_x[i, j, k] + a_x_half[i] * dsxz_dx
                    memo_dsyz_y[i, j, k] = b_y_half[j] * memo_dsyz_y[i, j, k] + a_y_half[j] * dsyz_dy
                    memo_dszz_z[i, j, k] = b_z_center[k] * memo_dszz_z[i, j, k] + a_z_center[k] * dszz_dz

                    dsxz_dx = dsxz_dx / kappa_x_half[i] + memo_dsxz_x[i, j, k]
                    dsyz_dy = dsyz_dy / kappa_y_half[j] + memo_dsyz_y[i, j, k]
                    dszz_dz = dszz_dz / kappa_z_center[k] + memo_dszz_z[i, j, k]

                    vz[i, j, k] += dt * bz[i, j, k] * (dsxz_dx + dsyz_dy + dszz_dz)

        for i in range(nx):
            rec_z = int(receiver_z_idx[i])
            if rec_z >= 0 and rec_z < nz - 1:
                seismo_vz[it, i] = vz[i, receiver_y_idx, rec_z]

        if it % t_step == 0 and snap_ind < n_snapshots:
            snap_vz[snap_ind] = vz
            snap_it[snap_ind] = it
            snap_ind += 1

    return


def run_fd_3d_cpml(
    bx: np.ndarray,
    by: np.ndarray,
    bz: np.ndarray,
    mu_xy: np.ndarray,
    mu_xz: np.ndarray,
    mu_yz: np.ndarray,
    eta_xx_x: np.ndarray,
    eta_xx_y: np.ndarray,
    eta_xx_z: np.ndarray,
    eta_yy_x: np.ndarray,
    eta_yy_y: np.ndarray,
    eta_yy_z: np.ndarray,
    eta_zz_x: np.ndarray,
    eta_zz_y: np.ndarray,
    eta_zz_z: np.ndarray,
    receiver_y_idx: int,
    receiver_z_idx: np.ndarray,
    delay_steps: np.ndarray,
    wav: np.ndarray,
    cpml_profiles: object,
    dx: float,
    dy: float,
    dz: float,
    dt: float,
    source_z_idx: int,
    n_snapshots: int,
    snap_vz_out: np.ndarray | None = None,
    seismo_vz_out: np.ndarray | None = None,
    snap_it_out: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    nt = wav.shape[0]
    nx, ny, nz = eta_xx_x.shape

    if snap_vz_out is None:
        snap_vz_out = np.zeros((n_snapshots, nx, ny, nz - 1), dtype=np.float64)
    if seismo_vz_out is None:
        seismo_vz_out = np.zeros((nt, nx), dtype=np.float64)
    if snap_it_out is None:
        snap_it_out = np.zeros(n_snapshots, dtype=np.int64)

    _run_fd_3d_cpml_core(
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
        receiver_y_idx=int(receiver_y_idx),
        receiver_z_idx=receiver_z_idx,
        delay_steps=delay_steps,
        wav=wav,
        a_x_center=cpml_profiles.x.a_center,
        b_x_center=cpml_profiles.x.b_center,
        kappa_x_center=cpml_profiles.x.kappa_center,
        a_x_half=cpml_profiles.x.a_half,
        b_x_half=cpml_profiles.x.b_half,
        kappa_x_half=cpml_profiles.x.kappa_half,
        a_y_center=cpml_profiles.y.a_center,
        b_y_center=cpml_profiles.y.b_center,
        kappa_y_center=cpml_profiles.y.kappa_center,
        a_y_half=cpml_profiles.y.a_half,
        b_y_half=cpml_profiles.y.b_half,
        kappa_y_half=cpml_profiles.y.kappa_half,
        a_z_center=cpml_profiles.z.a_center,
        b_z_center=cpml_profiles.z.b_center,
        kappa_z_center=cpml_profiles.z.kappa_center,
        a_z_half=cpml_profiles.z.a_half,
        b_z_half=cpml_profiles.z.b_half,
        kappa_z_half=cpml_profiles.z.kappa_half,
        dx=float(dx),
        dy=float(dy),
        dz=float(dz),
        dt=float(dt),
        source_z_idx=int(source_z_idx),
        n_snapshots=int(n_snapshots),
        snap_vz=snap_vz_out,
        seismo_vz=seismo_vz_out,
        snap_it=snap_it_out,
    )
    return {
        "snap_vz": snap_vz_out,
        "seismo_vz": seismo_vz_out,
        "snap_it": snap_it_out,
    }
