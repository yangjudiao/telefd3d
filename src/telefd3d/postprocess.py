from __future__ import annotations

from io import BytesIO
import json
from pathlib import Path

import imageio.v2 as imageio
from matplotlib import cm
from matplotlib.colors import LightSource, Normalize
import matplotlib.pyplot as plt
import numpy as np

from .config import GridSpec3D


def write_run_metadata(out_json: Path, payload: dict) -> None:
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def save_wavefield_3view_gif(
    snap_vz: np.ndarray,
    grid: GridSpec3D,
    times_s: np.ndarray,
    out_path: Path,
    source_z_idx: int,
    receiver_y_idx: int,
    surface_idx: np.ndarray,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sample_count = min(8, snap_vz.shape[0])
    sample_stride = max(1, snap_vz.shape[0] // sample_count)
    vmax = np.percentile(np.abs(snap_vz[::sample_stride]), 99.0) + 1e-12
    x_extent = [0.0, grid.nx_total * grid.dx_m / 1_000.0]
    y_extent = [0.0, grid.ny_total * grid.dy_m / 1_000.0]
    z_extent = [grid.nz_total * grid.dz_m / 1_000.0, 0.0]
    x_mid = grid.nbx + grid.nx_phys // 2
    relief_span = max(1.0, float(surface_idx.max() - surface_idx.min()) * grid.dz_m / 1_000.0)
    y_mid_km = receiver_y_idx * grid.dy_m / 1_000.0
    x_mid_km = x_mid * grid.dx_m / 1_000.0
    x_surface = np.arange(grid.nx_total) * grid.dx_m / 1_000.0
    y_surface = np.arange(grid.ny_total) * grid.dy_m / 1_000.0
    x_mesh, y_mesh = np.meshgrid(x_surface, y_surface, indexing="ij")
    z_surface = surface_idx * grid.dz_m / 1_000.0
    z_surface_relief = -z_surface
    z_surface_xz = z_surface[:, receiver_y_idx]
    z_surface_yz = z_surface[x_mid, :]
    wave_norm = Normalize(vmin=-vmax, vmax=vmax)
    topo_norm = Normalize(vmin=float(z_surface.min()), vmax=float(z_surface.max()) + 1e-12)
    terrain_cmap = cm.get_cmap("terrain")
    wave_cmap = cm.get_cmap("seismic")
    ls = LightSource(azdeg=315, altdeg=38)
    terrain_rgb = ls.shade(
        z_surface_relief,
        cmap=terrain_cmap,
        norm=topo_norm,
        vert_exag=0.7,
        blend_mode="soft",
    )[:, :, :3]

    with imageio.get_writer(out_path, mode="I", fps=8) as writer:
        for i in range(snap_vz.shape[0]):
            frame_vz = snap_vz[i]
            surface_sample_idx = np.clip(surface_idx + 1, 0, frame_vz.shape[2] - 1)
            xy = np.take_along_axis(frame_vz, surface_sample_idx[:, :, None], axis=2)[:, :, 0].T
            xz = snap_vz[i, :, receiver_y_idx, :].T
            yz = snap_vz[i, x_mid, :, :].T

            wave_rgb = wave_cmap(wave_norm(xy.T))[:, :, :3]
            blend_weight = np.clip(np.abs(xy.T) / vmax * 1.35, 0.0, 1.0)[:, :, None]
            facecolors = terrain_rgb * (1.0 - 0.6 * blend_weight) + wave_rgb * (0.6 * blend_weight)

            fig = plt.figure(figsize=(10.6, 3.9), dpi=102, constrained_layout=True)
            gs = fig.add_gridspec(1, 3, width_ratios=[1.45, 1.0, 1.0])
            ax0 = fig.add_subplot(gs[0, 0], projection="3d")
            ax1 = fig.add_subplot(gs[0, 1])
            ax2 = fig.add_subplot(gs[0, 2])

            ax0.plot_surface(
                x_mesh,
                y_mesh,
                z_surface_relief,
                facecolors=facecolors,
                linewidth=0.0,
                antialiased=False,
                shade=False,
                rstride=1,
                cstride=1,
            )
            ax0.plot(
                x_surface,
                np.full_like(x_surface, y_mid_km),
                -z_surface_xz,
                color="#0b0b0b",
                lw=1.1,
                alpha=0.9,
            )
            ax0.plot(
                np.full_like(y_surface, x_mid_km),
                y_surface,
                -z_surface_yz,
                color="#ffd54f",
                lw=1.1,
                alpha=0.95,
            )
            ax0.set_title("Relief drape at near-surface vz")
            ax0.set_xlabel("x (km)")
            ax0.set_ylabel("y (km)")
            ax0.set_zlabel("elev. (km)")
            ax0.view_init(elev=28, azim=-56)
            ax0.set_box_aspect((x_extent[1], y_extent[1], max(5.0, 5.0 * relief_span)))
            ax0.set_xlim(x_extent[0], x_extent[1])
            ax0.set_ylim(y_extent[0], y_extent[1])
            ax0.set_zlim(-float(z_surface.max()) - 0.15, 0.25)
            ax0.xaxis.pane.set_alpha(0.0)
            ax0.yaxis.pane.set_alpha(0.0)
            ax0.zaxis.pane.set_alpha(0.0)
            ax0.grid(False)

            ax1.imshow(
                xz,
                cmap="seismic",
                vmin=-vmax,
                vmax=vmax,
                origin="upper",
                aspect="auto",
                extent=[x_extent[0], x_extent[1], z_extent[0], z_extent[1]],
            )
            ax1.fill_between(x_surface, 0.0, z_surface_xz, color="#f4f4f4", zorder=3)
            ax1.plot(x_surface, z_surface_xz, color="#222222", lw=1.25, zorder=4)
            ax1.set_title("XZ slice at receiver centerline")
            ax1.set_xlabel("x (km)")
            ax1.set_ylabel("z (km)")
            ax1.axhline(source_z_idx * grid.dz_m / 1_000.0, color="#ffd54f", ls=":", lw=1.0)

            ax2.imshow(
                yz,
                cmap="seismic",
                vmin=-vmax,
                vmax=vmax,
                origin="upper",
                aspect="auto",
                extent=[y_extent[0], y_extent[1], z_extent[0], z_extent[1]],
            )
            ax2.fill_between(y_surface, 0.0, z_surface_yz, color="#f4f4f4", zorder=3)
            ax2.plot(y_surface, z_surface_yz, color="#222222", lw=1.25, zorder=4)
            ax2.set_title("YZ slice at model midpoint")
            ax2.set_xlabel("y (km)")
            ax2.set_ylabel("z (km)")
            ax2.axhline(source_z_idx * grid.dz_m / 1_000.0, color="#ffd54f", ls=":", lw=1.0)

            fig.suptitle(f"telefd3d relief-aware wavefield views | vz | t={times_s[i]:.2f}s", fontsize=10)
            fig.colorbar(cm.ScalarMappable(norm=wave_norm, cmap=wave_cmap), ax=[ax0, ax1, ax2], fraction=0.026, pad=0.02)

            buf = BytesIO()
            fig.savefig(buf, format="png")
            plt.close(fig)
            buf.seek(0)
            writer.append_data(imageio.imread(buf))


def save_surface_seismogram_line(
    seismogram: np.ndarray,
    grid: GridSpec3D,
    dt_s: float,
    out_png: Path,
    out_npy: Path,
    receiver_y_idx: int,
) -> None:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_npy, seismogram)

    vmax = np.percentile(np.abs(seismogram), 99.5) + 1e-12
    tmax = seismogram.shape[0] * dt_s
    xmax = seismogram.shape[1] * grid.dx_m / 1_000.0

    plt.figure(figsize=(10.4, 4.4), dpi=140)
    plt.imshow(
        seismogram,
        cmap="Greys",
        aspect="auto",
        origin="upper",
        extent=[0.0, xmax, tmax, 0.0],
        vmin=-vmax,
        vmax=vmax,
    )
    plt.axvline(grid.x0 * grid.dx_m / 1_000.0, color="red", lw=1.0, ls="--")
    plt.axvline(grid.x1 * grid.dx_m / 1_000.0, color="red", lw=1.0, ls="--")
    plt.xlabel("x (km)")
    plt.ylabel("time (s)")
    plt.title(f"Surface receiver seismogram | vz | centerline y index = {receiver_y_idx}")
    plt.colorbar(fraction=0.03, pad=0.02)
    plt.tight_layout()
    plt.savefig(out_png)
    plt.close()
