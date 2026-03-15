from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from telefd3d.config import SimulationConfig3D, build_grid, max_vp_m_s
from telefd3d.cpml import build_cpml_profiles
from telefd3d.model import build_model
from telefd3d.postprocess import save_surface_seismogram_line, save_wavefield_3view_gif, write_run_metadata
from telefd3d.solver import run_fd_3d_cpml
from telefd3d.wavelet import make_scaled_ricker


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run telefd3d acceptance cases.")
    parser.add_argument("--case", choices=["flat", "topography", "topography_xy", "both", "all"], default="all")
    parser.add_argument("--width-x-km", type=float, default=10.0)
    parser.add_argument("--width-y-km", type=float, default=10.0)
    parser.add_argument("--depth-km", type=float, default=6.0)
    parser.add_argument("--dx-m", type=float, default=125.0)
    parser.add_argument("--dy-m", type=float, default=125.0)
    parser.add_argument("--dz-m", type=float, default=125.0)
    parser.add_argument("--layer-interface-depth-km", type=float, default=None)
    parser.add_argument("--lower-vp-m-s", type=float, default=3800.0)
    parser.add_argument("--lower-vs-m-s", type=float, default=2200.0)
    parser.add_argument("--lower-rho-kg-m3", type=float, default=2550.0)
    parser.add_argument("--f0-hz", type=float, default=0.35)
    parser.add_argument("--tmax-s", type=float, default=20.0)
    parser.add_argument("--incident-theta-deg", type=float, default=20.0)
    parser.add_argument("--incident-azimuth-deg", type=float, default=30.0)
    parser.add_argument("--source-depth-km", type=float, default=2.0)
    parser.add_argument("--n-snapshots", type=int, default=40)
    parser.add_argument("--pml-cells", type=int, default=8)
    parser.add_argument("--pml-reflect-coeff", type=float, default=1.0e-6)
    parser.add_argument("--pml-power", type=int, default=2)
    parser.add_argument("--pml-kappa-max", type=float, default=1.0)
    parser.add_argument("--topo-amplitude-km", type=float, default=0.8)
    parser.add_argument("--topo-mean-depth-km", type=float, default=0.8)
    parser.add_argument("--topo-cycles-x", type=float, default=1.5)
    parser.add_argument("--topo-amplitude-y-km", type=float, default=0.35)
    parser.add_argument("--topo-mean-depth-y-bias-km", type=float, default=0.0)
    parser.add_argument("--topo-cycles-y", type=float, default=1.0)
    parser.add_argument("--output-tag", type=str, default="")
    return parser.parse_args()


def _grid_payload(grid) -> dict[str, float | int]:
    return {
        "dx_m": grid.dx_m,
        "dy_m": grid.dy_m,
        "dz_m": grid.dz_m,
        "dt_s": grid.dt_s,
        "nt": grid.nt,
        "nx_phys": grid.nx_phys,
        "ny_phys": grid.ny_phys,
        "nz_phys": grid.nz_phys,
        "nbx": grid.nbx,
        "nby": grid.nby,
        "nbz": grid.nbz,
        "nx_total": grid.nx_total,
        "ny_total": grid.ny_total,
        "nz_total": grid.nz_total,
    }


def _run_single_case(cfg: SimulationConfig3D, case_name: str, output_tag: str = "") -> Path:
    grid = build_grid(cfg)
    model = build_model(cfg, grid, case_name)
    category_vals, category_counts = np.unique(model.category, return_counts=True)
    category_hist = {str(int(k)): int(v) for k, v in zip(category_vals, category_counts, strict=True)}
    cpml_profiles = build_cpml_profiles(
        nx=grid.nx_total,
        ny=grid.ny_total,
        nz=grid.nz_total,
        dx=grid.dx_m,
        dy=grid.dy_m,
        dz=grid.dz_m,
        nbx=grid.nbx,
        nby=grid.nby,
        nbz=grid.nbz,
        velocity=max_vp_m_s(cfg),
        dt=grid.dt_s,
        fp=cfg.f0_hz,
        reflect_coeff=cfg.pml_reflect_coeff,
        power=cfg.pml_power,
        kappa_max=cfg.pml_kappa_max,
    )
    wavelet = make_scaled_ricker(cfg.f0_hz, grid.nt, grid.dt_s, cfg.source_scale)

    if case_name == "flat":
        out_name = "forward_case_flat_cpml_long"
    elif case_name == "topography":
        out_name = "forward_case_topography_cao2018_long"
    elif case_name == "topography_xy":
        out_name = "forward_case_topography_xy_cao2018_long"
    else:
        raise ValueError(f"Unsupported case_name: {case_name}")

    if cfg.layer_interface_depth_km is not None:
        out_name += "_2layer"
    if output_tag:
        out_name += f"_{output_tag}"

    out_dir = ROOT / "output" / out_name
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_paths = {
        "snap_vz": out_dir / "raw_snap_vz.npy",
        "seismo_vz": out_dir / "raw_seismo_vz.npy",
        "snap_it": out_dir / "raw_snap_it.npy",
        "plane_delay_steps": out_dir / "plane_source_delay_steps.npy",
        "surface_idx": out_dir / "surface_idx.npy",
        "category": out_dir / "category.npy",
    }

    snap_vz_disk = np.lib.format.open_memmap(
        raw_paths["snap_vz"],
        mode="w+",
        dtype=np.float64,
        shape=(cfg.n_snapshots, grid.nx_total, grid.ny_total, grid.nz_total - 1),
    )
    seismo_vz_out = np.zeros((grid.nt, grid.nx_total), dtype=np.float64)
    snap_it_out = np.zeros(cfg.n_snapshots, dtype=np.int64)

    t0 = time.time()
    result = run_fd_3d_cpml(
        bx=model.bx,
        by=model.by,
        bz=model.bz,
        mu_xy=model.mu_xy,
        mu_xz=model.mu_xz,
        mu_yz=model.mu_yz,
        eta_xx_x=model.eta_xx_x,
        eta_xx_y=model.eta_xx_y,
        eta_xx_z=model.eta_xx_z,
        eta_yy_x=model.eta_yy_x,
        eta_yy_y=model.eta_yy_y,
        eta_yy_z=model.eta_yy_z,
        eta_zz_x=model.eta_zz_x,
        eta_zz_y=model.eta_zz_y,
        eta_zz_z=model.eta_zz_z,
        receiver_y_idx=model.receiver_y_idx,
        receiver_z_idx=model.receiver_z_idx,
        delay_steps=model.delay_steps,
        wav=wavelet,
        cpml_profiles=cpml_profiles,
        dx=grid.dx_m,
        dy=grid.dy_m,
        dz=grid.dz_m,
        dt=grid.dt_s,
        source_z_idx=model.source_z_idx,
        n_snapshots=cfg.n_snapshots,
        snap_vz_out=snap_vz_disk,
        seismo_vz_out=seismo_vz_out,
        snap_it_out=snap_it_out,
    )
    runtime_s = time.time() - t0
    snap_vz_disk.flush()
    np.save(raw_paths["seismo_vz"], np.asarray(result["seismo_vz"]))
    np.save(raw_paths["snap_it"], np.asarray(result["snap_it"], dtype=np.int64))
    np.save(raw_paths["plane_delay_steps"], model.delay_steps)
    np.save(raw_paths["surface_idx"], model.surface_idx)
    np.save(raw_paths["category"], model.category)

    compute_meta = {
        "stage": "compute",
        "case_name": case_name,
        "solver": {
            "type": "3d_elastic_staggered_grid_python_numba",
            "boundary_absorber": "unsplit_cpml_on_x_y_sides_and_bottom",
            "free_surface": "pm_style_redefined_medium_coefficients_on_regular_grid",
        },
        "config": {
            "width_x_km": cfg.width_x_km,
            "width_y_km": cfg.width_y_km,
            "depth_km": cfg.depth_km,
            "vp_m_s": cfg.vp_m_s,
            "vs_m_s": cfg.vs_m_s,
            "rho_kg_m3": cfg.rho_kg_m3,
            "layer_interface_depth_km": cfg.layer_interface_depth_km,
            "lower_vp_m_s": cfg.lower_vp_m_s,
            "lower_vs_m_s": cfg.lower_vs_m_s,
            "lower_rho_kg_m3": cfg.lower_rho_kg_m3,
            "f0_hz": cfg.f0_hz,
            "tmax_s": cfg.tmax_s,
            "incident_theta_from_z_deg": cfg.incident_theta_from_z_deg,
            "incident_azimuth_deg": cfg.incident_azimuth_deg,
            "source_depth_km": cfg.source_depth_km,
            "n_snapshots": cfg.n_snapshots,
            "topo_amplitude_km": cfg.topo_amplitude_km,
            "topo_mean_depth_km": cfg.topo_mean_depth_km,
            "topo_cycles_x": cfg.topo_cycles_x,
            "topo_amplitude_y_km": cfg.topo_amplitude_y_km,
            "topo_mean_depth_y_bias_km": cfg.topo_mean_depth_y_bias_km,
            "topo_cycles_y": cfg.topo_cycles_y,
        },
        "grid": _grid_payload(grid),
        "stability": {
            "max_vp_m_s": max_vp_m_s(cfg),
            "cfl": cfg.cfl,
        },
        "cpml": {
            "pml_cells_x": cfg.pml_cells_x,
            "pml_cells_y": cfg.pml_cells_y,
            "pml_cells_z": cfg.pml_cells_z,
            "reflect_coeff": cfg.pml_reflect_coeff,
            "power": cfg.pml_power,
            "kappa_max": cfg.pml_kappa_max,
        },
        "surface": {
            "surface_min_km": float(model.surface_idx.min() * grid.dz_m / 1_000.0),
            "surface_max_km": float(model.surface_idx.max() * grid.dz_m / 1_000.0),
            "surface_mean_km": float(model.surface_idx.mean() * grid.dz_m / 1_000.0),
            "category_histogram": category_hist,
            "approximation_note": model.approximation_note,
        },
        "source": {
            "type": "delayed_plane_stress_source",
            "source_z_idx": int(model.source_z_idx),
            "source_z_km": float(model.source_z_idx * grid.dz_m / 1_000.0),
            "source_in_lower_layer": bool(
                cfg.layer_interface_depth_km is not None and (model.source_z_idx * grid.dz_m / 1_000.0) > cfg.layer_interface_depth_km
            ),
            "delay_steps_path": raw_paths["plane_delay_steps"].name,
        },
        "receiver_line": {
            "receiver_y_idx": int(model.receiver_y_idx),
            "receiver_count": int(model.receiver_x_idx.size),
            "receiver_surface_min_z_idx": int(model.receiver_z_idx.min()),
            "receiver_surface_max_z_idx": int(model.receiver_z_idx.max()),
        },
        "runtime_s": float(runtime_s),
        "artifacts": {
            "raw_outputs": {k: v.name for k, v in raw_paths.items()},
        },
        "io": {
            "snapshot_storage": "streamed_open_memmap_npy",
            "seismogram_storage": "in_memory_then_saved",
        },
    }
    write_run_metadata(out_dir / "compute_metadata.json", compute_meta)

    snap_t = np.asarray(result["snap_it"], dtype=np.float64) * grid.dt_s
    save_wavefield_3view_gif(
        snap_vz=np.asarray(result["snap_vz"]),
        grid=grid,
        times_s=snap_t,
        out_path=out_dir / "wavefield_vz_3view.gif",
        source_z_idx=model.source_z_idx,
        receiver_y_idx=model.receiver_y_idx,
        surface_idx=model.surface_idx,
    )
    save_surface_seismogram_line(
        seismogram=np.asarray(result["seismo_vz"]),
        grid=grid,
        dt_s=grid.dt_s,
        out_png=out_dir / "surface_seismogram_vz_centerline.png",
        out_npy=out_dir / "surface_seismogram_vz_centerline.npy",
        receiver_y_idx=model.receiver_y_idx,
    )

    run_meta = dict(compute_meta)
    run_meta["stage"] = "all"
    run_meta["quality"] = {
        "peak_surface_vz": float(np.max(np.abs(result["seismo_vz"]))),
        "snapshot_count": int(result["snap_vz"].shape[0]),
    }
    run_meta["outputs"] = [
        "wavefield_vz_3view.gif",
        "surface_seismogram_vz_centerline.png",
        "surface_seismogram_vz_centerline.npy",
    ]
    write_run_metadata(out_dir / "run_metadata.json", run_meta)
    (out_dir / "run_summary.txt").write_text(json.dumps(run_meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return out_dir


def main() -> None:
    args = parse_args()
    cfg = replace(
        SimulationConfig3D(),
        width_x_km=float(args.width_x_km),
        width_y_km=float(args.width_y_km),
        depth_km=float(args.depth_km),
        dx_m=float(args.dx_m),
        dy_m=float(args.dy_m),
        dz_m=float(args.dz_m),
        layer_interface_depth_km=None if args.layer_interface_depth_km is None else float(args.layer_interface_depth_km),
        lower_vp_m_s=float(args.lower_vp_m_s),
        lower_vs_m_s=float(args.lower_vs_m_s),
        lower_rho_kg_m3=float(args.lower_rho_kg_m3),
        f0_hz=float(args.f0_hz),
        tmax_s=float(args.tmax_s),
        incident_theta_from_z_deg=float(args.incident_theta_deg),
        incident_azimuth_deg=float(args.incident_azimuth_deg),
        source_depth_km=float(args.source_depth_km),
        n_snapshots=max(1, int(args.n_snapshots)),
        pml_cells_x=int(args.pml_cells),
        pml_cells_y=int(args.pml_cells),
        pml_cells_z=int(args.pml_cells),
        pml_reflect_coeff=float(args.pml_reflect_coeff),
        pml_power=int(args.pml_power),
        pml_kappa_max=float(args.pml_kappa_max),
        topo_amplitude_km=float(args.topo_amplitude_km),
        topo_mean_depth_km=float(args.topo_mean_depth_km),
        topo_cycles_x=float(args.topo_cycles_x),
        topo_amplitude_y_km=float(args.topo_amplitude_y_km),
        topo_mean_depth_y_bias_km=float(args.topo_mean_depth_y_bias_km),
        topo_cycles_y=float(args.topo_cycles_y),
    )

    if args.case == "both":
        out_flat = _run_single_case(cfg, "flat", output_tag=args.output_tag)
        out_topo = _run_single_case(cfg, "topography", output_tag=args.output_tag)
        print(f"Done. Flat output: {out_flat}")
        print(f"Done. Topography output: {out_topo}")
    elif args.case == "all":
        out_flat = _run_single_case(cfg, "flat", output_tag=args.output_tag)
        out_topo = _run_single_case(cfg, "topography", output_tag=args.output_tag)
        out_topo_xy = _run_single_case(cfg, "topography_xy", output_tag=args.output_tag)
        print(f"Done. Flat output: {out_flat}")
        print(f"Done. Topography output: {out_topo}")
        print(f"Done. Topography XY output: {out_topo_xy}")
    else:
        out_dir = _run_single_case(cfg, args.case, output_tag=args.output_tag)
        print(f"Done. Output: {out_dir}")


if __name__ == "__main__":
    main()
