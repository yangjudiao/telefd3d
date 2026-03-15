from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class CPMLAxis:
    a_center: np.ndarray
    b_center: np.ndarray
    kappa_center: np.ndarray
    a_half: np.ndarray
    b_half: np.ndarray
    kappa_half: np.ndarray


@dataclass(frozen=True)
class CPMLProfiles3D:
    x: CPMLAxis
    y: CPMLAxis
    z: CPMLAxis


def _build_axis(
    n: int,
    d: float,
    n_abs: int,
    velocity: float,
    dt: float,
    fp: float,
    reflect_coeff: float,
    power: int,
    kappa_max: float,
    bottom_only: bool = False,
) -> CPMLAxis:
    alpha_max = np.pi * fp
    npower = int(power)
    thickness = max(1, int(n_abs)) * d

    damp = np.zeros(2 * n, dtype=np.float64)
    kappa = np.ones(2 * n, dtype=np.float64)
    alpha = np.zeros(2 * n, dtype=np.float64)
    a = np.zeros(2 * n, dtype=np.float64)

    d0 = -(npower + 1.0) * velocity * np.log(reflect_coeff) / (2.0 * thickness)

    if bottom_only:
        origin = (2 * n - 1) * d / 2.0 - thickness
        for i in range(2 * n):
            pos = i * d / 2.0
            distance = pos - origin
            if distance >= 0.0:
                ratio = distance / thickness
                damp[i] = d0 * ratio**npower
                kappa[i] = 1.0 + (kappa_max - 1.0) * ratio**2
                alpha[i] = alpha_max * (1.0 - ratio)
    else:
        left_origin = thickness
        right_origin = (2 * n - 1) * d / 2.0 - thickness
        for i in range(2 * n):
            pos = i * d / 2.0
            distance_left = left_origin - pos
            if distance_left >= 0.0:
                ratio = distance_left / thickness
                damp[i] = d0 * ratio**npower
                kappa[i] = 1.0 + (kappa_max - 1.0) * ratio**2
                alpha[i] = alpha_max * (1.0 - ratio)

            distance_right = pos - right_origin
            if distance_right >= 0.0:
                ratio = distance_right / thickness
                damp[i] = d0 * ratio**npower
                kappa[i] = 1.0 + (kappa_max - 1.0) * ratio**2
                alpha[i] = alpha_max * (1.0 - ratio)

    b = np.exp(-(damp / kappa + alpha) * dt)
    for i in range(2 * n):
        if damp[i] > 1e-6:
            a[i] = damp[i] * (b[i] - 1.0) / (kappa[i] * (damp[i] + kappa[i] * alpha[i]))

    return CPMLAxis(
        a_center=a[0 : 2 * n - 1 : 2],
        b_center=b[0 : 2 * n - 1 : 2],
        kappa_center=kappa[0 : 2 * n - 1 : 2],
        a_half=a[1 : 2 * n : 2],
        b_half=b[1 : 2 * n : 2],
        kappa_half=kappa[1 : 2 * n : 2],
    )


def build_cpml_profiles(
    nx: int,
    ny: int,
    nz: int,
    dx: float,
    dy: float,
    dz: float,
    nbx: int,
    nby: int,
    nbz: int,
    velocity: float,
    dt: float,
    fp: float,
    reflect_coeff: float,
    power: int,
    kappa_max: float,
) -> CPMLProfiles3D:
    return CPMLProfiles3D(
        x=_build_axis(nx, dx, nbx, velocity, dt, fp, reflect_coeff, power, kappa_max, bottom_only=False),
        y=_build_axis(ny, dy, nby, velocity, dt, fp, reflect_coeff, power, kappa_max, bottom_only=False),
        z=_build_axis(nz, dz, nbz, velocity, dt, fp, reflect_coeff, power, kappa_max, bottom_only=True),
    )
