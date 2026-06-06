import math
from dataclasses import dataclass

import numpy as np


R_GAS = 8.314462618
G = 6.67430e-11
C = 299792458.0
M_SUN = 1.98847e30


@dataclass
class EngineParameters:
    mass_solar: float = 1.5
    r_hot_km: float = 8.0
    r_cold_km: float = 12.0
    th_inf: float = 520.0
    tc_inf: float = 310.0
    n_mol: float = 1.0
    gamma: float = 1.4
    v1_liter: float = 8.0
    expansion_ratio: float = 1.8


@dataclass
class EngineResults:
    schwarzschild_radius_km: float
    alpha_hot: float
    alpha_cold: float
    th_local: float
    tc_local: float
    v1: float
    v2: float
    v3: float
    v4: float
    p1: float
    p2: float
    p3: float
    p4: float
    qh_local: float
    qc_local: float
    w_local: float
    qh_inf: float
    qc_inf: float
    w_inf: float
    eta_local: float
    eta_inf: float


@dataclass
class CurveScanResults:
    values: np.ndarray
    eta_local: np.ndarray
    eta_inf: np.ndarray
    w_local: np.ndarray
    w_inf: np.ndarray
    th_local: np.ndarray
    tc_local: np.ndarray
    alpha_hot: np.ndarray
    alpha_cold: np.ndarray


def schwarzschild_radius_km(mass_solar: float) -> float:
    mass = mass_solar * M_SUN
    return 2.0 * G * mass / (C**2) / 1000.0


def lapse_factor(radius_km: float, mass_solar: float) -> float:
    rs = schwarzschild_radius_km(mass_solar)
    if radius_km <= rs:
        raise ValueError("半径必须大于史瓦西半径，否则静态观测者模型失效。")
    return math.sqrt(1.0 - rs / radius_km)


def validate_parameters(params: EngineParameters) -> None:
    if params.mass_solar <= 0:
        raise ValueError("中心天体质量必须为正。")
    if params.th_inf <= params.tc_inf:
        raise ValueError("远处观测下的高温热源温度必须大于低温热源温度。")
    if params.n_mol <= 0:
        raise ValueError("气体物质的量必须为正。")
    if params.v1_liter <= 0:
        raise ValueError("初始体积必须为正。")
    if params.expansion_ratio <= 1.0:
        raise ValueError("等温膨胀比必须大于 1。")
    if params.gamma <= 1.0:
        raise ValueError("绝热指数必须大于 1。")
    rs = schwarzschild_radius_km(params.mass_solar)
    min_radius = 1.05 * rs
    if params.r_hot_km <= min_radius or params.r_cold_km <= min_radius:
        raise ValueError(f"热源和冷源半径必须大于 {min_radius:.2f} km。")


def compute_cycle(params: EngineParameters) -> EngineResults:
    validate_parameters(params)

    rs = schwarzschild_radius_km(params.mass_solar)
    alpha_hot = lapse_factor(params.r_hot_km, params.mass_solar)
    alpha_cold = lapse_factor(params.r_cold_km, params.mass_solar)

    th_local = params.th_inf / alpha_hot
    tc_local = params.tc_inf / alpha_cold
    if th_local <= tc_local:
        raise ValueError("局部温度排序异常：当前参数下局部高温热源不再高于局部低温热源。")

    v1 = params.v1_liter * 1e-3
    v2 = v1 * params.expansion_ratio
    adiabat_ratio = (th_local / tc_local) ** (1.0 / (params.gamma - 1.0))
    v3 = v2 * adiabat_ratio
    v4 = v1 * adiabat_ratio

    p1 = params.n_mol * R_GAS * th_local / v1
    p2 = params.n_mol * R_GAS * th_local / v2
    p3 = params.n_mol * R_GAS * tc_local / v3
    p4 = params.n_mol * R_GAS * tc_local / v4

    qh_local = params.n_mol * R_GAS * th_local * math.log(v2 / v1)
    qc_local = -params.n_mol * R_GAS * tc_local * math.log(v3 / v4)
    w_local = qh_local + qc_local

    qh_inf = alpha_hot * qh_local
    qc_inf = alpha_cold * qc_local
    w_inf = qh_inf + qc_inf

    eta_local = w_local / qh_local
    eta_inf = w_inf / qh_inf

    return EngineResults(
        schwarzschild_radius_km=rs,
        alpha_hot=alpha_hot,
        alpha_cold=alpha_cold,
        th_local=th_local,
        tc_local=tc_local,
        v1=v1,
        v2=v2,
        v3=v3,
        v4=v4,
        p1=p1,
        p2=p2,
        p3=p3,
        p4=p4,
        qh_local=qh_local,
        qc_local=qc_local,
        w_local=w_local,
        qh_inf=qh_inf,
        qc_inf=qc_inf,
        w_inf=w_inf,
        eta_local=eta_local,
        eta_inf=eta_inf,
    )


def sample_cycle_path(results: EngineResults, gamma: float, points_per_leg: int = 70):
    v_hot = np.linspace(results.v1, results.v2, points_per_leg)
    p_hot = (results.p1 * results.v1) / v_hot

    v_adiabatic_1 = np.linspace(results.v2, results.v3, points_per_leg)
    c1 = results.p2 * (results.v2**gamma)
    p_adiabatic_1 = c1 / (v_adiabatic_1**gamma)

    v_cold = np.linspace(results.v3, results.v4, points_per_leg)
    p_cold = (results.p3 * results.v3) / v_cold

    v_adiabatic_2 = np.linspace(results.v4, results.v1, points_per_leg)
    c2 = results.p4 * (results.v4**gamma)
    p_adiabatic_2 = c2 / (v_adiabatic_2**gamma)

    volumes = np.concatenate([v_hot, v_adiabatic_1, v_cold, v_adiabatic_2])
    pressures = np.concatenate([p_hot, p_adiabatic_1, p_cold, p_adiabatic_2])

    state_offsets = np.array([0, points_per_leg - 1, 2 * points_per_leg - 1, 3 * points_per_leg - 1])

    return volumes, pressures, state_offsets


def copy_with(params: EngineParameters, **kwargs) -> EngineParameters:
    data = params.__dict__.copy()
    data.update(kwargs)
    return EngineParameters(**data)


def scan_parameter(params: EngineParameters, name: str, values) -> CurveScanResults:
    values = np.asarray(list(values), dtype=float)

    eta_local = np.empty_like(values)
    eta_inf = np.empty_like(values)
    w_local = np.empty_like(values)
    w_inf = np.empty_like(values)
    th_local = np.empty_like(values)
    tc_local = np.empty_like(values)
    alpha_hot = np.empty_like(values)
    alpha_cold = np.empty_like(values)

    for idx, value in enumerate(values):
        result = compute_cycle(copy_with(params, **{name: float(value)}))
        eta_local[idx] = result.eta_local
        eta_inf[idx] = result.eta_inf
        w_local[idx] = result.w_local
        w_inf[idx] = result.w_inf
        th_local[idx] = result.th_local
        tc_local[idx] = result.tc_local
        alpha_hot[idx] = result.alpha_hot
        alpha_cold[idx] = result.alpha_cold

    return CurveScanResults(
        values=values,
        eta_local=eta_local,
        eta_inf=eta_inf,
        w_local=w_local,
        w_inf=w_inf,
        th_local=th_local,
        tc_local=tc_local,
        alpha_hot=alpha_hot,
        alpha_cold=alpha_cold,
    )
