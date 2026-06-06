from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from physics import (
    EngineParameters,
    compute_cycle,
    copy_with,
    sample_cycle_path,
    scan_parameter,
    schwarzschild_radius_km,
)


def apply_plot_style():
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def ensure_output_dir(output_dir: str | Path) -> Path:
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_current_cycle_figure(params: EngineParameters, output_dir: str | Path) -> Path:
    output_dir = ensure_output_dir(output_dir)
    result = compute_cycle(params)
    volumes, pressures, states = sample_cycle_path(result, params.gamma)

    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    ax.plot(volumes * 1e3, pressures / 1e5, color="#005bbb", lw=2.2, label="循环轨迹")
    state_indices = [0, states[0], states[1], states[2]]
    ax.scatter((volumes[state_indices] * 1e3), (pressures[state_indices] / 1e5), color="#c1121f", zorder=3, label="状态点")
    for i, idx in enumerate(state_indices, start=1):
        ax.text(volumes[idx] * 1e3, pressures[idx] / 1e5, f"  {i}", fontsize=11, va="bottom")
    ax.set_xlabel("体积 V [L]")
    ax.set_ylabel("压强 P [bar]")
    ax.set_title("局部参考系下的卡诺循环 P-V 曲线")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()

    file_path = output_dir / "pv_cycle_default.png"
    fig.savefig(file_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return file_path


def save_radius_scan_figure(params: EngineParameters, output_dir: str | Path) -> Path:
    output_dir = ensure_output_dir(output_dir)
    rs = schwarzschild_radius_km(params.mass_solar)
    hot_values = np.linspace(max(params.r_hot_km * 0.8, 1.08 * rs), max(params.r_hot_km * 2.0, 1.6 * params.r_hot_km), 80)
    scan = scan_parameter(params, "r_hot_km", hot_values)

    fig, axes = plt.subplots(2, 1, figsize=(7.2, 8.2), sharex=True)
    axes[0].plot(scan.values, scan.eta_local, label=r"$\eta_{local}$", color="#c1121f", lw=2.0)
    axes[0].plot(scan.values, scan.eta_inf, label=r"$\eta_{\infty}$", color="#005bbb", lw=2.0)
    axes[0].set_ylabel("效率")
    axes[0].set_title("热源半径变化对效率的影响")
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    axes[1].plot(scan.values, scan.th_local, label=r"$T_{h,local}$", color="#e76f51", lw=2.0)
    axes[1].plot(scan.values, scan.tc_local, label=r"$T_{c,local}$", color="#457b9d", lw=2.0)
    axes[1].set_xlabel("热源半径 r_h [km]")
    axes[1].set_ylabel("局部温度 [K]")
    axes[1].grid(alpha=0.25)
    axes[1].legend()

    fig.tight_layout()
    file_path = output_dir / "radius_scan_hot.png"
    fig.savefig(file_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return file_path


def save_work_scan_figure(params: EngineParameters, output_dir: str | Path) -> Path:
    output_dir = ensure_output_dir(output_dir)
    rs = schwarzschild_radius_km(params.mass_solar)
    cold_values = np.linspace(max(params.r_cold_km * 0.8, 1.15 * rs), max(params.r_cold_km * 1.8, params.r_hot_km + 1.0), 80)
    scan = scan_parameter(params, "r_cold_km", cold_values)

    fig, axes = plt.subplots(2, 1, figsize=(7.2, 8.2), sharex=True)
    axes[0].plot(scan.values, scan.w_local, label=r"$W_{local}$", color="#2a9d8f", lw=2.0)
    axes[0].plot(scan.values, scan.w_inf, label=r"$W_{\infty}$", color="#264653", lw=2.0)
    axes[0].set_ylabel("单循环做功 [J]")
    axes[0].set_title("冷源半径变化对循环做功的影响")
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    axes[1].plot(scan.values, scan.alpha_cold, label=r"$\alpha_c$", color="#6a4c93", lw=2.0)
    axes[1].plot(scan.values, scan.alpha_hot, label=r"$\alpha_h$", color="#ff7f11", lw=2.0)
    axes[1].set_xlabel("冷源半径 r_c [km]")
    axes[1].set_ylabel("红移因子")
    axes[1].grid(alpha=0.25)
    axes[1].legend()

    fig.tight_layout()
    file_path = output_dir / "radius_scan_cold_work.png"
    fig.savefig(file_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return file_path


def save_field_comparison_figure(params: EngineParameters, output_dir: str | Path) -> Path:
    output_dir = ensure_output_dir(output_dir)
    strong = compute_cycle(params)
    weak_params = copy_with(params, mass_solar=0.9, r_hot_km=max(params.r_hot_km * 1.6, 14.0), r_cold_km=max(params.r_cold_km * 1.6, 20.0))
    weak = compute_cycle(weak_params)

    v_strong, p_strong, _ = sample_cycle_path(strong, params.gamma)
    v_weak, p_weak, _ = sample_cycle_path(weak, weak_params.gamma)

    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    ax.plot(v_strong * 1e3, p_strong / 1e5, color="#c1121f", lw=2.2, label="较强引力场")
    ax.plot(v_weak * 1e3, p_weak / 1e5, color="#005bbb", lw=2.2, label="较弱引力场")
    ax.set_xlabel("体积 V [L]")
    ax.set_ylabel("压强 P [bar]")
    ax.set_title("强弱引力场下的 P-V 循环比较")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()

    file_path = output_dir / "pv_compare_fields.png"
    fig.savefig(file_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return file_path


def save_summary_table(params: EngineParameters, output_dir: str | Path) -> Path:
    output_dir = ensure_output_dir(output_dir)
    result = compute_cycle(params)
    lines = [
        "参数,数值",
        f"中心质量[M_sun],{params.mass_solar:.3f}",
        f"热源半径[km],{params.r_hot_km:.3f}",
        f"冷源半径[km],{params.r_cold_km:.3f}",
        f"Th_inf[K],{params.th_inf:.3f}",
        f"Tc_inf[K],{params.tc_inf:.3f}",
        f"alpha_h,{result.alpha_hot:.6f}",
        f"alpha_c,{result.alpha_cold:.6f}",
        f"Th_local[K],{result.th_local:.6f}",
        f"Tc_local[K],{result.tc_local:.6f}",
        f"eta_local,{result.eta_local:.6f}",
        f"eta_inf,{result.eta_inf:.6f}",
        f"W_local[J],{result.w_local:.6f}",
        f"W_inf[J],{result.w_inf:.6f}",
    ]
    file_path = output_dir / "summary_default.csv"
    file_path.write_text("\n".join(lines), encoding="utf-8")
    return file_path


def export_report_assets(params: EngineParameters, output_dir: str | Path):
    apply_plot_style()
    output_dir = ensure_output_dir(output_dir)
    files = [
        save_current_cycle_figure(params, output_dir),
        save_radius_scan_figure(params, output_dir),
        save_work_scan_figure(params, output_dir),
        save_field_comparison_figure(params, output_dir),
        save_summary_table(params, output_dir),
    ]
    return files
