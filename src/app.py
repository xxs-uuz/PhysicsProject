from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import animation
from matplotlib.patches import Rectangle
from matplotlib.widgets import Button, Slider

from physics import EngineParameters, compute_cycle, sample_cycle_path
from report_plots import export_report_assets


def configure_matplotlib_fonts():
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


class ThermoVisualizer:
    def __init__(self):
        configure_matplotlib_fonts()
        self.params = EngineParameters()
        self.results = None
        self.path_v = None
        self.path_p = None
        self.state_offsets = None
        self.frame_stage_names = None
        self.frame_temperatures = None
        self.frame_alphas = None
        self.animating = True
        self.frame_index = 0

        self.rng = np.random.default_rng(7)
        self.particle_seed_x = self.rng.random(12)
        self.particle_seed_y = self.rng.random(12)

        self.fig = plt.figure(figsize=(16, 10.5))
        self.fig.canvas.manager.set_window_title("广义相对论热循环可视化")
        gs = self.fig.add_gridspec(
            nrows=14,
            ncols=12,
            left=0.05,
            right=0.975,
            top=0.95,
            bottom=0.06,
            hspace=1.25,
            wspace=0.8,
        )

        self.ax_pv = self.fig.add_subplot(gs[:6, :7])
        self.ax_engine = self.fig.add_subplot(gs[:6, 7:])
        self.ax_info = self.fig.add_subplot(gs[6:8, :])
        self.ax_info.axis("off")

        slider_grid = [
            ("mass_solar", "中心质量 M [M_sun]", 0.8, 4.0, self.params.mass_solar),
            ("r_hot_km", "热源半径 r_h [km]", 6.0, 30.0, self.params.r_hot_km),
            ("r_cold_km", "冷源半径 r_c [km]", 7.0, 40.0, self.params.r_cold_km),
            ("th_inf", "热源温度 T_h^inf [K]", 360.0, 900.0, self.params.th_inf),
            ("tc_inf", "冷源温度 T_c^inf [K]", 220.0, 500.0, self.params.tc_inf),
            ("n_mol", "物质的量 n [mol]", 0.5, 2.5, self.params.n_mol),
            ("gamma", "gamma", 1.20, 1.67, self.params.gamma),
            ("v1_liter", "初始体积 V1 [L]", 4.0, 16.0, self.params.v1_liter),
            ("expansion_ratio", "膨胀比 V2/V1", 1.10, 2.50, self.params.expansion_ratio),
        ]

        self.sliders = {}
        for idx, (name, label, min_v, max_v, init_v) in enumerate(slider_grid):
            row = 8 + idx // 2
            col = (idx % 2) * 6
            ax = self.fig.add_subplot(gs[row, col : col + 6])
            self.sliders[name] = Slider(
                ax=ax,
                label=label,
                valmin=min_v,
                valmax=max_v,
                valinit=init_v,
                valstep=(max_v - min_v) / 200.0,
            )
            self.sliders[name].label.set_fontsize(9.5)
            self.sliders[name].valtext.set_fontsize(9.2)
            self.sliders[name].on_changed(self.on_slider_change)

        ax_export = self.fig.add_subplot(gs[13, 0:4])
        ax_reset = self.fig.add_subplot(gs[13, 4:8])
        ax_toggle = self.fig.add_subplot(gs[13, 8:12])
        self.export_button = Button(ax_export, "导出结果图")
        self.reset_button = Button(ax_reset, "重置参数")
        self.toggle_button = Button(ax_toggle, "暂停动画")
        for button in (self.export_button, self.reset_button, self.toggle_button):
            button.label.set_fontsize(10.5)
        self.export_button.on_clicked(self.on_export_assets)
        self.reset_button.on_clicked(self.on_reset)
        self.toggle_button.on_clicked(self.on_toggle_animation)

        self.pv_line, = self.ax_pv.plot([], [], lw=2.2, color="#005bbb")
        self.pv_marker, = self.ax_pv.plot([], [], "o", color="#c1121f", markersize=8, animated=True)
        self.state_markers, = self.ax_pv.plot([], [], "s", color="#3a3a3a", markersize=5, alpha=0.65)

        self.engine_frame = Rectangle((0.25, 0.12), 0.5, 0.76, linewidth=2.0, edgecolor="#4f4f4f", facecolor="none")
        self.piston = Rectangle((0.27, 0.65), 0.46, 0.045, facecolor="#a0a0a0", edgecolor="#404040", animated=True)
        self.rod = Rectangle((0.47, 0.75), 0.06, 0.18, facecolor="#8d99ae", edgecolor="#404040", animated=True)
        self.chamber = Rectangle((0.27, 0.12), 0.46, 0.53, facecolor="#ffd166", alpha=0.35, edgecolor="none", animated=True)

        self.ax_engine.add_patch(self.engine_frame)
        self.ax_engine.add_patch(self.chamber)
        self.ax_engine.add_patch(self.piston)
        self.ax_engine.add_patch(self.rod)
        initial_offsets = np.column_stack([np.full_like(self.particle_seed_x, 0.5), np.full_like(self.particle_seed_y, 0.3)])
        self.particle_scatter = self.ax_engine.scatter(
            initial_offsets[:, 0],
            initial_offsets[:, 1],
            s=34,
            c=["#f77f00"] * len(self.particle_seed_x),
            alpha=0.85,
            edgecolors="none",
            animated=True,
        )
        self.cycle_label = self.ax_engine.text(
            0.03,
            0.95,
            "",
            transform=self.ax_engine.transAxes,
            fontsize=10.5,
            va="top",
            linespacing=1.35,
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "alpha": 0.85, "edgecolor": "#d0d0d0"},
            animated=True,
        )
        self.info_title = self.ax_info.text(
            0.01,
            0.95,
            "当前循环状态",
            fontsize=12,
            weight="bold",
            transform=self.ax_info.transAxes,
            va="top",
        )
        self.summary_label = self.ax_info.text(
            0.01,
            0.77,
            "",
            fontsize=10.5,
            transform=self.ax_info.transAxes,
            va="top",
            linespacing=1.55,
            bbox={"boxstyle": "round,pad=0.45", "facecolor": "#f7f7f7", "edgecolor": "#d8d8d8"},
        )
        self.error_label = self.ax_info.text(
            0.62,
            0.77,
            "",
            fontsize=10.5,
            color="#c1121f",
            transform=self.ax_info.transAxes,
            va="top",
            wrap=True,
            bbox={"boxstyle": "round,pad=0.45", "facecolor": "#fff7f7", "edgecolor": "#f0b0b0"},
        )
        self.help_label = self.ax_info.text(
            0.62,
            0.33,
            "操作建议:\n1. 先调节热源与冷源半径\n2. 再观察 P-V 曲线与效率变化\n3. 可点击“导出结果图”生成报告配图",
            fontsize=9.5,
            color="#404040",
            transform=self.ax_info.transAxes,
            va="top",
            linespacing=1.4,
            bbox={"boxstyle": "round,pad=0.45", "facecolor": "#f9fbff", "edgecolor": "#d2dff0"},
        )

        self.ax_pv.set_title("局部观测下的 P-V 循环")
        self.ax_pv.set_xlabel("体积 V [m^3]")
        self.ax_pv.set_ylabel("压强 P [Pa]")
        self.ax_pv.grid(alpha=0.25)

        self.ax_engine.set_title("气缸-活塞示意")
        self.ax_engine.set_xlim(0, 1)
        self.ax_engine.set_ylim(0, 1)
        self.ax_engine.set_aspect("equal")
        self.ax_engine.axis("off")

        self.refresh_model()
        self.anim = animation.FuncAnimation(
            self.fig,
            self.update_animation,
            init_func=self.init_animation_artists,
            interval=70,
            blit=True,
            cache_frame_data=False,
        )

    def read_params(self):
        return EngineParameters(
            mass_solar=self.sliders["mass_solar"].val,
            r_hot_km=self.sliders["r_hot_km"].val,
            r_cold_km=self.sliders["r_cold_km"].val,
            th_inf=self.sliders["th_inf"].val,
            tc_inf=self.sliders["tc_inf"].val,
            n_mol=self.sliders["n_mol"].val,
            gamma=self.sliders["gamma"].val,
            v1_liter=self.sliders["v1_liter"].val,
            expansion_ratio=self.sliders["expansion_ratio"].val,
        )

    def on_slider_change(self, _):
        self.refresh_model()

    def on_reset(self, _):
        defaults = EngineParameters()
        for key, slider in self.sliders.items():
            slider.reset()
            slider.set_val(getattr(defaults, key))

    def on_toggle_animation(self, _):
        self.animating = not self.animating
        self.toggle_button.label.set_text("暂停动画" if self.animating else "继续动画")

    def on_export_assets(self, _):
        if self.results is None:
            self.error_label.set_text("参数无效，无法导出结果图。")
            self.fig.canvas.draw_idle()
            return
        assets_dir = Path(__file__).resolve().parents[1] / "assets"
        files = export_report_assets(self.params, assets_dir)
        self.error_label.set_text(
            "已导出结果到 assets/:\n"
            + "\n".join(path.name for path in files)
        )
        self.fig.canvas.draw_idle()

    def refresh_model(self):
        self.params = self.read_params()
        self.frame_index = 0
        try:
            self.results = compute_cycle(self.params)
            self.path_v, self.path_p, self.state_offsets = sample_cycle_path(self.results, self.params.gamma)
            self.prepare_animation_frames()
            self.error_label.set_text("")
            self.draw_cycle()
            self.update_summary()
            self.update_animation_artists(0)
        except ValueError as exc:
            self.results = None
            self.path_v = None
            self.path_p = None
            self.frame_stage_names = None
            self.frame_temperatures = None
            self.frame_alphas = None
            self.error_label.set_text(f"参数无效: {exc}")
            self.summary_label.set_text(
                "请调整参数，使两热源都位于史瓦西半径之外，\n"
                "并保证局部高温源温度仍高于局部低温源。"
            )
            self.pv_line.set_data([], [])
            self.pv_marker.set_data([], [])
            self.state_markers.set_data([], [])
            self.cycle_label.set_text("等待合法参数")
            self.fig.canvas.draw_idle()

    def draw_cycle(self):
        if self.results is None:
            return

        self.pv_line.set_data(self.path_v, self.path_p)
        state_indices = [
            0,
            self.state_offsets[0],
            self.state_offsets[1],
            self.state_offsets[2],
        ]
        self.state_markers.set_data(self.path_v[state_indices], self.path_p[state_indices])

        self.ax_pv.set_xlim(0.9 * self.results.v1, 1.05 * self.results.v3)
        self.ax_pv.set_ylim(0.85 * self.results.p3, 1.12 * self.results.p1)
        self.fig.canvas.draw_idle()

    def update_summary(self):
        result = self.results
        if result is None:
            return

        summary = (
            f"史瓦西半径 rs: {result.schwarzschild_radius_km:6.2f} km\n"
            f"红移因子: alpha_h = {result.alpha_hot:5.3f}, alpha_c = {result.alpha_cold:5.3f}\n"
            f"局部温度: T_h = {result.th_local:7.2f} K, T_c = {result.tc_local:7.2f} K\n"
            f"热机效率: eta_local = {result.eta_local:6.3f}, eta_inf = {result.eta_inf:6.3f}\n"
            f"单循环做功: W_local = {result.w_local:8.2f} J, W_inf = {result.w_inf:8.2f} J"
        )
        self.summary_label.set_text(summary)

    def prepare_animation_frames(self):
        total = len(self.path_v)
        segment_len = total // 4
        stage_names = np.empty(total, dtype=object)
        temperatures = np.empty(total)
        alphas = np.empty(total)

        for idx in range(total):
            stage = idx // segment_len
            if stage == 0:
                stage_names[idx] = "高温等温膨胀"
                temperatures[idx] = self.results.th_local
                alphas[idx] = self.results.alpha_hot
            elif stage == 1:
                frac = (idx - segment_len) / segment_len
                stage_names[idx] = "绝热膨胀"
                temperatures[idx] = self.results.th_local + frac * (self.results.tc_local - self.results.th_local)
                alphas[idx] = self.results.alpha_hot + frac * (self.results.alpha_cold - self.results.alpha_hot)
            elif stage == 2:
                stage_names[idx] = "低温等温压缩"
                temperatures[idx] = self.results.tc_local
                alphas[idx] = self.results.alpha_cold
            else:
                frac = (idx - 3 * segment_len) / segment_len
                stage_names[idx] = "绝热压缩"
                temperatures[idx] = self.results.tc_local + frac * (self.results.th_local - self.results.tc_local)
                alphas[idx] = self.results.alpha_cold + frac * (self.results.alpha_hot - self.results.alpha_cold)

        self.frame_stage_names = stage_names
        self.frame_temperatures = temperatures
        self.frame_alphas = alphas

    def init_animation_artists(self):
        if self.results is not None and self.path_v is not None:
            self.update_animation_artists(0)
        return self.get_animated_artists()

    def get_animated_artists(self):
        return [self.pv_marker, self.piston, self.rod, self.chamber, self.particle_scatter, self.cycle_label]

    def update_engine_diagram(self, idx: int, stage_name: str, local_temp: float, alpha: float):
        current_v = self.path_v[idx]
        chamber_min_y = 0.12
        chamber_max_h = 0.72
        normalized = (current_v - self.results.v1) / max(self.results.v3 - self.results.v1, 1e-12)
        normalized = np.clip(normalized, 0.0, 1.0)
        gas_height = 0.24 + normalized * (chamber_max_h - 0.24)
        piston_y = chamber_min_y + gas_height

        self.chamber.set_height(gas_height)
        self.chamber.set_facecolor(self.temperature_to_color(local_temp))
        self.piston.set_y(piston_y)
        self.rod.set_y(piston_y + 0.045)
        self.rod.set_height(0.93 - (piston_y + 0.045))

        particle_box_height = max(gas_height - 0.03, 0.04)
        particle_box_width = 0.42
        particle_left = 0.29
        particle_bottom = 0.135
        phase = 0.22 * idx
        x = particle_left + particle_box_width * self.particle_seed_x
        y = particle_bottom + particle_box_height * ((self.particle_seed_y + 0.08 * np.sin(phase + np.arange(len(self.particle_seed_y)))) % 1.0)
        offsets = np.column_stack([x, y])
        color = self.temperature_to_color(local_temp)
        self.particle_scatter.set_offsets(offsets)
        self.particle_scatter.set_facecolor([color])

        self.cycle_label.set_text(
            f"{stage_name}\n"
            f"V = {current_v * 1e3:5.2f} L\n"
            f"T_local = {local_temp:6.1f} K\n"
            f"alpha = {alpha:5.3f}"
        )

    def update_animation_artists(self, idx: int):
        stage_name = self.frame_stage_names[idx]
        local_temp = self.frame_temperatures[idx]
        alpha = self.frame_alphas[idx]
        self.pv_marker.set_data([self.path_v[idx]], [self.path_p[idx]])
        self.update_engine_diagram(idx, stage_name, local_temp, alpha)

    @staticmethod
    def temperature_to_color(temp: float):
        low = np.array([72, 149, 239]) / 255.0
        high = np.array([228, 79, 46]) / 255.0
        mix = np.clip((temp - 250.0) / 700.0, 0.0, 1.0)
        return low * (1.0 - mix) + high * mix

    def update_animation(self, _):
        if self.results is None or self.path_v is None:
            return []
        if self.animating:
            self.frame_index = (self.frame_index + 1) % len(self.path_v)

        self.update_animation_artists(self.frame_index)
        return self.get_animated_artists()


def main():
    configure_matplotlib_fonts()
    app = ThermoVisualizer()
    plt.show()
    return app


if __name__ == "__main__":
    main()
