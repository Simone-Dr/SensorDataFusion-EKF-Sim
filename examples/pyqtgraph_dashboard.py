"""
PyQtGraph dashboard for the Mountain Pass simulation with sensor config and KF/EKF.

Run: `python examples/pyqtgraph_dashboard.py`
Deps: pyqtgraph, PyQt5 (or PySide6), PyOpenGL, numpy
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from dataclasses import dataclass
from typing import List

import numpy as np
from PyQt5 import QtCore, QtWidgets
import pyqtgraph as pg
import pyqtgraph.opengl as gl
try:
    from OpenGL import GL
except Exception:  # PyOpenGL might be missing
    GL = None

from sefu.ground_truth_sim.mountain_pass import MountainPass, MountainPassParams
from sefu.measurements.radar import Sensor
from sefu.filters.kalman import KalmanFilter


@dataclass
class SensorWidgets:
    x: QtWidgets.QDoubleSpinBox
    y: QtWidgets.QDoubleSpinBox
    z: QtWidgets.QDoubleSpinBox
    sigma_r: QtWidgets.QDoubleSpinBox
    sigma_phi: QtWidgets.QDoubleSpinBox
    measure_every: QtWidgets.QSpinBox


class Dashboard(QtWidgets.QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Sensor Data Fusion – PyQtGraph")
        self.resize(1500, 850)

        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.on_tick)
        self.elapsed = QtCore.QElapsedTimer()

        self.max_sensors = 8
        self.sim: MountainPass | None = None
        self.kf: KalmanFilter | None = None
        self.sensors: List[Sensor] = []

        self.gt_pos: List[np.ndarray] = []
        self.kf_pos: List[np.ndarray] = []
        self.kf_smooth_pos: List[np.ndarray] = []
        self.meas_pos: List[List[np.ndarray]] = []
        self.meas_last: List[np.ndarray | None] = []
        self.meas_cov: List[np.ndarray | None] = []
        self.meas_last_polar: List[tuple[float, float] | None] = []
        self.hist_x_filt: List[np.ndarray] = []
        self.hist_P_filt: List[np.ndarray] = []
        self.hist_x_pred: List[np.ndarray] = []
        self.hist_P_pred: List[np.ndarray] = []
        self.hist_F: List[np.ndarray] = []
        self.t_series: List[float] = []
        self.v_series: List[float] = []
        self.a_series: List[float] = []
        self.at_series: List[float] = []

        self._build_ui()
        self._build_plots()
        self._connect_signals()
        self._update_filter_label()
        self.render_preview()
        self._update_sensor_visibility()

    def _build_ui(self) -> None:
        main = QtWidgets.QHBoxLayout(self)
        controls_layout = QtWidgets.QVBoxLayout()

        # Ground truth controls
        gt_group = QtWidgets.QGroupBox("Ground Truth Parameters")
        gt_form = QtWidgets.QFormLayout(gt_group)
        self.v_kmh = QtWidgets.QDoubleSpinBox()
        self.v_kmh.setRange(0.1, 200.0)
        self.v_kmh.setValue(20.0)
        self.ax_km = QtWidgets.QDoubleSpinBox()
        self.ax_km.setRange(0.1, 200.0)
        self.ax_km.setValue(10.0)
        self.ay_km = QtWidgets.QDoubleSpinBox()
        self.ay_km.setRange(0.0, 50.0)
        self.ay_km.setValue(1.0)
        self.az_km = QtWidgets.QDoubleSpinBox()
        self.az_km.setRange(0.0, 50.0)
        self.az_km.setValue(1.0)
        self.dt = QtWidgets.QDoubleSpinBox()
        self.dt.setRange(0.1, 10.0)
        self.dt.setSingleStep(0.1)
        self.dt.setValue(2.0)
        gt_form.addRow("Speed v [km/h]", self.v_kmh)
        gt_form.addRow("Path length x [km]", self.ax_km)
        gt_form.addRow("Amplitude y [km]", self.ay_km)
        gt_form.addRow("Amplitude z [km]", self.az_km)
        gt_form.addRow("Simulation dt [s]", self.dt)

        # Sensor controls
        sensor_group = QtWidgets.QGroupBox("Sensors")
        self.sensor_layout = QtWidgets.QVBoxLayout(sensor_group)
        self.sensor_count = QtWidgets.QSpinBox()
        self.sensor_count.setRange(1, self.max_sensors)
        self.sensor_count.setValue(2)
        self.sensor_layout.addWidget(QtWidgets.QLabel("Number of sensors"))
        self.sensor_layout.addWidget(self.sensor_count)

        self.sensor_widgets: List[SensorWidgets] = []
        self.sensor_groups: List[QtWidgets.QGroupBox] = []
        for idx in range(1, self.max_sensors + 1):
            self._add_sensor_group(idx)

        self.show_sensor_positions = QtWidgets.QCheckBox("Show sensor positions")
        self.show_sensor_positions.setChecked(False)
        self.show_sensor_dirs = QtWidgets.QCheckBox("Show sensor direction lines")
        self.show_sensor_dirs.setChecked(True)
        self.show_kf_ellipse = QtWidgets.QCheckBox("Show KF uncertainty ellipse")
        self.show_kf_ellipse.setChecked(True)
        self.show_meas_ellipses = QtWidgets.QCheckBox("Show measurement ellipses")
        self.show_meas_ellipses.setChecked(True)
        self.show_meas_banana = QtWidgets.QCheckBox("Show polar measurement contours (banana)")
        self.show_meas_banana.setChecked(False)
        self.show_meas_arcs = QtWidgets.QCheckBox("Show measurement arcs (3D)")
        self.show_meas_arcs.setChecked(False)
        self.sensor_layout.addWidget(self.show_sensor_positions)
        self.sensor_layout.addWidget(self.show_sensor_dirs)
        self.sensor_layout.addWidget(self.show_kf_ellipse)
        self.sensor_layout.addWidget(self.show_meas_ellipses)
        self.sensor_layout.addWidget(self.show_meas_banana)
        self.sensor_layout.addWidget(self.show_meas_arcs)

        self.time_scale_label = QtWidgets.QLabel("Simulation time: 0 s (represents 0 min)")
        self.time_scale_label.setWordWrap(True)
        self.sensor_layout.addWidget(self.time_scale_label)

        # Filter controls
        filter_group = QtWidgets.QGroupBox("Filter")
        filter_layout = QtWidgets.QVBoxLayout(filter_group)
        filter_layout.addWidget(QtWidgets.QLabel("Filter type"))
        self.filter_choice = QtWidgets.QComboBox()
        self.filter_choice.addItem("Kalman (cartesian)", userData="kf")
        self.filter_choice.addItem("Extended Kalman (radar)", userData="ekf")
        filter_layout.addWidget(self.filter_choice)

        # Run controls
        run_group = QtWidgets.QGroupBox("Run")
        run_layout = QtWidgets.QVBoxLayout(run_group)
        self.btn_start = QtWidgets.QPushButton("Live run")
        self.btn_stop = QtWidgets.QPushButton("Pause")
        self.btn_reset = QtWidgets.QPushButton("Reset")
        self.btn_retrodict = QtWidgets.QPushButton("Retrodict")
        self.btn_start.clicked.connect(self.start_run)
        self.btn_stop.clicked.connect(self.stop_run)
        self.btn_reset.clicked.connect(self.reset_run)
        self.btn_retrodict.clicked.connect(self.run_retrodict)
        run_layout.addWidget(self.btn_start)
        run_layout.addWidget(self.btn_stop)
        run_layout.addWidget(self.btn_reset)
        run_layout.addWidget(self.btn_retrodict)

        controls_layout.addWidget(gt_group)
        controls_layout.addWidget(sensor_group)
        controls_layout.addWidget(filter_group)
        controls_layout.addWidget(run_group)
        self.debug_label = None
        controls_layout.addStretch(1)

        controls_widget = QtWidgets.QWidget()
        controls_widget.setLayout(controls_layout)
        controls_scroll = QtWidgets.QScrollArea()
        controls_scroll.setWidgetResizable(True)
        controls_scroll.setWidget(controls_widget)

        # Plots container (resizable splitters)
        self.plots_container = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        main_splitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        main_splitter.addWidget(controls_scroll)
        main_splitter.addWidget(self.plots_container)
        main_splitter.setStretchFactor(0, 1)
        main_splitter.setStretchFactor(1, 3)
        main.addWidget(main_splitter)

    def _build_plots(self) -> None:
        pg.setConfigOptions(antialias=True, background="w", foreground="k")

        # 3D plot
        self.view3d = gl.GLViewWidget()
        self.view3d.setMinimumSize(400, 300)
        self.view3d.setCameraPosition(distance=80000)
        self.view3d.setBackgroundColor((25, 25, 25))
        grid = gl.GLGridItem()
        grid.scale(10000, 10000, 10000)
        self.view3d.addItem(grid)
        axis = gl.GLAxisItem()
        axis.setSize(20000, 20000, 20000)
        self.view3d.addItem(axis)
        origin = gl.GLScatterPlotItem(pos=np.array([[0.0, 0.0, 0.0]]), color=(1.0, 1.0, 1.0, 0.8), size=6)
        self.view3d.addItem(origin)

        self.gt_color = (0.9, 0.9, 0.9, 1.0)
        self.kf_color = (0.15, 0.7, 1.0, 1.0)
        self.v_color = (0.2, 0.8, 0.4, 1.0)
        self.a_color = (1.0, 0.5, 0.15, 1.0)
        self.sensor_color = (0.1, 0.1, 0.1, 0.9)
        palette = [
            (1.00, 0.23, 0.19, 0.85),
            (0.13, 0.59, 0.95, 0.85),
            (0.30, 0.69, 0.31, 0.85),
            (1.00, 0.60, 0.00, 0.85),
            (0.55, 0.34, 0.29, 0.85),
            (0.60, 0.15, 0.69, 0.85),
            (0.00, 0.74, 0.83, 0.85),
            (0.91, 0.12, 0.39, 0.85),
        ]
        self.meas_colors = [palette[i % len(palette)] for i in range(self.max_sensors)]
        self.gt_line_3d = gl.GLLinePlotItem(color=self.gt_color, width=2)
        self.kf_line_3d = gl.GLLinePlotItem(color=self.kf_color, width=4)
        self.kf_smooth_color = (1.0, 0.9, 0.2, 1.0)
        self.kf_smooth_line_3d = gl.GLLinePlotItem(color=self.kf_smooth_color, width=3)
        self.v_line_3d = gl.GLLinePlotItem(color=self.v_color, width=4)
        self.a_line_3d = gl.GLLinePlotItem(color=self.a_color, width=4)
        self.view3d.addItem(self.gt_line_3d)
        self.view3d.addItem(self.kf_line_3d)
        self.view3d.addItem(self.kf_smooth_line_3d)
        self.kf_scatter_3d = gl.GLScatterPlotItem(color=self.kf_color, size=8)
        self.view3d.addItem(self.kf_scatter_3d)
        self.view3d.addItem(self.v_line_3d)
        self.view3d.addItem(self.a_line_3d)

        self.meas_arcs_3d: List[gl.GLLinePlotItem] = []
        for idx in range(self.max_sensors):
            color = self.meas_colors[idx]
            arc_color = (color[0], color[1], color[2], 0.35)
            item = gl.GLLinePlotItem(color=arc_color, width=1)
            self.view3d.addItem(item)
            self.meas_arcs_3d.append(item)

        self.meas_scatter_3d: List[gl.GLScatterPlotItem] = []
        for idx in range(self.max_sensors):
            item = gl.GLScatterPlotItem(color=self.meas_colors[idx], size=4)
            self.view3d.addItem(item)
            self.meas_scatter_3d.append(item)

        self.sensor_scatter_3d = []
        for idx in range(self.max_sensors):
            color = self.meas_colors[idx]
            item = gl.GLScatterPlotItem(color=color, size=8)
            self.view3d.addItem(item)
            self.sensor_scatter_3d.append(item)
        self.sensor_dirs_3d = []
        for idx in range(self.max_sensors):
            color = self.meas_colors[idx]
            dir_color = (color[0] * 0.7, color[1] * 0.7, color[2] * 0.7, 0.35)
            item = gl.GLLinePlotItem(color=dir_color, width=2)
            self.view3d.addItem(item)
            self.sensor_dirs_3d.append(item)

        # 2D plot
        self.plot2d = pg.PlotWidget()
        self.plot2d.setAspectLocked(True)
        self.plot2d.showGrid(x=True, y=True, alpha=0.2)
        self.plot2d.addLegend(offset=(10, 10))
        self.gt_line_2d = self.plot2d.plot(pen=pg.mkPen((80, 80, 80), width=3), name="Ground truth")
        self.kf_line_2d = self.plot2d.plot(pen=pg.mkPen((40, 180, 255), width=3), name="KF estimate")
        self.kf_smooth_line_2d = self.plot2d.plot(pen=pg.mkPen((255, 220, 60), width=2), name="KF smoothed")
        self.v_line_2d = self.plot2d.plot(pen=pg.mkPen((60, 200, 120), width=3), name="v vector")
        self.a_line_2d = self.plot2d.plot(pen=pg.mkPen((255, 140, 40), width=3), name="a vector")
        self.kf_ellipse_2d = self.plot2d.plot(pen=pg.mkPen((200, 80, 200), width=2), name="KF 95% ellipse")
        self.meas_scatter_2d = []
        for idx in range(self.max_sensors):
            color = self.meas_colors[idx]
            fade = (int(color[0] * 255), int(color[1] * 255), int(color[2] * 255), 140)
            item = pg.ScatterPlotItem(pen=None, brush=pg.mkBrush(*fade), size=4)
            self.plot2d.addItem(item)
            self.meas_scatter_2d.append(item)
        self.meas_ellipse_2d = []
        for idx in range(self.max_sensors):
            color = self.meas_colors[idx]
            pen = pg.mkPen(*(int(c * 255) for c in color[:3]), 160, width=1)
            ellipse = self.plot2d.plot(pen=pen)
            self.meas_ellipse_2d.append(ellipse)
        self.meas_banana_2d = []
        for idx in range(self.max_sensors):
            color = self.meas_colors[idx]
            pen = pg.mkPen(int(color[0] * 255), int(color[1] * 255), int(color[2] * 255), 120, width=2)
            banana = pg.PlotCurveItem(pen=pen)
            self.plot2d.addItem(banana)
            self.meas_banana_2d.append(banana)
        self.sensor_scatter_2d = []
        for idx in range(self.max_sensors):
            color = self.meas_colors[idx]
            item = pg.ScatterPlotItem(pen=None, brush=pg.mkBrush(*(int(c * 255) for c in color)), size=10)
            self.plot2d.addItem(item)
            self.sensor_scatter_2d.append(item)
        self.kf_scatter_2d = pg.ScatterPlotItem(
            pen=None, brush=pg.mkBrush(40, 180, 255, 200), size=9
        )
        self.plot2d.addItem(self.kf_scatter_2d)
        self.sensor_dirs_2d = []
        for idx in range(self.max_sensors):
            color = self.meas_colors[idx]
            pen = pg.mkPen(int(color[0] * 200), int(color[1] * 200), int(color[2] * 200), 120, width=2)
            item = pg.PlotCurveItem(pen=pen)
            self.plot2d.addItem(item)
            self.sensor_dirs_2d.append(item)

        # Metrics plots
        self.v_plot = pg.PlotWidget()
        self.a_plot = pg.PlotWidget()
        self.at_plot = pg.PlotWidget()
        for w, label in (
            (self.v_plot, "|v| [m/s]"),
            (self.a_plot, "|a| [m/s^2]"),
            (self.at_plot, "a_t [m/s^2]"),
        ):
            w.showGrid(x=True, y=True, alpha=0.2)
            w.setLabel("left", label)
            w.setLabel("bottom", "t [s]")
        self.v_curve = self.v_plot.plot(pen=pg.mkPen((40, 120, 220), width=2))
        self.a_curve = self.a_plot.plot(pen=pg.mkPen((220, 90, 50), width=2))
        self.at_curve = self.at_plot.plot(pen=pg.mkPen((60, 180, 90), width=2))
        self.v_plot.enableAutoRange(True, True)
        self.a_plot.enableAutoRange(True, True)
        self.at_plot.enableAutoRange(True, True)

        metrics_split = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        metrics_split.addWidget(self.v_plot)
        metrics_split.addWidget(self.a_plot)
        metrics_split.addWidget(self.at_plot)
        metrics_split.setStretchFactor(0, 1)
        metrics_split.setStretchFactor(1, 1)
        metrics_split.setStretchFactor(2, 1)

        self.plots_container.addWidget(self.view3d)
        self.plots_container.addWidget(self.plot2d)
        self.plots_container.addWidget(metrics_split)
        self.plots_container.setStretchFactor(0, 3)
        self.plots_container.setStretchFactor(1, 2)
        self.plots_container.setStretchFactor(2, 1)

    def _connect_signals(self) -> None:
        for w in (self.v_kmh, self.ax_km, self.ay_km, self.az_km, self.dt):
            w.valueChanged.connect(self._on_params_changed)
        self.sensor_count.valueChanged.connect(self._on_sensor_count_changed)
        for w in self.sensor_widgets:
            w.x.valueChanged.connect(self._on_params_changed)
            w.y.valueChanged.connect(self._on_params_changed)
            w.z.valueChanged.connect(self._on_params_changed)
            w.sigma_r.valueChanged.connect(self._on_params_changed)
            w.sigma_phi.valueChanged.connect(self._on_params_changed)
            w.measure_every.valueChanged.connect(self._on_params_changed)
        self.show_sensor_positions.stateChanged.connect(self._on_params_changed)
        self.show_sensor_dirs.stateChanged.connect(self._on_params_changed)
        self.show_kf_ellipse.stateChanged.connect(self._on_params_changed)
        self.show_meas_ellipses.stateChanged.connect(self._on_params_changed)
        self.show_meas_banana.stateChanged.connect(self._on_params_changed)
        self.show_meas_arcs.stateChanged.connect(self._on_params_changed)
        self.filter_choice.currentIndexChanged.connect(self._on_filter_changed)

    def _on_filter_changed(self) -> None:
        self._update_filter_label()
        self._on_params_changed()

    def _use_ekf(self) -> bool:
        return self.filter_choice.currentData() == "ekf"

    def _update_filter_label(self) -> None:
        label = "EKF estimate" if self._use_ekf() else "KF estimate"
        if hasattr(self.kf_line_2d, "setName"):
            self.kf_line_2d.setName(label)
        else:
            self.kf_line_2d.opts["name"] = label

    def _on_params_changed(self) -> None:
        if self.timer.isActive():
            return
        self.render_preview()

    def _on_sensor_count_changed(self) -> None:
        self._update_sensor_visibility()
        self._on_params_changed()

    def _update_sensor_visibility(self) -> None:
        count = self.sensor_count.value()
        for idx, group in enumerate(self.sensor_groups, start=1):
            group.setVisible(idx <= count)

    def _add_sensor_group(self, idx: int) -> None:
        row = QtWidgets.QGroupBox(f"Sensor {idx}")
        form = QtWidgets.QFormLayout(row)
        sx = QtWidgets.QDoubleSpinBox()
        sy = QtWidgets.QDoubleSpinBox()
        sz = QtWidgets.QDoubleSpinBox()
        sr = QtWidgets.QDoubleSpinBox()
        sp = QtWidgets.QDoubleSpinBox()
        me = QtWidgets.QSpinBox()
        for w in (sx, sy, sz):
            w.setRange(-1e6, 1e6)
            w.setSingleStep(1000.0)
        default_x = 0.0 if idx == 1 else (100_000.0 if idx == 2 else 0.0)
        default_y = 100_000.0 if idx == 1 else (0.0 if idx == 2 else 0.0)
        sx.setValue(default_x)
        sy.setValue(default_y)
        sz.setValue(10_000.0)
        sr.setRange(0.1, 1000.0)
        sr.setValue(10.0)
        sp.setRange(0.01, 10.0)
        sp.setValue(0.1)
        me.setRange(1, 1000)
        me.setValue(1)
        form.addRow("x [m]", sx)
        form.addRow("y [m]", sy)
        form.addRow("z [m]", sz)
        form.addRow("sigma_r [m]", sr)
        form.addRow("sigma_phi [deg]", sp)
        form.addRow("measure every N steps", me)
        self.sensor_layout.addWidget(row)
        self.sensor_widgets.append(SensorWidgets(sx, sy, sz, sr, sp, me))
        self.sensor_groups.append(row)

    def build_sensors(self) -> List[Sensor]:
        sensors = []
        count = self.sensor_count.value()
        for idx in range(count):
            w = self.sensor_widgets[idx]
            sensors.append(Sensor(
                xs_m=w.x.value(),
                ys_m=w.y.value(),
                zs_m=w.z.value(),
                sigma_r=w.sigma_r.value(),
                sigma_phi_deg=w.sigma_phi.value(),
                measure_every=w.measure_every.value(),
            ))
        return sensors

    def reset_run(self) -> None:
        self.timer.stop()
        self.btn_stop.setText("Pause")
        self.sim = None
        self.kf = None
        self.sensors = []
        self.gt_pos.clear()
        self.kf_pos.clear()
        self.kf_smooth_pos.clear()
        self.meas_pos.clear()
        self.meas_last.clear()
        self.meas_cov.clear()
        self.meas_last_polar.clear()
        self.t_series.clear()
        self.v_series.clear()
        self.a_series.clear()
        self.at_series.clear()
        self.hist_x_filt.clear()
        self.hist_P_filt.clear()
        self.hist_x_pred.clear()
        self.hist_P_pred.clear()
        self.hist_F.clear()
        self.render_preview()

    def start_run(self) -> None:
        params = MountainPassParams(
            v_kmh=self.v_kmh.value(),
            ax_km=self.ax_km.value(),
            ay_km=self.ay_km.value(),
            az_km=self.az_km.value(),
        )
        self.sim = MountainPass(params)
        self.sim.reset()
        self.kf = KalmanFilter(
            x0=np.zeros(6, dtype=float),
            P0=np.diag([1e6, 1e6, 1e6, 1e3, 1e3, 1e3]),
            _dt = float(self.dt.value())
        )
        self.sensors = self.build_sensors()
        if self.sensors:
            state0 = self.sim.state(self.sim.t)
            rho, phi = self.sensors[0].measure(state0)
            mx = self.sensors[0].xs_m + rho * np.cos(phi)
            my = self.sensors[0].ys_m + rho * np.sin(phi)
            self.kf.x[:3] = np.array([mx, my, 0.0], dtype=float)
            self.kf.x[3:6] = 0.0
        self.meas_pos = [[] for _ in range(len(self.sensors))]
        self.meas_last = [None for _ in range(len(self.sensors))]
        self.meas_cov = [None for _ in range(len(self.sensors))]
        self.meas_last_polar = [None for _ in range(len(self.sensors))]
        self.gt_pos.clear()
        self.kf_pos.clear()
        self.kf_smooth_pos.clear()
        self.t_series.clear()
        self.v_series.clear()
        self.a_series.clear()
        self.at_series.clear()
        self.hist_x_filt.clear()
        self.hist_P_filt.clear()
        self.hist_x_pred.clear()
        self.hist_P_pred.clear()
        self.hist_F.clear()
        self.step_idx = 0

        self.timer.start(30)
        self.elapsed.start()
        self.btn_stop.setText("Pause")

    def render_preview(self) -> None:
        params = MountainPassParams(
            v_kmh=self.v_kmh.value(),
            ax_km=self.ax_km.value(),
            ay_km=self.ay_km.value(),
            az_km=self.az_km.value(),
        )
        sim = MountainPass(params)
        states = list(sim.iter_steps(dt=float(self.dt.value())))
        self.gt_pos = [s.r.astype(float) for s in states]
        v_mag, a_mag, at_mag = sim.magnitudes(states)
        self.t_series = [s.t for s in states]
        self.v_series = [float(v) for v in v_mag]
        self.a_series = [float(a) for a in a_mag]
        self.at_series = [float(a) for a in at_mag]
        self.kf_pos.clear()
        self.kf_smooth_pos.clear()
        self.meas_pos = [[] for _ in range(self.sensor_count.value())]
        self.meas_last = [None for _ in range(self.sensor_count.value())]
        self.meas_cov = [None for _ in range(self.sensor_count.value())]
        self.meas_last_polar = [None for _ in range(self.sensor_count.value())]
        self.sensors = self.build_sensors()
        self._update_plots()

    def run_retrodict(self) -> None:
        if self.kf is None or not self.hist_x_filt:
            return
        history = {
            "x_filt": self.hist_x_filt,
            "P_filt": self.hist_P_filt,
            "x_pred": self.hist_x_pred,
            "P_pred": self.hist_P_pred,
            "F": self.hist_F,
        }
        smooth = self.kf.retrodict(history)
        if not smooth:
            return
        x_smooth, _ = smooth
        self.kf_smooth_pos = [np.array([x[0], x[1], x[2]], dtype=float) for x in x_smooth]
        self._update_plots()
    @staticmethod
    def _ellipse_points(P_xy: np.ndarray, center: np.ndarray, *, chi2: float, num: int) -> tuple[np.ndarray, np.ndarray]:
        vals, vecs = np.linalg.eigh(P_xy)
        order = np.argsort(vals)[::-1]
        vals = vals[order]
        vecs = vecs[:, order]
        vals = np.maximum(vals, 0.0)
        a = np.sqrt(chi2 * vals[0])
        b = np.sqrt(chi2 * vals[1])
        theta = np.linspace(0.0, 2.0 * np.pi, num)
        circle = np.stack([a * np.cos(theta), b * np.sin(theta)], axis=0)
        rot = vecs @ circle
        ex = rot[0, :] + center[0]
        ey = rot[1, :] + center[1]
        return ex, ey

    @staticmethod
    def _polar_contour_points(
        rho: float,
        phi: float,
        R_polar: np.ndarray,
        sensor_pos: np.ndarray,
        *,
        chi2: float,
        num: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        vals, vecs = np.linalg.eigh(R_polar)
        vals = np.maximum(vals, 0.0)
        L = vecs @ np.diag(np.sqrt(vals))
        theta = np.linspace(0.0, 2.0 * np.pi, num)
        circle = np.stack([np.cos(theta), np.sin(theta)], axis=0)
        offsets = np.sqrt(chi2) * (L @ circle)
        rho_s = rho + offsets[0, :]
        phi_s = phi + offsets[1, :]
        xs = float(sensor_pos[0])
        ys = float(sensor_pos[1])
        x = xs + rho_s * np.cos(phi_s)
        y = ys + rho_s * np.sin(phi_s)
        invalid = rho_s <= 0.0
        if invalid.any():
            x = x.copy()
            y = y.copy()
            x[invalid] = np.nan
            y[invalid] = np.nan
        return x, y

    @staticmethod
    def _measurement_arc_points(
        rho: float,
        phi: float,
        sensor_pos: np.ndarray,
        *,
        num: int = 200,
        front_only: bool = True,
    ) -> np.ndarray:
        xs, ys, zs = sensor_pos
        R = float(np.sqrt(rho**2 + zs**2))
        u = np.array([np.cos(phi), np.sin(phi), 0.0], dtype=float)
        k = np.array([0.0, 0.0, 1.0], dtype=float)
        s = np.array([xs, ys, zs], dtype=float)
        if front_only:
            t = np.linspace(-np.pi / 2.0, np.pi / 2.0, num)
        else:
            t = np.linspace(0.0, 2.0 * np.pi, num)
        pts = s + (R * np.cos(t))[:, None] * u + (R * np.sin(t))[:, None] * k
        return pts


    def stop_run(self) -> None:
        if self.timer.isActive():
            self.timer.stop()
            self.btn_stop.setText("Resume")
            return
        if self.sim is None or self.kf is None:
            return
        if self.sim.done():
            return
        self.timer.start(30)
        self.btn_stop.setText("Pause")

    def on_tick(self) -> None:
        if self.sim is None or self.kf is None:
            return
        if self.sim.done():
            self.timer.stop()
            return

        dt = float(self.dt.value())
        state = self.sim.step(dt=dt)
        v_arr, a_arr, at_arr = self.sim.magnitudes([state])

        self.gt_pos.append(state.r.astype(float))
        self.t_series.append(state.t)
        self.v_series.append(float(v_arr[0]))
        self.a_series.append(float(a_arr[0]))
        self.at_series.append(float(at_arr[0]))

        self.kf.predict(dt=dt)
        before = self.kf.get_state().copy()
        self.hist_F.append(self.kf.F.copy())
        self.hist_x_pred.append(self.kf.x.copy())
        self.hist_P_pred.append(self.kf.P.copy())
        for sid, sensor in enumerate(self.sensors):
            if self.step_idx % sensor.measure_every != 0:
                continue
            rho, phi = sensor.measure(state)
            if sid < len(self.meas_last_polar):
                self.meas_last_polar[sid] = (float(rho), float(phi))
            mx = sensor.xs_m + rho * np.cos(phi)
            my = sensor.ys_m + rho * np.sin(phi)
            self.meas_pos[sid].append(np.array([mx, my, 0.0], dtype=float))
            self.meas_last[sid] = np.array([mx, my], dtype=float)
            R_cart = sensor.R_cartesian(rho, phi)
            self.meas_cov[sid] = R_cart
            if self._use_ekf():
                self.kf.update_radar(np.array([rho, phi], dtype=float), sensor)
            else:
                z_cart = np.array([mx, my], dtype=float)
                self.kf.filter(z_cart, R_cart)

        est = self.kf.get_state()
        self.kf_pos.append(np.array([est[0], est[1], est[2]], dtype=float))
        self.hist_x_filt.append(self.kf.x.copy())
        self.hist_P_filt.append(self.kf.P.copy())
        self._update_plots(state)
        self.step_idx += 1

    def _update_plots(self, last_state=None) -> None:
        gt = np.array(self.gt_pos) if self.gt_pos else np.empty((0, 3))
        kf = np.array(self.kf_pos) if self.kf_pos else np.empty((0, 3))
        kf_smooth = np.array(self.kf_smooth_pos) if self.kf_smooth_pos else np.empty((0, 3))
        if self.t_series:
            sim_s = float(self.t_series[-1])
            real_s = self.elapsed.elapsed() / 1000.0 if self.elapsed.isValid() else 0.0
            speedup = sim_s / max(real_s, 1e-9)
            self.time_scale_label.setText(
                f"Elapsed real time: {real_s:.1f} s · Simulated time: {sim_s:.1f} s · Speedup {speedup:.1f}×"
            )
        else:
            self.time_scale_label.setText("Elapsed real time: 0 s · Simulated time: 0 s · Speedup 1.0×")

        self.gt_line_3d.setData(pos=gt)
        self.kf_line_3d.setData(pos=kf)
        self.kf_smooth_line_3d.setData(pos=kf_smooth)
        if kf.size:
            self.kf_scatter_3d.setData(pos=kf[-1:])
        else:
            self.kf_scatter_3d.setData(pos=np.empty((0, 3)))
        if gt.size:
            center = gt.mean(axis=0)
            span = max(np.ptp(gt[:, 0]), np.ptp(gt[:, 1]), np.ptp(gt[:, 2]), 1.0)
            self.view3d.setCameraPosition(pos=pg.Vector(center[0], center[1], center[2]), distance=span * 2.5)
        self.gt_line_2d.setData(gt[:, 0] if gt.size else [], gt[:, 1] if gt.size else [])
        self.kf_line_2d.setData(kf[:, 0] if kf.size else [], kf[:, 1] if kf.size else [])
        self.kf_smooth_line_2d.setData(
            kf_smooth[:, 0] if kf_smooth.size else [], kf_smooth[:, 1] if kf_smooth.size else []
        )
        if kf.size:
            self.kf_scatter_2d.setData([kf[-1, 0]], [kf[-1, 1]])
        else:
            self.kf_scatter_2d.setData([], [])

        for idx, item in enumerate(self.meas_scatter_3d):
            if idx < len(self.meas_pos):
                pts = np.array(self.meas_pos[idx]) if self.meas_pos[idx] else np.empty((0, 3))
                item.setData(pos=pts)
        for idx, item in enumerate(self.meas_scatter_2d):
            if idx < len(self.meas_pos):
                pts = np.array(self.meas_pos[idx]) if self.meas_pos[idx] else np.empty((0, 3))
                if pts.size:
                    item.setData(pts[:, 0], pts[:, 1])
                else:
                    item.setData([], [])

        show_meas_arcs = self.show_meas_arcs.isChecked()
        for idx, item in enumerate(self.meas_arcs_3d):
            if (
                show_meas_arcs
                and idx < len(self.meas_last_polar)
                and self.meas_last_polar[idx] is not None
                and idx < len(self.sensors)
            ):
                rho, phi = self.meas_last_polar[idx]
                sensor = self.sensors[idx]
                pts = self._measurement_arc_points(
                    rho,
                    phi,
                    sensor.pos,
                    num=200,
                    front_only=True,
                )
                item.setData(pos=pts)
            else:
                item.setData(pos=np.empty((0, 3)))
        show_meas_banana = self.show_meas_banana.isChecked()
        for idx, item in enumerate(self.meas_banana_2d):
            if (
                show_meas_banana
                and idx < len(self.meas_last_polar)
                and self.meas_last_polar[idx] is not None
                and idx < len(self.sensors)
            ):
                rho, phi = self.meas_last_polar[idx]
                sensor = self.sensors[idx]
                ex, ey = self._polar_contour_points(
                    rho,
                    phi,
                    sensor.R,
                    sensor.pos,
                    chi2=5.99,
                    num=120,
                )
                item.setData(ex, ey)
            else:
                item.setData([], [])
        for idx, ellipse in enumerate(self.meas_ellipse_2d):
            if (
                self.show_meas_ellipses.isChecked()
                and idx < len(self.meas_last)
                and self.meas_last[idx] is not None
                and self.meas_cov[idx] is not None
            ):
                ex, ey = self._ellipse_points(self.meas_cov[idx], self.meas_last[idx], chi2=5.99, num=60)
                ellipse.setData(ex, ey)
            else:
                ellipse.setData([], [])

        if last_state is not None and gt.size:
            span = max(np.ptp(gt[:, 0]) if gt.size else 1.0, np.ptp(gt[:, 1]) if gt.size else 1.0, 1.0)
            eps = 1e-12
            v_mag, a_mag, _ = self.sim.magnitudes([last_state]) if self.sim else (np.array([1.0]), np.array([1.0]), np.array([0.0]))
            v_scale = 0.12 * span / max(float(v_mag[0]), eps)
            a_scale = 0.12 * span / max(float(a_mag[0]), eps)
            p = last_state.r.astype(float)
            v = last_state.v.astype(float) * v_scale
            a = last_state.a.astype(float) * a_scale
            self.v_line_3d.setData(pos=np.array([p, p + v]))
            self.a_line_3d.setData(pos=np.array([p, p + a]))
            self.v_line_2d.setData([p[0], p[0] + v[0]], [p[1], p[1] + v[1]])
            self.a_line_2d.setData([p[0], p[0] + a[0]], [p[1], p[1] + a[1]])
        else:
            self.v_line_3d.setData(pos=np.empty((0, 3)))
            self.a_line_3d.setData(pos=np.empty((0, 3)))
            self.v_line_2d.setData([], [])
            self.a_line_2d.setData([], [])
        if self.kf is not None and kf.size and self.show_kf_ellipse.isChecked():
            ex, ey = self._ellipse_points(self.kf.P[:2, :2], kf[-1, :2], chi2=5.99, num=72)
            self.kf_ellipse_2d.setData(ex, ey)
        else:
            self.kf_ellipse_2d.setData([], [])

        t = np.array(self.t_series)
        self.v_curve.setData(t, np.array(self.v_series))
        self.a_curve.setData(t, np.array(self.a_series))
        self.at_curve.setData(t, np.array(self.at_series))
        if t.size:
            self.v_plot.enableAutoRange(True, True)
            self.a_plot.enableAutoRange(True, True)
            self.at_plot.enableAutoRange(True, True)

        if self.sensors:
            if self.show_sensor_positions.isChecked():
                for idx, sensor in enumerate(self.sensors):
                    pos3 = np.array([[sensor.xs_m, sensor.ys_m, sensor.zs_m]], dtype=float)
                    self.sensor_scatter_3d[idx].setData(pos=pos3)
                    self.sensor_scatter_2d[idx].setData([sensor.xs_m], [sensor.ys_m])
            else:
                for idx in range(len(self.sensor_scatter_3d)):
                    self.sensor_scatter_3d[idx].setData(pos=np.empty((0, 3)))
                    self.sensor_scatter_2d[idx].setData([], [])

            if self.show_sensor_dirs.isChecked():
                anchor = np.array([0.0, 0.0, 0.0], dtype=float)
                span = max(np.ptp(gt[:, 0]) if gt.size else 1.0, np.ptp(gt[:, 1]) if gt.size else 1.0, 1.0)
                dir_len = 0.35 * span
                for idx, s in enumerate(self.sensors):
                    vec = np.array([s.xs_m, s.ys_m, s.zs_m], dtype=float) - anchor
                    norm = np.linalg.norm(vec) or 1.0
                    vec = vec / norm * dir_len
                    seg = np.array([anchor, anchor + vec])
                    self.sensor_dirs_3d[idx].setData(pos=seg)
                    self.sensor_dirs_2d[idx].setData(seg[:, 0], seg[:, 1])
            else:
                for idx in range(len(self.sensor_dirs_3d)):
                    self.sensor_dirs_3d[idx].setData(pos=np.empty((0, 3)))
                    self.sensor_dirs_2d[idx].setData([], [])



def main() -> None:
    if sys.platform.startswith("linux"):
        plugins = Path(QtCore.__file__).resolve().parent / "Qt5" / "plugins"
        platforms = plugins / "platforms"
        if platforms.is_dir():
            QtCore.QCoreApplication.addLibraryPath(str(plugins))
            os.environ.setdefault("QT_QPA_PLATFORM_PLUGIN_PATH", str(platforms))

    app = QtWidgets.QApplication(sys.argv)
    win = Dashboard()
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
