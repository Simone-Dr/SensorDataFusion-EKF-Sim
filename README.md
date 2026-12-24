# SeFu

A radar tracking demo that compares two Kalman filters.

![PyQtGraph dashboard for the mountain-pass radar tracking simulation](img/qtView.png)

This project is based on a programming exercise from Wolfgang Koch's *Introduction to Sensor Data Fusion: Methods and Applications* course at the University of Bonn.

The simulator generates the true path of a car on a mountain pass and simulates noisy radar readings. The exercise gave these equations for range and azimuth, with independent Gaussian noise $\varepsilon_\rho$ and $\varepsilon_\phi$.

$$
\begin{aligned}
\rho &= \sqrt{(x-x_s)^2+(y-y_s)^2+(z-z_s)^2-z_s^2}+\varepsilon_\rho,\\
\phi &= \operatorname{atan2}(y-y_s,x-x_s)+\varepsilon_\phi.
\end{aligned}
$$

At zero target height ($z=0$), the range equals the horizontal distance before noise is added. In the default setup, using that same conversion higher up the mountain makes the car appear closer to the radars than it really is. The radars do not measure elevation angle.

The Cartesian Kalman filter converts radar readings to horizontal coordinates and tracks the car in 2D. The extended Kalman filter (EKF) uses range and azimuth directly to track the car in 3D and estimate its height indirectly. Because the EKF accounts for how height affects range, it can reduce the horizontal position error on higher parts of the route. In the dashboard, you can choose how many radars to use and set each radar's position and noise levels.

AI was used to write large parts of the PyQtGraph dashboard GUI code.

## Setup

From the repository root, use uv with Python 3.10 or later.

```sh
uv sync
```

The optional dashboard requires a graphical desktop with OpenGL support.

```sh
uv run --extra pyqtgraph-demo python examples/pyqtgraph_dashboard.py
```
