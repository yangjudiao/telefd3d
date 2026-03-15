[切换到英文](README_EN.md)

# telefd3d

telefd3d 是一个面向平直自由表面与规则笛卡尔网格地形场景的三维交错网格弹性波有限差分工具。

检索关键词：telefd3d、seismic、seismology、3D elastic wave、finite difference、staggered grid、wave propagation、topography、CPML、geophysics。
仓库地址：https://github.com/yangjudiao/telefd3d

## 展示画廊

以下展示两个已经验证过的双层介质算例：一个平直自由表面算例，一个带 XY 起伏地形的算例。

### 平直自由表面：波场 Vz
![Flat Wavefield Vz](assets/demo/flat_wavefield_vz_3view.gif)

### 平直自由表面：地表检波 Vz 记录
![Flat Surface Seismogram Vz](assets/demo/flat_surface_seismogram_vz_centerline.png)

### XY 起伏地形：波场 Vz
![Topography XY Wavefield Vz](assets/demo/topography_xy_wavefield_vz_3view.gif)

### XY 起伏地形：地表检波 Vz 记录
![Topography XY Surface Seismogram Vz](assets/demo/topography_xy_surface_seismogram_vz_centerline.png)

## 核心能力

- 基于交错网格的一阶速度-应力三维弹性波有限差分求解器，核心实现为 Python + Numba。
- 左右前后侧边界与底边界采用 unsplit CPML。
- 支持平直自由表面和规则网格上的 PM 风格地形参数重定义流程。
- 支持双层介质配置，可单独设置下层速度和密度。
- 支持带入射角与方位角的延迟平面应力震源。
- 提供带地形感知的三视角波场 GIF 与中心线地表检波记录图。
- 输出结构化 JSON 元数据与流式快照数组，便于复现实验。

## 技术路线

### 1. 控制方程与离散框架
telefd3d 采用三维一阶速度-应力弹性波方程，并在交错网格上离散。这一框架在异质介质中仍然是工程上可控、结构清晰的基线方案。

### 2. 边界吸收策略
x/y 侧边界和底边界使用 unsplit CPML。实现中为拉伸导数项分别维护记忆变量，使吸收层组织方式与标准地震波 CPML 路线保持一致。

### 3. 自由表面与地形处理
平直自由表面和地形自由表面均通过规则网格上的 PM 风格参数重定义来处理。地形路线采用 Cao2018 启发的边界分类思路，而不是在时间推进阶段反复打补丁清零应力。

### 4. 震源与观测布局
震源采用可控入射角与方位角的延迟平面应力注入。接收器布设在地表中心线，便于不同算例之间做一致对比。

### 5. 计算与后处理流程
计算阶段把原始数组和元数据写入 `output/`。后处理阶段直接生成带地形感知的波场 GIF 和中心线 seismogram 图，无需额外手工绘图。

## 快速开始

### 1）安装依赖
```powershell
python -m pip install -r requirements.txt
```

### 2）运行轻量 smoke 算例
```powershell
python scripts/run_acceptance_case.py --case flat --width-x-km 2 --width-y-km 2 --depth-km 1.5 --dx-m 250 --dy-m 250 --dz-m 250 --tmax-s 1.5 --n-snapshots 6 --output-tag smoke
```

### 3）运行平直自由表面双层展示算例
```powershell
python scripts/run_acceptance_case.py --case flat --width-x-km 30 --width-y-km 30 --depth-km 30 --dx-m 500 --dy-m 500 --dz-m 500 --layer-interface-depth-km 15 --source-depth-km 22 --n-snapshots 30
```

### 4）运行 XY 地形双层展示算例
```powershell
python scripts/run_acceptance_case.py --case topography_xy --width-x-km 30 --width-y-km 30 --depth-km 30 --dx-m 500 --dy-m 500 --dz-m 500 --layer-interface-depth-km 15 --source-depth-km 22 --f0-hz 0.3 --tmax-s 60 --n-snapshots 40
```

输出产物统一写入 `output/`。

## 仓库结构

- `src/telefd3d/`：配置、模型构建、CPML、求解器、子波与后处理模块。
- `scripts/run_acceptance_case.py`：主 CLI 入口，用于验收和展示算例。
- `assets/demo/`：README 展示所用的轻量素材。
- `output/`：本地产生的运行产物与元数据，已被 git 忽略。

## 参考文献

1. Graves, R. W. (1996). *Simulating Seismic Wave Propagation in 3D Elastic Media Using Staggered-Grid Finite Differences*. Bulletin of the Seismological Society of America, 86(4), 1091-1106.
2. Komatitsch, D., and Martin, R. (2007). *An unsplit convolutional perfectly matched layer improved at grazing incidence for the seismic wave equation*. Geophysics, 72(5), SM155-SM167. https://doi.org/10.1190/1.2757586
3. Cao, J., and Chen, J.-B. (2018). *A parameter-modified method for implementing surface topography in elastic-wave finite-difference modeling*. Geophysics, 83(6), T313-T332. https://doi.org/10.1190/GEO2018-0098.1

## 许可证

本项目采用 MIT 许可证，详见 `LICENSE`。
