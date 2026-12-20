# 任务 2：装甲板识别与四装甲板整车 EKF 建模（C++ / OpenCV）

本项目完成以下任务：

1. 检测机器人装甲板；
2. 使用四块装甲板的几何关系建立整车模型；
3. 使用 EKF 估计整车状态，并预测 0.1 s 后的装甲板位置；
4. 输出可视化结果：**绿色框为当前帧识别到的装甲板，红色框为 0.1 s 后的预测位置**。

核心算法全部使用 **C++17 + OpenCV** 实现，不依赖 Python、NumPy 或 SciPy。仓库根目录的 `CMakeLists.txt` 编译生成 C++ 可执行文件 `armor_ekf`，并提供 `check` / `demo` / `render` 三个目标。

## 提交内容对照

| 第一次作业要求 | 本项目对应文件 |
|---|---|
| 源码 | `src/`（C++17） |
| 测试图像 | `test_images/`（从原始测试视频中抽取的原始帧） |
| 结果图像 | `results/preview_*.jpg`、`results/preview_grid.jpg`、`results/still_demo.jpg`、`results/video*_armor_ekf.mp4` |
| CMakeLists | `CMakeLists.txt`（编译 C++ 可执行文件） |
| 使用 OpenCV 实现 | 图像读取、蓝色灯条检测、绘制、视频读写全部使用 OpenCV |

## 目录结构

```
.
├── CMakeLists.txt
├── README.md
├── SUBMISSION.md
├── src/
│   ├── main.cpp                # 命令行入口、视频读写、可视化
│   ├── armor_detection.hpp     # 检测接口
│   ├── armor_detection.cpp     # 蓝色灯条提取、装甲板配对
│   ├── armor_model.hpp         # 四装甲板几何模型接口
│   ├── armor_model.cpp         # 四块装甲板的投影与包围框
│   ├── armor_ekf.hpp           # EKF 接口
│   ├── armor_ekf.cpp           # 8 维 EKF、数据关联、更新
│   ├── tracker.hpp             # 跟踪流程接口
│   └── tracker.cpp             # 自动初始化、0.1 s 预测验证
├── test_images/                # 原始测试帧
├── results/                    # 结果图像、结果视频、指标与轨迹
└── test_videos/                # 本地放置原始视频（不提交大文件）
```

> 原始测试视频较大，没有直接提交到 GitHub；仓库提供从视频抽取的原始测试帧，以及完整结果视频/结果图。需要重新运行完整视频流程时，把两个原始 `.avi` 文件放入 `test_videos/`，文件名见下方“复现”。

## 方法概要

### 1. 装甲板检测

- 提取蓝色 LED 灯条：`B > 135`、`B - R > 55`、`B - G > 15`，并用连通域筛选高度、宽度、长宽比、填充率；
- 对灯条进行配对，约束灯条间距/高度比、上下错位、高度差和倾斜角；
- 最多输出 2 块完整装甲板，得到 `(u, v, h, gap)` 观测；
- 角点视角下只有一根侧板灯条的不完整装甲板不输出。

### 2. 四装甲板整车模型

四块装甲板按 `k = 0,1,2,3` 排布，相邻板相差 90°，上下交替安装：

- 相机内参：`f = 1000`、`cx = 720`、`cy = 540`；
- 转台半径：`0.21065 m`；
- 高低板高度偏置：`±0.03024 m`；
- 板尺寸：`0.185 × 0.084 m`；
- LED 灯条高度：`0.060 m`，灯条间距：`0.135 m`。

对第 `k` 块板，令 `a = yaw + k*pi/2`：

```
C = [X + r*sin(a), Y + h_k, Z + r*cos(a)]
u = cx + f*Cx/Cz
v = cy + f*Cy/Cz
h = f*bar_h/Cz
gap = |project(C + 0.5*led_gap*t) - project(C - 0.5*led_gap*t)|
t = [cos(a), 0, -sin(a)]
```

### 3. EKF

状态：

```
x = [X, Y, Z, vX, vY, vZ, yaw, omega]^T
```

- 运动模型：位置恒速、`yaw` 恒角速度；
- 观测：检测到的装甲板 `[u, v, h, gap]`；
- 数据关联：最小总代价分配 + 背向惩罚 + 卡方门限（检测数不超过 2，枚举最优匹配等价于匈牙利分配）；
- 更新：Joseph 形式协方差更新；
- 初始化：`gap` 方程的两个角度根分别试跟踪 90 帧，选择漏检更少、NIS 更优者；本文两段视频都选中 future 根；
- 主要参数：`sigma_u=3.5px`、`sigma_v=2.5px`、`sigma_h=0.9px`、`sigma_gap=6px`、`q_trans=0.25`、`q_alpha=0.1`、`gate_chi2=60`。

0.1 s 预测直接使用当前状态外推，再把同一块物理装甲板投影回图像，得到红色框。

## 结果

| 指标 | 视频 0 | 视频 1 |
|---|---:|---:|
| 帧数（150 fps） | 5015 | 8911 |
| 有检测帧 | 5011 | 8911 |
| 检测装甲板总数 | 6302 | 11309 |
| EKF 更新率 | 99.60% | 100.00% |
| 平均 NIS | 2.27 | 1.10 |
| 最终角速度 | -7.49 rad/s | -7.43 rad/s |
| 0.1 s 预测中心误差中位数 | 9.33 px | 9.00 px |
| 0.1 s 预测误差 ≤20 px 比例 | 90.3% | 99.1% |

结果文件：

- `results/preview_grid.jpg`：四个典型帧的 2×2 预览；
- `results/preview_video0_f*.jpg`、`results/preview_video1_f*.jpg`：单帧高清预览；
- `results/still_demo.jpg`：单张测试图像检测结果；
- `results/video0_armor_ekf.mp4`、`results/video1_armor_ekf.mp4`：完整标注视频（本地生成，约 38 MB / 67 MB）；
- `results/metrics.json`、`results/tracks_video*.csv`：指标和逐帧状态。

> GitHub 网页上传单个文件通常限制 25 MB，因此通过网页提交时只需上传源码、测试图像和结果图片/指标；两个完整结果视频保留在本地（或改用 Git 命令行提交）。

## 复现

环境：CMake 3.16+、支持 C++17 的编译器、OpenCV 4.x（`core`、`imgproc`、`imgcodecs`、`videoio`）。

```bash
# 1) 编译 C++ 程序
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

# 2) 环境与文件自检
./build/armor_ekf --check
# 或通过 CMake 目标：
cmake --build build --target check

# 3) 单张测试图像检测演示（不需要原始视频）
./build/armor_ekf --image test_images/video0_frame00600.jpg \
  --out results/still_demo.jpg --roi 0 300 1440 700
# 或：
cmake --build build --target demo
```

Windows + Visual Studio 示例：

```powershell
cmake -S . -B build -DOpenCV_DIR="C:/opencv/build"
cmake --build build --config Release
.\build\Release\armor_ekf.exe --check
```

完整视频/渲染复现：把两个原始视频放到 `test_videos/`，文件名如下：

```
2026-12-09_23-27-42_1796830062206667_0000_g1.avi
2026-12-09_23-25-54_1796829954202061_0000_g1.avi
```

然后运行：

```bash
cmake --build build --target render
# 或直接运行：
./build/armor_ekf --video-dir test_videos --out-dir results
```

`render` 会重新检测每一帧、运行 EKF、生成标注视频、预览图、`metrics.json` 和逐帧轨迹 CSV。也可以加 `--only 0` 或 `--only 1` 只渲染其中一段视频。

## 说明与限制

- 检测阈值针对本项目视频中的蓝色 LED 装甲板标定；
- 装甲板接近侧对视角时，预测框会变窄成细条，这是投影几何的真实结果；
- 车辆运动模型为相机坐标下恒速 + 恒角速度；本视频中车辆几乎原地旋转，角速度约 `-7.4 rad/s`；
- 假设相机固定，如果相机运动需要增加相机位姿状态；
- 初始化角度存在两个候选根，程序使用前 90 帧的漏检数和 NIS 自动选择。
