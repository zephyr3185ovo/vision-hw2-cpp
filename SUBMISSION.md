# 提交说明（C++ / OpenCV 版）

> 注意：学长要求本次作业使用 **C++**，所以提交仓库里不要保留旧的 Python 源码、`requirements.txt` 或 `data/detections.pkl`。本目录已经是纯 C++17 + OpenCV 实现。

## 1. 最终 GitHub 仓库应包含

```
CMakeLists.txt
README.md
SUBMISSION.md
.gitignore
src/*.cpp  src/*.hpp
test_images/
results/                  # 至少包含预览图、still_demo.jpg、metrics.json、tracks_*.csv
test_videos/README.md
```

可以不上传：

- `build/` 编译目录；
- `test_videos/` 里的原始 `.avi` 大视频；
- 如果使用 GitHub 网页上传，`results/` 里的两个完整 `.mp4` 也可以不上传（单文件超过 25 MB 容易被网页拒绝），保留预览图即可。

## 2. 上传前本地检查

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./build/armor_ekf --check
```

- 能看到 `ARMOR DETECTION EKF`、`geometry`、`image test` 检查信息；
- `src/` 下只有 C++ 文件；
- 仓库根目录就是 `CMakeLists.txt`，不是整个父文件夹。

## 3. 更新 GitHub 仓库

你之前把 Python 版上传到了 `zephyr3185ovo/vision-hw2`。有两种做法，二选一：

### 方法 A（推荐，最省事）：新建一个 C++ 仓库

1. 登录 GitHub，右上角 `+` → `New repository`；
2. 仓库名填 `vision-hw2-cpp`，选择 **Public**，不要勾选自动生成 README；
3. 创建后点击 `uploading an existing file`；
4. 解压 `vision_hw2_cpp_github.zip`，把解压后文件夹里的**全部内容**（`CMakeLists.txt`、`README.md`、`SUBMISSION.md`、`src`、`test_images`、`results`、`test_videos` 等）拖进上传框；
5. 等上传完成，填写提交说明，例如 `C++ OpenCV implementation of armor detection and EKF`，点击绿色 `Commit changes`；
6. 打开仓库主页，确认右上角/仓库名旁边显示 `Public`，并确认根目录能看到 `CMakeLists.txt` 和 `src/`。

然后把新的仓库链接发给学长即可。之前发过的 Python 链接可以用邮件补发说明“已更新为 C++ 版，请使用新链接”。

### 方法 B：覆盖旧仓库 `vision-hw2`

1. 打开 `https://github.com/zephyr3185ovo/vision-hw2`；
2. 删除旧文件：`src/armor_ekf`、`src/tools`、`requirements.txt`、`data/` 以及旧 `CMakeLists.txt`、`README.md`、`SUBMISSION.md`；
3. 使用 `Add file` → `Upload files`，把 `vision_hw2_cpp_github.zip` 解压后的内容重新上传；
4. 确认旧 Python 文件已全部消失，仓库根目录只有 C++ 版文件；
5. 点击 `Commit changes` 保存。

如果 GitHub 网页删除/上传太麻烦，也可以直接删除旧仓库，再新建同名 `vision-hw2`（Public）并上传 C++ 版。

## 4. 检查“公开”和提交链接

- 打开仓库页面，确认显示 `Public`；
- 浏览器无痕窗口打开仓库链接，确认未登录也能访问；
- 仓库链接格式应为：

```
https://github.com/zephyr3185ovo/vision-hw2-cpp
```

（如果覆盖旧仓库，则仍为 `https://github.com/zephyr3185ovo/vision-hw2`。）

## 5. 发邮件

- 收件人：`2317529336@qq.com`
- 主题：`视觉作业2-姓名-学号`
- 正文示例：

```
学长你好，

视觉作业2已上传到 GitHub，仓库已设为 Public，链接如下：

https://github.com/zephyr3185ovo/vision-hw2-cpp

本项目使用 C++17 + OpenCV 实现装甲板识别、四装甲板整车 EKF 建模，以及 0.1 s 预测可视化，CMakeLists.txt 位于仓库根目录，具体编译与运行方式见 README.md。

姓名：
学号：
```

提交前把姓名和学号替换成自己的信息。
