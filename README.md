# TA Analysis System

[![Python](https://img.shields.io/badge/Python-3.12-blue)](https://www.python.org/)
[![PySide6](https://img.shields.io/badge/GUI-PySide6-green)](https://doc.qt.io/qtforpython-6/)
[![Status](https://img.shields.io/badge/status-active%20development-orange)](#status)

TA Analysis System 是一个用于瞬态吸收光谱（Transient Absorption Spectroscopy, TA）数据分析的桌面软件。它使用 Python、PySide6 和 pyqtgraph 构建，面向光谱导入、预处理、可视化、动力学拟合、数学分析和图表导出。

项目当前处于活跃开发阶段，核心功能已可用，但尚未作为稳定版本发布。

## 主要功能

### 数据导入与工程管理

- 支持 CSV、TXT、DAT、TSV、COR、UFS 等数据格式。
- 支持二维矩阵、独立光谱和独立动力学数据。
- 导入时确认时间单位，避免单位误用。
- 使用 `.taproj` 工程文件保存数据、处理配方、拟合记录和视图状态。
- 工程文件采用 ZIP 容器结构，包含 `manifest.json` 和 `data/*.npz`。

### 数据处理与可视化

- 支持时间平移、背景校正、泵散射、CNR、中值滤波、啁啾、平滑、符号翻转和波长范围处理。
- 热图支持十字线、点击取点、光谱切片和动力学切片联动。
- 支持线性、对数和分段时间轴。
- 支持光谱与动力学提取、显示范围设置和显示归一化。
- 显示操作只改变视图，不修改数值分析所使用的数据。

### 动力学拟合

- 支持单曲线拟合、共享寿命拟合和完整二维矩阵全局拟合。
- 支持标准寿命模型和数学组合模型。
- 支持指数、拉伸指数、IRF、时间零点、参数边界和全局搜索。
- 支持拟合点筛选、排除点、窗口稳定性和模型比较。
- 保存拟合参数、标准误差、置信区间、拟合曲线、残差、DAS 和分量贡献。
- 支持公式显示、LaTeX 复制和透明 PNG 导出。

### 数学分析与多文件对比

- 支持奇异值分解（SVD）。
- 支持傅里叶分析。
- 支持多文件原始数据对比。

### 图表与数据导出

- 图表可导出为 PNG、SVG、CSV 和 TXT。
- 支持 JSON 摘要和数据集导出。
- 可调整绘图样式、线宽、点大小、字号、图例、网格和图注。
- 支持导入 Adobe ASE 色板。

## 界面预览

<!-- 添加软件截图后，可在此处插入图片 -->

## 环境要求

- Python 3.12
- Windows 10/11（主要测试平台）
- PySide6 6.6 或更高
- pyqtgraph 0.13 或更高
- matplotlib 3.8 或更高

完整依赖见 [`requirements.txt`](requirements.txt)。

## 安装与运行

### 1. 克隆仓库

```bash
git clone https://github.com/<your-username>/TA_Analysis_System.git
cd TA_Analysis_System
```

### 2. 创建虚拟环境

Windows：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

macOS / Linux：

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. 安装依赖

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. 启动软件

```bash
python -m ta_desktop.app
```

也可以通过启动参数打开工程文件：

```bash
python -m ta_desktop.app path/to/project.taproj
```

## 工程文件

工程文件扩展名为 `.taproj`，它是一个 ZIP 容器，主要包含：

```text
project.taproj
├─ manifest.json
└─ data/
   └─ *.npz
```

工程文件保存原始数据、处理设置、曲线、拟合记录和视图状态。

注意事项：

- 软件没有自动保存机制，关闭前需要手动保存。
- 第一次保存时会打开“另存为”对话框。
- 写入时先写临时文件，校验通过后再原子替换目标文件。
- 自定义 ASE 色板保存在 `ta_desktop/core/color_palettes.json`，工程文件只保存色板名称。迁移工程时如需保留自定义色板，需要同时复制该文件。

## 测试

测试采用直接运行 Python 脚本的方式，没有使用 pytest。

运行单个测试：

```powershell
$env:PYTHONPATH = "."
$env:QT_QPA_PLATFORM = "offscreen"
python tests/test_ase.py
```

macOS / Linux：

```bash
PYTHONPATH=. QT_QPA_PLATFORM=offscreen python tests/test_ase.py
```

## 目录结构

```text
TA_Analysis_System/
├─ ta_desktop/
│  ├─ app.py                 程序入口
│  ├─ core/                  数值分析、文件解析与色板库
│  ├─ project/               工程对象、导入、导出与 .taproj 读写
│  ├─ services/              拟合编排、热图坐标、公式与图表导出
│  └─ ui/                    主窗口、工作页和后台任务
├─ tests/                    自动测试与验证脚本
├─ docs/
│  └─ frontend/              前端设计要求与设计 Token
├─ requirements.txt          Python 依赖
└─ README.md
```

## 设计文档

- [前端界面设计要求](docs/frontend/frontend-design-requirements.md)
- [前端设计 Token](docs/frontend/tokens.css)

## 已知限制

- 项目仍处于开发阶段，尚未完成稳定版本验收。
- 自动测试和验收截图主要使用合成示例数据，尚未覆盖所有真实实验数据组合。
- 时间单位识别仅作为辅助提示，用户仍需确认单位。
- 含缺失点的矩阵不能直接执行部分处理步骤，需要先处理缺失点。
- 数学组合模型在包含拉伸、上升–衰减或振荡时，不支持高斯 IRF 卷积。
- 图表导出只输出当前画布，不提供多图排版。
- 窗口稳定性结果目前不写入工程文件。
- 拟合失败项不持久化到工程文件。

## 贡献

欢迎提交 Issue 反馈问题或提出建议。

本软件采用保留所有权利的自定义使用许可协议，不开放未经授权的修改、再分发或商业使用。如需提交 Pull Request、贡献代码或获得其他授权，请先通过 Issue 联系版权所有者取得书面许可。

## License

本项目采用自定义的保留所有权利使用许可协议，不属于 OSI 认可的开源许可证。详见 [`LICENSE`](LICENSE)。

版权所有 (C) 2026 Showinway。保留所有权利。
