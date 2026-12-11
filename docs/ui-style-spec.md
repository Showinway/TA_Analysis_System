# 任务：TA Analysis System 界面视觉规范化 + 尺寸自适应（只改样式与布局参数，不动业务逻辑）

参考效果图：`D:\HuaweiMoveData\Users\Xiao YunWei\Documents\ChatGPT\软件设计\TAAS-界面改版效果图.png`。这是按本规范用 PySide6 真实渲染的演示窗口（数据是假的），字体、字号、控件高度、圆角、配色、右侧栏宽度都按它做。

## 0. 环境与红线

- 项目根：`H:\All for PHD science\TA-DATA\TA_Analysis_System`
- 必须用 `./.venv/Scripts/python.exe`。系统 `python` 没有 PySide6。
- 样式入口：`ta_desktop/ui/workspace.py` 的 `arrange_workspace()`（第 93–178 行 QSS，第 93–100 行字体加载）。
- **只改视觉、参数栏排布和尺寸策略，不改业务逻辑。**
- 不动 `core` / `services` / `project`。不改 `formatting.py` 的 5 位小数与 `numeric_input.py`。不改导出内容与精度。不新增依赖。不加动画。不改按钮文案、菜单、快捷键。不动 `TA_Analysis_System - 副本`。
- **不要动 `ta_desktop/ui/heatmap_view.py` 的三图布局和十字线**：左热图（`row=0, col=0, rowspan=2`）+ 右上光谱 + 右下动力学（`heatmap_view.py:62-77`），以及 `vline` / `hline`（第 69–74 行）。这两样用户明确要保留。唯一允许在该文件里做的改动是 2.11 的列拉伸权重。

## 1. 实测现状（这些是要修的问题，数字都是离屏实测）

基线脚本：构造 `MainWindow()` 后 `show()` + `processEvents()`，读 `sizeHint().height()` / `font().pointSizeF()` / `width()`。

| 问题 | 实测证据 | 位置 |
|---|---|---|
| **全项目只有一个字号、一种字重** | 所有 `QPushButton`/`QComboBox`/`QLineEdit`/`QDoubleSpinBox`/`QSpinBox`/`QGroupBox`/`QLabel` 的 `font().pointSizeF()` 全是 `11.0`，`weight()` 全是 `400`；QSS 里**一条 `font-size` 都没有** | `workspace.py:98`、`workspace.py:101-178` |
| **同一行里控件高度四种** | `QPushButton` 38/39，`QDoubleSpinBox` 37，`QSpinBox` 37，`QComboBox` 34，`QLineEdit` 21/34 | `workspace.py:115-125` |
| **按钮高度自相矛盾** | QSS 算出 38，另有 5 个按钮被代码强制 `setMinimumHeight(36)` | `workspace.py:117` vs `workspace.py:479` |
| **工具按钮三种高度** | `QToolButton` sizeHint 12 / 31 / 39 | `workspace.py:105` |
| **页签太高** | `QTabBar` 高 44，字号 11 | `workspace.py:109-112` |
| **圆角五套** | 按钮 6、输入 5、页签 5、GroupBox 8、菜单项 3、进度条 4/3 | `workspace.py:111,117,124,144,164,170,171` |
| **间距七个值** | 实际用到 4、6、8、10、12、14、16、20 | `workspace.py:49,58,59,240,250,264,268`；`appearance_panel.py:32,33,40` |
| **浅蓝六种，hover 全带蓝** | `#edf4ff` `#e9f1fd` `#e1ecfc` `#e6edf7` `#dceafb` `#d3e3f7` | `workspace.py:106,113,114,119,158,160,161,165` |
| **焦点态改背景色** | `focus` 把底色改成 `#f8fbff` | `workspace.py:129-131` |
| **`ghost` 是死代码** | 实测 `variant=="ghost"` 的按钮 **0 个** | `workspace.py:157-158` vs `workspace.py:600-609` |
| **同一面板两个 primary** | primary 6 个，其中「应用步骤」「应用啁啾」都在配方面板 | `workspace.py:600-602` |
| **复选框/单选框没样式** | QSS 只有 `spacing`/`padding`，指示器用系统默认；实测 `QCheckBox` 高 27 | `workspace.py:168-169` |
| **滚动条、滑块、状态栏完全没样式** | QSS 里搜不到 `QScrollBar`、`QSlider`、`QStatusBar` | — |
| **表格行高 30、表头与正文同字号** | 9 个表格 `defaultSectionSize()` 全是 30；表头无 `font-size` | `workspace.py:483`、`workspace.py:149` |
| **图表字号与界面字号两套体系** | 界面 11 pt；图表默认 刻度 12 / 坐标标签 14 / 图例 16 / 标题 17 | `appearance_panel.py:17-18` |
| **右侧任务参数栏太宽** | `right.setMinimumWidth(400)`，无上限；`field_grid` 标签与控件同行，窄了放不下 | `main_window.py:693-694`、`workspace.py:55-74` |
| **窗口高度撑不下来** | 请求 1280×720、1366×768、1500×950，实际都被撑到 **994** 高；`minimumSizeHint` 1268×952。1366×768 屏上底部 226 px 在屏幕外 | `workspace.py:567,572,304-305,552,235-237,320` |
| **页签在 1500 宽以下放不下** | 7 个页签（含图标）需要 847 px；1366 宽时页签栏只有 698 px，1500 宽时 814 px | `workspace.py:109-112`、`workspace.py:509` |
| **窗口窄时热图比切片还窄** | 1366 宽时热图 297 px、右上光谱 357 px | `heatmap_view.py:62-77` |
| **界面缩放只改字不改尺寸** | `ui_scale` 只出现在两处 `setPointSizeF(11 * scale)`；放大到 1.5 时按钮实测仍是 38/39，但窗口最小尺寸涨到 1498×907 | `main_window.py:298-305`、`main_window.py:1529-1531` |

## 2. 修复指令

### 2.1 字号层级（第一优先级）

在 QSS 里建立五级，**必须用 `font-size`**。全项目只允许 `Inter`（西文）+ `Noto Sans SC`（中文），回退 `Microsoft YaHei UI`；禁止出现 `Segoe UI` / `Microsoft YaHei` / `Arial`。字重只用 `400` 和 `600`，禁止 Light/Thin/真 Bold。

| 层级 | 字号 | 字重 | 颜色 | 用在哪 |
|---|---|---|---|---|
| 页面/对话框标题 | 16 pt | 600 | `#1b2533` | 对话框标题、主区主标题 |
| 区块标题 | 12 pt | 600 | `#2b3a4d` | `QGroupBox::title`、面板小标题 |
| 正文 | 11 pt | 400 | `#243247` | 按钮、输入、下拉、页签、表格单元格、表单标签 |
| 强调正文 | 11 pt | 600 | `#1b2533` | 选中页签、选中行、关键结果数值 |
| 辅助 | 10 pt | 400 | `#5b6b80` | 表头、说明文字、单位、tooltip、状态条 |

图表（pyqtgraph）默认字号改成与界面同体系：**刻度 10、坐标标签 11、图例 10、标题 12**。改的是 `appearance_panel.py` 的 `DEFAULT_APPEARANCE`（第 17–18 行），**只影响新工程**；绝对不要覆盖用户已保存工程里的 `appearance` 值。

### 2.2 高度统一到 32

| 元素 | 目标高度 | 圆角 | 内边距 | 备注 |
|---|---|---|---|---|
| 按钮 | 32 | 4 | `0 12px` | |
| 表格内 / 工具条内小按钮 | 24 | 4 | `0 8px` | 字号 10 pt |
| 输入框 / 下拉 / 数字框 | 32 | 4 | `0 10px` | |
| 下拉弹出项 | 32 | 4 | `0 10px` | |
| 页签 | 32 | 8 | `0 10px` | 内边距是 10 不是 14，见 2.11 第 2 条 |
| 表格行 | 28 | — | 单元格 `0 8px` | |
| 卡片 `QGroupBox` | — | 8 | 12 | |
| 菜单 / 对话框 | — | 4 / 12 | 菜单项 `6px 24px 6px 12px` | |

- 用 `min-height` + `padding` 组合出 32，**并且删掉 `workspace.py:479` 的 `widget.setMinimumHeight(36)`**，按钮高度只由 QSS 决定。
- `workspace.py:483` 的 `setDefaultSectionSize(30)` 改成 28。
- 页签从 44 降到 32：把 `padding: 10px 14px` 改成 `0 10px` 并加 `min-height: 32px`。
- 页签图标尺寸 `workspace.py:509` 的 `QSize(20, 20)` 改成 `QSize(16, 16)`。

### 2.3 圆角只留三档

`4`（按钮、输入、下拉、菜单项、小徽标）、`8`（页签、卡片 GroupBox、大按钮）、`12`（对话框、浮层）。现有 6 / 5 / 5 / 8 / 3 / 4 全部归并。`QToolTip` 从 0 改 4。

### 2.4 间距上 4 栅格

只允许 **4 / 8 / 12 / 16 / 24**。逐处改：

- `workspace.py:49` `hbox` 的 `setSpacing(6)` → 8
- `workspace.py:58` `setHorizontalSpacing(10)` → 12
- `workspace.py:59` `setVerticalSpacing(12)` 保留
- `workspace.py:250` `setVerticalSpacing(14)` → 12
- `workspace.py:264` `setSpacing(4)` 保留
- `workspace.py:268` `setSpacing(6)` → 8
- `appearance_panel.py:32` `setHorizontalSpacing(20)` → 16
- `appearance_panel.py:33`、`appearance_panel.py:40` 的 8 保留

### 2.5 配色：蓝色收敛到一处

```
画布 #f6f7f9      面板 #ffffff      悬停 #f1f3f6      按下 #e8ecf1
常规边框 #dfe3ea   强边框 #c7ced9
主文字 #1b2533    正文 #243247      辅助 #5b6b80     禁用 #98a3b2
品牌 #2466b7      品牌悬停 #1e589f   品牌按下 #174982  品牌淡底 #eaf1fb
危险 #ae3434      危险淡底 #fdf1f1
```

**硬性要求**：所有 hover 一律 `#f1f3f6` 中性灰。**删掉**这六种浅蓝：`#edf4ff` `#e9f1fd` `#e1ecfc` `#e6edf7` `#dceafb` `#d3e3f7`。品牌色 `#2466b7` 只允许出现在 primary 按钮、选中态、焦点环。

### 2.6 控件状态

**secondary（默认）**：底 `#ffffff` 边框 `#dfe3ea` 字 `#243247`；hover 底 `#f1f3f6` 边框 `#c7ced9`；pressed 底 `#e8ecf1`；disabled 底 `#f6f7f9` 边框 `#e6e9ee` 字 `#98a3b2`。

**primary**：底 `#2466b7` 字白；hover `#1e589f`；pressed `#174982`；disabled `#b9c9dc`。

**ghost**：透明；hover 底 `#f1f3f6`；pressed 底 `#e8ecf1`。**必须真正用上**（见 2.7）。

**danger**：字 `#ae3434` 边框 `#e6c4c4`；hover 底 `#fdf1f1` 边框 `#d9a5a5`。

**checked**：底 `#eaf1fb` 字 `#174982` 边框 `#b9d0ee`。

**页签**：未选底 `#f6f7f9` 字 `#5b6b80`；hover 底 `#f1f3f6`；选中底 `#ffffff` 字 `#1b2533` 字重 600，底部 2px `#2466b7` 指示线。

**表格**：表头底 `#f6f7f9` 字 `#5b6b80` **10 pt/600**；网格线 `#eef0f3`；关闭隔行变色。

**焦点**：2px 品牌色边框 + padding 各减 1px 保持总高不变。**禁止再改背景色**（删掉 `workspace.py:130` 的 `background: #f8fbff`）。QSS 没有 `outline`，也没有 `box-shadow`，所以用边框实现。

### 2.7 语义角色修正（实测基础上改，不要重写机制）

现有 68 个按钮已全部有 `variant`（实测 `no-variant` 为空），只改这几处：

- **让 ghost 生效**：把工具栏与轻量动作标成 ghost，至少包含 `main_window.py` 的 `select_all_button` / `clear_button` / `display_all_button`，`compare_view.py` 的 `select_all_button` / `clear_button` / `auto_time_button`，`point_filter_panel.py` 的 `undo_pending_button` / `undo_exclusion_button`。改 `workspace.py:600-609` 的判定逻辑。
- **配方面板只留一个 primary**：「应用步骤」保留，「应用啁啾」改 secondary。
- danger 现有 7 个（删除选中项、删除选中曲线、三处「删除选中行」、移除选中步骤、清除啁啾），保持不变。
- 「送去拟合」（`workspace.py:252`）保持 secondary。

### 2.8 补齐完全没样式的控件

```
QScrollBar:vertical/horizontal  宽/高 10，滑块 #c7ced9 圆角 5，悬停 #a9b3c1，轨道透明，无箭头
QSlider                        槽 4px #dfe3ea，手柄 14px 圆形 #2466b7
QCheckBox / QRadioButton       指示器 13px、圆角 3、边框 #c7ced9；checked 底 #2466b7；hover 边框 #2466b7
QStatusBar                     10 pt #5b6b80
QSplitter::handle              宽 4，常规透明，hover #c7ced9
QToolTip                      底 #1b2533 字白 圆角 4 内边距 6px 8px 10 pt
```

### 2.9 界面缩放要连尺寸一起缩

现在 Ctrl+= / Ctrl+- / Ctrl+0 只改字体，px 尺寸不动，放大后必然拥挤。做法：

1. 把 `workspace.py:101-178` 的 QSS 改成模板字符串，长度值和字号都写成 scale 的倍数。
2. 新增 `def build_qss(scale: float) -> str` 生成最终 QSS。
3. `arrange_workspace()` 首次调用它；`main_window.py` 的 `scale_interface()`（第 298–305 行）在改字体的同时 `self.setStyleSheet(build_qss(scale))`。
4. **缩放上限从 1.5 降到 1.3**（`main_window.py:300` 的 `min(1.5, ...)` 改 `min(1.3, ...)`）。
5. **左右 dock 的宽度不参与缩放**，始终是 2.10 规定的固定值。

验收：`ui_scale` 1.3 时窗口最小宽度 ≤ 1280（现在 1.5 时是 1498）；按钮高度约 42，与字体同步放大。

### 2.10 右侧任务参数栏压窄，字段提行

当前 `main_window.py:694` 是 `right.setMinimumWidth(400)` 且无上限，`field_grid`（`workspace.py:55-74`）把标签和控件放同一行，窄了就放不下。改成：

- **dock 宽度**：`main_window.py:694` 的 `setMinimumWidth(400)` 改成 `setMinimumWidth(260)`，并补一行 `right.setMaximumWidth(300)`。
- **字段排布改成提行**：右侧所有参数表单（含热图页的 6 项、光谱/动力学页的 5–7 项）统一改为**标签单独占一行、控件在下一行**，标签不再和控件同行。
- **成对参数并排**：起止成对的参数（显示波长、显示时间）两个控件并排在同一行；单个参数（时间轴、分界时间、显示质量、色阶归一化、归一化参考位置、显示列数）各占一整行。
- **行距**：标签与它的控件之间 4，组与组之间 12。
- 现有的 `set_field_visible(grid, index, visible)` 显隐逻辑要跟着新结构走，隐藏时标签和控件一起隐藏，不能只隐藏控件。
- `workspace.py:495-498` 里预览用的三个 spin 最小宽度 140 保留；`workspace.py:484-486` 的 `setSizePolicy(Ignored, Fixed)` 保留。
- **不新增控件、不新增内容、不加说明文字。** 右侧底部的留白保持现状。

### 2.11 尺寸自适应（必做，解决窗口被撑高和窄屏放不下）

现在窗口最小高度实测 994，1366×768 的屏幕底部 226 px 在屏幕外。原因是几个部件的高度写死了。逐条改：

**（1）去掉写死的高度，让窗口能缩到 720 高**

| 现在 | 改成 |
|---|---|
| `workspace.py:567` `chart_settings.setFixedHeight(288 if checked else 44)` | 折叠时保持 44；展开时**不写死**，改为 `setMaximumHeight(int(窗口高度 * 0.3))`，并给内容区 `QScrollArea` 兜底，内容超高时在面板内滚动 |
| `workspace.py:572` `max(180, min(400, height))` | 上限改成 `int(窗口高度 * 0.3)`，下限 120 |
| `workspace.py:304` 预览 `setMinimumHeight(300 if checked else 38)` | 展开时最小高度降到 120，折叠时 38 保留 |
| `workspace.py:305` `splitter.setSizes([600, 300])` | 删掉写死的数值，改用 `setStretchFactor(0, 3)` / `setStretchFactor(1, 2)` 让它按比例分（`workspace.py:301-302` 已有同样的比例，保持一致） |
| `workspace.py:236` 提取表格 `setMinimumHeight(180)` | 降到 120；`setMaximumHeight(260)` 保留 |
| `workspace.py:235` `table_box.setMaximumHeight(400)` | 保留 |
| `workspace.py:320` `curve_list.setMaximumHeight(120)` | 保留 |
| `workspace.py:552` `telemetry.setFixedHeight(34)` | 保留（本来就小） |

「窗口高度」用 `self.height()` 取；`resizeEvent` 里要跟着更新，别只在初始化时算一次。

**（2）页签在 1280 宽下完整显示**

三处一起改（内边距和图标已在 2.2 规定）：页签内边距 `0 10px`、页签图标 `QSize(16, 16)`、右侧 dock 压到 260–300。
再加一条兜底：给 `QTabBar` 设 `setElideMode(Qt.TextElideMode.ElideRight)`，万一还放不下就省略文字而不是出滚动箭头。

**（3）窗口窄时热图不能比切片窄**

在 `heatmap_view.py` 里只加列拉伸权重，**不改三图位置和十字线**：
`self.ci.layout.setColumnStretchFactor(0, 3)`、`self.ci.layout.setColumnStretchFactor(1, 2)`。
效果：热图列永远比切片列宽。

**（4）左侧工程 dock 给个上下限**

`main_window.py:498` 的 `left = QDockWidget("工程")` 现在没设宽度，实测在 1280–1920 之间浮动 158–274。补 `left.setMinimumWidth(200)` 和 `left.setMaximumWidth(280)`。

## 3. 验证（必须实际跑过再报告）

写离屏测量脚本（`QT_QPA_PLATFORM=offscreen`，`sys.path` 要插入项目根，否则 `ModuleNotFoundError: No module named 'ta_desktop'`），断言下列新值。左列是实测基线：

| 指标 | 当前基线 | 目标 |
|---|---|---|
| 各控件 `font().pointSizeF()` | 全部 11.0 | 出现 10.0 / 11.0 / 12.0 / 16.0 四档 |
| 各控件 `font().weight()` | 全部 400 | 出现 400 和 600 |
| `QPushButton` sizeHint 高 | 38 / 39 | 32（±2），小按钮 24 |
| `QComboBox` / `QLineEdit` / 数字框 高 | 34 / 21,34 / 37 | 全部 32（±2） |
| `QToolButton` sizeHint 高 | 12 / 31 / 39 | 归到 32 或 24 |
| `QTabBar` 高 | 44 | 32 |
| 表格 `defaultSectionSize()` | 30 | 28 |
| `variant=="ghost"` 按钮数 | 0 | > 0 |
| 配方面板内 primary 数 | 2 | 1 |
| 按钮 `minimumHeight()==36` 的数量 | 5 | 0 |
| 右侧 dock 宽度 | ≥ 400 | 260–300 |
| 左侧 dock 宽度 | 158–274 浮动 | 200–280 |
| **请求 1280×720 后的实际窗口高** | **994** | **720** |
| **请求 1366×768 后的实际窗口高** | **994** | **768** |
| **1280 宽下页签栏宽 vs 页签总需宽** | 698 vs 847 | 页签栏宽 ≥ 需求，不省略 |
| **1366 宽下热图宽 vs 光谱切片宽** | 297 vs 357 | 热图 > 切片 |
| **`ui_scale` 1.3 时窗口最小宽度** | 1498（1.5 时） | ≤ 1280 |
| 热图页三图是否还在 | 三图 | 三图（不能变） |
| 十字线是否可见 | 可见 | 可见（不能变） |
| `app.font().families()[0]` | `Inter` | `Inter`（不能变） |

另外：

- `py_compile` 所有改动文件。
- 七个页签各 `grab()` 存 PNG 到 `TA_Analysis_System\_ui_review\`，文件名带页签名。**再额外存 1280×720 和 1920×1080 两个尺寸下的热图页截图。** 验收后该目录会被删，不要提交。
- 1500×950、1366×768、1280×720、1920×1080 四种尺寸下检查无重叠、无裁切、无横向滚动条、底部内容完整可见。
- 跑 `tests/` 现有测试，确认没弄坏行为。
- 离屏退出时 pyqtgraph 可能报 `libshiboken: Internal C++ object already deleted`，是 teardown 噪音，忽略。

## 4. 交付

报告写清：改了哪些文件每处改了什么、测量脚本的**实际输出**（贴关键行，不要只说"通过"）、截图路径、没做的项和原因、偏离本规范的地方及理由。**没实际跑过验证就不要说完成。**

## 5. 修改记录（由执行方生成）

本轮改动必须生成一份 markdown 修改记录，放在项目根目录，命名格式与现有记录一致：

```
YYYY-MM-DD-HHMM-TA_Analysis_System-修改记录.md
```

例如 `2026-12-09-1530-TA_Analysis_System-修改记录.md`。时间取实际开始改动的时刻。

记录内容至少包含：

- 改动时间与执行环境（Python / PySide6 版本、是否离屏）
- 逐条对应本规范 2.1–2.11，说明每条改了什么、涉及哪些文件
- 第 3 节验证表格的**实际测量值**（基线值与改后值并列），不要只写"通过"
- 截图路径
- 没做的项、偏离规范的地方及理由
- 明确写出：热图三图布局与十字线是否保持原样

生成后先给用户看草稿，确认后再落盘；不要在未实际验证的情况下写"已完成"。
