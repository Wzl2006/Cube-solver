# Cube Solver

`public-1.1.0`

一个基于 `PySide6` 的三阶魔方桌面求解器，面向 Windows 桌面环境，提供机器求解、人类 CFOP 教学展示、2D 录入、3D 动画回放、非法状态诊断与基础文件导入导出能力。

## 功能概览

当前支持：

- 2D 展开图手工录入颜色
- 合法性校验
- 自研两阶段求解器
- 实验性人类 CFOP 求解与教学展示
- 3D 魔方显示
- 单步 / 连续动画播放
- 中文动作说明 + 标准记号
- 非法状态高亮、纠错建议与错误示例生成
- 随机打乱生成、复制与 3D 回放
- 状态文件导入 / 导出
- 解法文件导出
- 解法质量评估（HTM / QTM / 分阶段步数）
- 基础配置持久化（窗口大小、播放速度、求解模式、播放模式、最近使用项）

## 运行环境

- 推荐 `Python 3.12`
- Windows 11

## 安装

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e .[dev]
```

首次运行前建议先生成剪枝表：

```powershell
cube-generate-pruning
```

启动应用：

```powershell
cube-solver
```

## 目录结构

- `src/cube_solver/`：应用源码
  - `app.py`：主窗口与播放/求解编排
  - `core/`：魔方状态模型、面片转换、播放语义、校验、质量评估
  - `solvers/`：两阶段求解、Cross / F2L / OLL / PLL、参考语义适配
  - `human/`：人类求解链路、教学 IR、阶段切分与动作文本处理
  - `rendering/`：OpenGL 视图、动画控制器、录入与配色部件
  - `services/`：状态文件 IO、配置持久化、历史记录、状态栏文案等服务
  - `ui/`：主布局拼装、解法视图等界面部件
- `assets/pruning/`：剪枝表缓存
- `scripts/`：辅助脚本
- `tests/`：单元测试与 GUI 测试

## 当前状态

项目目前已经具备可用的桌面求解器能力，当前界面布局为：

- 左侧：颜色计数、随机打乱信息、非法示例面板
- 中间：3D 魔方视图，下方是颜色选择与展开图录入
- 右侧：校验 / 求解状态、步骤列表、播放控制

当前已提供两种求解模式：

- `机器求解`：自研两阶段求解器，支持完整步进动画与连续播放
- `人类求解（实验）`：本地 `Cross + F2L + OLL + PLL` 链路优先，支持 `Cross / F2L / OLL / PLL` 阶段展示、子步骤选择与动画播放；当前已切换为纯本地链路，不再调用外部二进制参考求解器

近期验证结果：

- `pytest` 当前自动化回归 `72` 项通过
- `F2L-hard-50` 探针通过：按 `after-cross` 的 F2L 难度筛出的 50 组复杂样本，`port fallback = 0/50`
- `diverse-50` 探针通过：覆盖 `wrong-slot / misoriented / loose-corner / twisted-bottom / paired-top` 五类样本各 10 组，`port fallback = 0/50`

本轮结构整理结果：

- 已完成一轮适度的语义和结构收口
- `app.py` 不再承担全部杂项逻辑，文件 IO、设置、历史记录、状态文案已拆到 `services/`
- 布局拼装和解法展示已拆到 `ui/`
- `src/cube_solver/` 已按职责重新收纳为 `core / solvers / human / rendering / services / ui`
- 基础状态模型、求解器、人类教学链路、OpenGL/动画职责边界比之前清晰很多
- 播放控制和阶段导航仍有意保留在 `app.py`，避免为“拆而拆”导致交互链路过散

本轮实用性增强结果：

- 非法示例面板已补上`一键恢复已解`
- 最近使用项已开始持久化：最近状态文件、最近打乱、最近导出状态文件、最近导出解法文件
- 状态文件导入导出已补更明确的错误提示，覆盖 `UTF-8` 编码、文件不存在、内容格式错误等常见问题
- 纠错提示已升级为更像排错助手的结构化说明，包含“判断倾向 / 高亮位置 / 优先处理 / 下一步检查”

本轮教学模式增强结果：

- 人类求解教学已支持 `Cross / F2L / OLL / PLL` 阶段化展示与 `F2L` pair 子步骤播放
- 教学区已补上阶段识别依据、下一步观察重点、自动暂停后的完成反馈
- `F2L` 子步骤会提示“当前该盯什么”以及“结束后看到什么才算完成”
- 当前阶段术语说明已收口为悬浮式 `术语?` 入口，不再继续挤占右侧正文空间

当前限制：

- 参考二进制与旧端口 fallback 已移除，当前人类求解只依赖本地 Python 链路
- 教学模式当前更适合作为“带讲解的求解回放”，还不是完整课程系统
- `PyInstaller` 打包配置已补齐，当前采用 `onedir` 方式构建 Windows 可执行文件

当前更值得继续推进的方向：

- 语义简化与结构收口
- UI 密度和成品感优化
- 打包发布准备

适合继续按根目录的 [ROADMAP.md](./ROADMAP.md) 逐步推进。

## 测试

```powershell
pytest tests/test_gui_smoke.py tests/test_human_solver.py tests/test_animation.py
```

当前已验证：

- 自动化回归 `72 passed`
- `F2L-hard-50` 复杂样本探针通过
- `diverse-50` 分层样本探针通过

## 发布

源码与发布包分离，Windows 发行版以 GitHub Release 的 zip 附件提供。
