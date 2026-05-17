# Cube Solver

`alpha-1.0.0`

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
- 基础配置持久化（窗口大小、播放速度、求解模式、播放模式）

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

- `pytest` 当前自动化回归 `36` 项通过
- `F2L-hard-50` 探针通过：按 `after-cross` 的 F2L 难度筛出的 50 组复杂样本，`port fallback = 0/50`
- `diverse-50` 探针通过：覆盖 `wrong-slot / misoriented / loose-corner / twisted-bottom / paired-top` 五类样本各 10 组，`port fallback = 0/50`

当前限制：

- 参考二进制与旧端口 fallback 已移除，当前人类求解只依赖本地 Python 链路
- 打包发布、配置持久化、文件级导入导出仍未完成

当前更值得继续推进的方向：

- 更强的纠错提示
- 打包发布准备
- 更完整的文件级导入 / 导出体验
- 更深入的教学模式与多风格展示

适合继续按根目录的 [ROADMAP.md](./ROADMAP.md) 逐步推进。

## 测试

```powershell
pytest tests/test_gui_smoke.py tests/test_human_solver.py tests/test_animation.py
```

当前已验证：

- 自动化回归 `36 passed`
- `F2L-hard-50` 复杂样本探针通过
- `diverse-50` 分层样本探针通过
