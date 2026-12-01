# 控制工程插件 1.0.0 · Windows 安装手册

在需要运行智能体的 Windows 电脑上解压完整的 `control-plugins-1.0.0-windows-x64.zip`。保留同目录的 `manifest.json`、`delivery` 和四个 ZIP。双击 `Install-ControlPlugins.cmd`，输入已构建的 DeepSeek Harness 源码目录，程序默认将三个角色装入当前用户的 Web profile。安装、启动、验证均在本机执行。全程无需编辑 MCP JSON。

## 环境和支持范围

| 组件 | 本版要求 |
| --- | --- |
| 平台 | Windows x64、本地可写 NTFS、Windows PowerShell 5.1；角色使用的原生 PowerShell 工具另依赖宿主支持的 PowerShell |
| Harness | 源码构建版 `@deepseek-ai/dsh 0.2.2-alpha.2`，Git 提交 `f3803c96974ad4a94195fb97e5c637e9c2a3afe3`。需要 CLI、Web、MCP client 及 Windows 原生模块。其他提交、商店版和仅有 CLI 可执行文件的安装未验证 |
| 构建好的宿主 | 需要 Git 与 Node.js ≥24.9 x64。在线时入口可用 WinGet 补装 Git，并在当前用户的 `%LOCALAPPDATA%\ControlEngineering\runtime` 准备校验过的 Node.js。离线时可通过 PATH 提供二者。自行构建宿主还需 pnpm 11.28.5 和固定提交要求的原生构建工具 |
| Python | 常规 GIL 版 CPython 3.10–3.13 x64。安装入口检测 PATH 和注册表，在线模式下可用 WinGet 安装用户级 3.12。可用 `CONTROL_INSTALL_PYTHON` 指定解释器。安装器新建隔离 venv 并安装锁定的数值依赖 |
| MATLAB | 已安装并激活 MATLAB R2023a 或更新版本、Simulink。安装控制器或轻量化插件时还核验 Optimization Toolbox 的 `quadprog` 及许可证，以支持随包的 MATLAB 专家控制器案例。配置文件中的其他模型若使用额外工具箱，需提供对应产品 |
| 磁盘 | 为独立 Python 环境、PyTorch wheel 缓存、MATLAB 组件和训练工作区预留空间。CUDA wheel 可占数 GB。首次联网安装时间主要取决于 wheel 下载 |

如需准备宿主，在新目录中克隆固定版本并按该提交的要求构建。在归档部署前先检查 `apps/cli/lib/bin.js`、`apps/web/dist/index.html` 和 Windows 原生模块。

```powershell
git clone https://github.com/deepseek-ai/deepseek-harness.git deepseek-harness
Set-Location deepseek-harness
git checkout --detach f3803c96974ad4a94195fb97e5c637e9c2a3afe3
pnpm install --frozen-lockfile
pnpm run build:artifacts
```

## 首次安装与使用

以下示例中的目录均为目标电脑上自行选择的路径。在解压目录打开 PowerShell。使用独立的 `--home` 可以在保留日常 Harness 配置的同时运行工程智能体。同一安装的后续命令须选择相同的 home。省略时依次使用 `DSH_HOME`、`%USERPROFILE%\.dsh`。如机器上存在多套 MATLAB，可传安装根或 `bin\matlab.exe`。

```powershell
$env:DSH_HOME = 'D:\HarnessData\control'
$hostDir = 'D:\Apps\deepseek-harness'
.\Install-ControlPlugins.cmd install --harness "$hostDir" --matlab 'C:\Program Files\MATLAB\R2024b' --roles model
.\Install-ControlPlugins.cmd install --roles controller lightweight
.\Install-ControlPlugins.cmd status
.\Install-ControlPlugins.cmd start --port 5288
```

启动器使用目标 profile 的已有凭据。首次使用对话，在打开的 Harness 设置页选择模型供应商并通过原生凭据界面输入 API Key。安装和确定性验收无需模型凭据。保留启动终端，以终端显示的本地认证 URL 访问网页。使用普通 `dsh web` 也可加载安装好的预设；需要 MATLAB 工具时，通过本发行包的 `start` 启动，以便建立专用连接。

在“控制工程工作台”选择本地工程目录并选择已启用的角色。会话目录须满足 Harness 的 NTFS 写入和 ACL 预检。新工程请在 `DSH_HOME/control-workspaces` 创建专用子目录，例如 `D:\HarnessData\control\control-workspaces\first-plant`。加装、升级、回滚和卸载角色都保留这个真实目录，原会话可继续选用同一绝对工程路径。宿主确认计划的签名密钥保存在同一用户安装的私有状态目录中。已有外部工作区保持原位置，继续使用原有的权限准备流程；安装器不会移动旧版本工作区或重新签名已创建的旧计划。

| 角色 ID | 示例请求 | 可核对的结果 |
| --- | --- | --- |
| `model` | “读取这份按行程分组的 CSV，列出输入输出，按完整行程留出测试，训练小型 MLP。” | 数据接口和分组、模型文件、训练与独立测试报告 |
| `controller` | “使用一阶离散对象 x[k+1]=0.85x[k]+0.2u[k] 设计预测时域 3 的 MPC，检查单步求解。” | 状态、输入和边界确认后生成控制器及求解报告 |
| `lightweight` | “用工作区内的专家动作记录训练小型策略，上一拍动作列是实际执行值。” | 确认动作单位、上一拍语义、幅值与变化率约束后生成模仿策略 |

## 加载机制与交付边界

固定宿主从 `profiles/web/package.json` 的 `dsh.profile.bundles` 依序解析 npm 包，读取 `dsh.bundle.patch` 并将 Cordis 层叠加到 profile。Web 侧依赖共享包的 `dsh.client` 声明和已编译的客户端工厂。角色延用固定提交的 standard 组合，通过 `dsh-skill-filesystem.customSkillDirs` 和原生 `skill` 工具发现技能。

| 包 | 内容 |
| --- | --- |
| `control-core` | 共享 Cordis/网页模块、数值 worker、跨角色资源、MATLAB 脚本、官方组件安装和验证入口 |
| `control-model` | 对象建模预设和工具入口、角色 Skill、数据建模知识、案例与参考材料 |
| `control-controller` | MPC 设计与调优预设和工具入口、设计 Skill、求解器资料与案例 |
| `control-lightweight` | 轻量化预设和工具入口、蒸馏 Skill、专家模仿和策略优化资料与案例 |

三个业务包各声明依赖 `core`。对象、控制器和轻量化的资源索引分别覆盖 6、6、5 个技能名，包含各自的入口 Skill。安装器合成所选资源索引，用 SHA-256 核验随包文件。数值算法之间有直接 Python 导入关系，保留为共享 worker，以便跨角色接续产物。跨角色参考实现和共同引用的案例也只存一份。在目标电脑上建立相对 `link:` 依赖和目录联接，以目标宿主提供的 Cordis、Schemastery、工具协议、命令/Zod、Windows 沙箱模块和 MCP client 运行。安装阶段将 Skill 与解释器路径绑定到本次目标。更换电脑时从发行包重装即可。

从 `control_library_search` 返回的路径可以读取案例、知识、源码和精选历史报告。报告中的指标对应原案例执行。复跑某些归档案例需要用户持有的原始标定、数据或模型。请在工作区副本中按 `harness-plugin/control-skill-library/sources.json` 和 `cases/matlab-scenes/inputs.json` 核对外部输入。三个仅限本地学习的源文件在 `snapshot.json` 的 `local_study_only` 中保留原件哈希；原数据、训练权重与临时会话均不在发行包内。最小工作流验收使用自动生成的合成数据。

本版未改写上游源码。宿主兼容范围受上述内部模块路径及 MCP client 实现限制。工程侧原有的 MCP 适配器约束错误、超时与调用终态，启动时通过 Cordis overlay 注册官方 stdio server，并传入 Toolkit 的 `tools/tools.json`。MATLAB 使用专用进程、私有 APPDATA 和独立工具路径。MathWorks MCP Server v0.16.1、MATLAB MCP Server Toolbox 0.5.0、Simulink Agentic Toolkit 2026.11.c 从固定官方发布资产安装，逐个校验 SHA-256。宿主源码核查入口为 `apps/cli/src/profile-boot.ts`、`packages/boot/app-boot/src/profile.ts` 和 `packages/bundle/web-app/presets/standard.patch.yml`。来源和案例再分发限制见共享包中的第三方声明。

## 验证与故障定位

```powershell
.\Install-ControlPlugins.cmd status
.\Install-ControlPlugins.cmd verify
.\Install-ControlPlugins.cmd verify --workflows
```

`status` 检查已登记链接和被宿主接受的包。单次 `verify` 启动一次性 MATLAB，核验许可证、MCP 工具列表、会话身份、算术、生成的小型 Simulink 模型的仿真及 Toolkit 对模型内容的读取。`--workflows` 另开临时 Web 服务，以原生 Session 和合成数据运行已启用角色的最小任务。每角色检查专属 Skill 和资源；测试结果在当前安装版本的 `test-output/installed-*/result.json`。这些确定性操作不调用语言模型。

| 症状 | 处理方法 |
| --- | --- |
| 宿主 revision 或构建文件缺失 | 指向上表规定的已构建 checkout，确认传的是仓库根，且 Node 与原生模块架构一致 |
| 同名包已存在、注册被外部修改 | 安装器会在覆盖前终止。旧版单体包与新共享包同名。可选新的 `--home`；要迁移原 profile，先备份并用旧 Harness 的插件管理器移除旧包 |
| wheel 找不到或 Python 版本不合适 | 指定常规 64 位解释器，检查离线缓存的 Python 小版本与目标一致。改变 Python 小版本后重新准备缓存 |
| MATLAB 启动超时、许可失败、工具缺失 | 用 `--matlab` 指定已激活版本，检查 Simulink 和所需工具箱许可。检查 3 个官方文件的完整性及本机回环连接。修复后重跑安装 |
| 无法建立目录联接、工作区预检失败 | 使用本机 NTFS、当前用户可写的 profile 和工作区。检查受控文件夹访问、沙箱或企业终端策略报出的具体拒绝，不向整个磁盘授予额外权限 |
| Web 启动或端口冲突 | 关闭该 profile 之前的 Web 服务，必要时退出它的专用 MATLAB，再以 `start --port 5290` 启动 |

## 升级、停用、卸载与恢复

先结束同一 profile 的作业，关闭 Web 终端和它的专用 MATLAB。在新发行目录运行 `upgrade`。重复执行同一安装会复用已验证的环境。安装器在 `DSH_HOME/control-plugins-v1` 保存运行版本、环境和事务记录。

```powershell
.\Install-ControlPlugins.cmd disable --roles controller
.\Install-ControlPlugins.cmd enable --roles controller
.\Install-ControlPlugins.cmd upgrade
.\Install-ControlPlugins.cmd uninstall --roles model
.\Install-ControlPlugins.cmd uninstall --roles controller lightweight
.\Install-ControlPlugins.cmd rollback
.\Install-ControlPlugins.cmd recover
```

独立 Python 环境损坏时，运行 `upgrade --repair` 重新建立环境并检查安装。离线维修时同时传 `--offline --cache <缓存目录>`。已有 pnpm v9 锁文件的 profile 会同步更新该包的本地依赖项，未知锁文件版本会报告错误。

注册时只管理四个已知包名，在本地备份原 profile 清单、包链接及安装状态。第三方包与用户自定义字段继续保留。进程中断后，下一次运行自动读取 `pending.json` 恢复之前的状态；`recover` 可显式执行。若中断后有人修改了同一份清单，程序会提示核对备份，避免用旧副本覆盖新修改。`rollback` 撤销上一次成功的变更。卸载最后一个角色同时撤销共享包注册。历史版本、虚拟环境、签名密钥和测试保留在 `control-plugins-v1` 供回滚。用户的托管工程位于其同级 `control-workspaces`。永久清理前请先备份所需工程与私有状态，确认所有角色已卸载、专用进程已退出，再移除本产品自己的 `control-plugins-v1` 目录。

## 联网与离线准备

首次在线安装需要能访问 PyPI/wheel 镜像和 GitHub 的 MathWorks Releases。安装 Python、构建上游宿主、模型对话分别需要相应的下载服务、npm registry 和模型服务。许可证依本地 MathWorks 的授权方式，网络许可证可能仍须连接许可证服务器。

在与目标相同 Windows x64 和相同 Python 小版本的联网电脑上，解压同一发行包后运行：

```powershell
.\delivery\prepare-offline.ps1 -Cache D:\Transfer\control-cache -Python C:\Python312\python.exe
# 断网复查对应 Python 小版本的 wheel 依赖解析和三个 MATLAB 组件哈希
.\delivery\prepare-offline.ps1 -Cache D:\Transfer\control-cache -Python C:\Python312\python.exe -VerifyOnly
```

将完整发行包和离线缓存带到目标。缓存应有 `wheels/` 和 `matlab/`，后者存放 `matlab-mcp-server-windows-x64.exe`、`MATLABMCPServerToolbox.mltbx`、`simulink-agentic-toolkit.mltbx`。目标应事先准备已激活的 MATLAB 产品、可运行的固定宿主、Node、Git 和匹配的 Python。若在隔离网内自行构建宿主，应提前按该提交的锁文件填充 pnpm store 并准备原生构建所需依赖；直接复制含原机器 pnpm 联接的目录可能造成失效。

```powershell
.\Install-ControlPlugins.cmd install --offline --cache D:\Transfer\control-cache --harness D:\Apps\deepseek-harness --roles model controller lightweight
```

`--offline` 将 pip 限制为本地 wheels，并只允许使用通过官方 SHA-256 检查的 MATLAB 资产。缺项时程序报告具体步骤。可在完全离线时使用确定性工作台、技能资源、MATLAB 和数值流程；自然语言对话取决于配置的模型服务是否可达。
