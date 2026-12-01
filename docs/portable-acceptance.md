# Windows 插件发行验收

本记录对应 `release/control-plugins-1.0.0-windows-x64.zip`，SHA-256 为 `fd7ed4fcdba902244d4a72458f2543afbcda94e7948ca600c7744697510ed688`。从已提交源码重新编译 Web 客户端和发行包，两份 ZIP 的字节散列相同。

## 测试环境

在同一台 Windows x64 电脑上新建测试用 DSH_HOME，使用提交 `f3803c96974ad4a94195fb97e5c637e9c2a3afe3` 的已构建官方 Harness、Node.js 26.13.0 和 Windows PowerShell 5.1。官方宿主是安装命令显式指定的输入。CPython 3.10.22 新建普通 venv，从独立缓存安装 14 个 wheel，包括 Torch 2.7.1+cu128。数值检查使用 CPU。`pip check` 通过。

测试从发行 ZIP 解压运行，未复制开发仓库的 venv、DSH_HOME、用户技能目录、MATLAB 插件安装目录或凭据。Windows 的长路径开关为关闭。业务验收单独指定了空的 `DSH_AGENTS_HOME`。离线缓存使用原始 wheel 和三个经过官方资产散列校验的文件。

## 实际执行

| 检查 | 观测结果 |
| --- | --- |
| 原生角色与资源 | 固定宿主的原生组合器通过单角色及组合检查。7 个非空安装组合均完成解包、索引和快照重建、引用核验及损坏检测。仅安装 controller 的独立 profile 只显示和装载该角色 |
| 对象模型 | 原生 Session 完成 `register_material → prepare_supervised_dataset → train_supervised`，产物为 `supervised_model`。使用 6 个合成行程、96 行样本和 3 轮训练；读取了 `train-object-model` 及随包参考代码 |
| 控制器设计 | `synthesize_mpc` 在原生数值作业中生成 `controller_design`，一阶对象的实际单步求解检查通过。核验了 `design-and-tune-mpc` |
| 轻量化 | `register_material → import_expert_data → train_external_imitation` 生成 `external_imitation_policy`。核验了 `distill-controller`。该测试覆盖原生审查表单对逐动作尺度的校验，以及 Windows 深层暂存目录中的策略导出 |
| MATLAB 与 Simulink | 专用进程报告 R2024b。MATLAB、Simulink、Optimization Toolbox 许可通过。MCP Server v0.16.1 注册 14 个工具，实际运算 6×7 得 42。新建并保存 SLX，实际仿真输出 42，SATK 的 `model_read` 读回 `ProbeConstant`，PID 与会话标识匹配 |
| 生产启动入口 | 在仅装控制器的隔离 profile 两次运行发行包的 `start`。Web 宿主通过 MCP 调用 MATLAB 得到 2+3=5，本地认证成功，首页返回 HTTP 200 |
| 配置合并与失败恢复 | 预置独立第三方本地依赖、用户字段和 pnpm v9 锁文件。故意提供宿主拒绝的 YAML，激活失败后清单恢复，未发布新安装状态。改用有效测试补丁后安装成功，第三方依赖、字段、锁项和补丁仍在。另以测试夹具模拟进程在事务中断开，恢复检查通过 |
| 生命周期 | 从较早测试构建升级、重复安装、分别启停、部分卸载、全部卸载、回滚均通过。重复安装沿用同一版本目录，用户工程文件内容保留 |
| 独立回归 | 19 项角色、原生组合、Web 客户端及 Windows 工作区预检通过；39 项客户端用例通过（两组有重叠）。12 项技能库测试、3 项安装事务测试通过。策略导出原有 15 项测试及新增 Windows 长路径回归均通过 |

## 复验与边界

原生工作流产生的角色、参考文件哈希、操作名和产物类型保存在[脱敏运行结果](portable-workflows.json)。安装和维护操作见[快速配置手册](portable-plugins.md)。

在安装包目录设置测试用 `DSH_HOME`，按手册执行 `install --offline --cache <离线缓存> --harness <已构建宿主>`，然后运行 `verify --offline --workflows`。安装器会报告 MATLAB 检查结果，原生工作流会输出每个阶段的结果文件位置。测试夹具在新建目录使用合成数据，确认来源标记为 `test_fixture`。交付仓库只保留脱敏结果，原始作业文件、会话 ID 和本机访问令牌不随包上传。

此轮实际覆盖同机隔离安装、离线使用和 R2024b。全新物理电脑、从公网首次下载全部组件、其他 MATLAB 版本、其他 Harness 提交、真实模型服务付费对话和实物控制均未执行。模型服务凭据由使用者通过目标 Harness 的原生设置配置。
