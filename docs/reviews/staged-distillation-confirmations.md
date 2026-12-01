# 轻量化工作流的签卡回放

工程卡按用户确认的停止点、工况、预算和输入版本授权。一张卡可以包含信号和训练两个范围，两条范围回执仍只算一次签署。以下是三种独立测量。计数来自签卡命令或各自的作业记录。

## 重新审阅历史提案

脚本解压两段原生会话，取实际提交过的请求。第一段使用过多次覆写的配置文件，回放从对应的历史卡恢复当时的配置内容。随后在独立工作区复制已发布输入，使用当前版本的 Harness 生成新卡。原有签署、作业记录、用户凭证均不转移。

| 历史会话 | 原有签署 | 回放签署 | 签卡前被拦截的请求 |
|---|---:|---:|---|
| `5d9b106e-ea3e-4d5b-9d3c-6211bce971b6`，专家采集 | 3 | 1 | seq 384 的两条工况只改名称和分区，物理输入重复。seq 444 的参考序列首拍为 0，声明初值为 0.5。seq 516 修订通过。 |
| `ee2efcc8-a5b0-4c12-8500-788c548e0082`，采集至 PGAC 原对象验收 | 13 | 10 | seq 814 的资格域矩阵排列违反物理上下界。seq 869 的探针 5、25、45 落在训练轨迹。seq 981 的学生工况与冻结的留出工况共享物理前缀。 |

第一段的 1 张只涵盖历史会话真正提交过的专家采集。第二段保留了用户明确要求的第二种网络、调整采样激励、重新核验扩大的资格域及独立最终验收等真实签卡。运行时预测越界仍由计算阶段判定。

## 按正式数值运行的配置重放

从两条正式路径的 `operations.json` 读取每个阶段实际使用的 `inputs` 和 `config`，在其已发布产物的独立副本内操作原生签卡命令。所有正式路径的计算结果来自另外运行的数值作业。签卡回放本身只建立和签署提案。

| 数值路径与交付停止点 | 实际重放阶段 | 签卡 |
|---|---|---:|
| 第一条，独立模仿策略 | 专家采集、模仿训练、原对象评估 | 3 |
| 第一条，含首批 fail-fast 之后的冻结诊断 | 上述 3 阶段，再单独评估尚未执行的第 10、11 号工况。两个子请求各有明确的工况及停止点。 | 5 |
| 第二条，沿用既有可微对象资格，按数值作业原样分步运行 | 精简采集、以 `purpose="pgac_seed"` 训练种子、PGAC、原对象验收 | 4 |
| 第二条，明确授权 PGAC 工作完成后直接验收 | 同一精简采集和训练种子，第三张卡的 `evaluate_after_training=true` 同时审阅 PGAC 及冻结的验收工况、指标和门限。 | 3 |
| 第二条，上述合并停止点同时从头准备可微资格 | 增加独立原对象取样 `sample_model` 和 `validate_differentiable_model` 各一张。使用历史中最后通过的配方在产物副本上实际重签。 | 5 |

正式数值运行共记录了第一条 5 次受保护操作和 10 条范围回执，第二条 4 次受保护操作和 8 条范围回执。切换为合并停止点的计数使用同一数值配置另行签署。原生事件的 `source.kind` 是 `native_user_command`，这些自动化回放的 `confirmation_source` 均为 `test_fixture`；没有真人浏览器签署计时。

## 合并签卡后的计算与恢复

另取第二段历史中最后一份合格训练配置，将预算明确改为 1 个 epoch，签署一张包括验收的工程卡。一张卡在真实 Harness worker 中产生一个作业，训练发布 `external_pgac_candidate-ef59193776f2`。该作业使用这个直接返回的候选和冻结配置调用正式原对象验收，产物为 `external_optimized_policy-ceb5ec690862`，判定为 `rejected`。验收记录和训练记录引用同一确认，测试轨迹未用于选模。签署后篡改 epoch 被拒，同卡重复提交返回原来的 job ID 和 attempt ID。两次历史回放在各自独立工作区写入 `review-replay.json`，组合计算的记录还含作业和尝试 ID。

聊天卡点击签署后使用宿主的会话队列传递本阶段续跑请求。断线重试沿用同一 requestId。已签请求的输入和配置由宿主的签名快照恢复。工作台仍区分“确认”和“执行阶段”，恢复失败作业继续使用其明确的重试或续接入口。MATLAB 原对象验收使用独立的专用进程授权；上述合并数值路径覆盖 Python 原对象路线。

## 复现

在已构建 Harness、Web 插件和 Python 工程环境的仓库根目录运行。第一个参数提供保存原生历史和已发布工程产物的原仓位置。指向原仓的数据只读。历史回放使用执行脚本所在 checkout 的 `test-output/s1-*` 和 `test-output/s2-*` 短目录，避免 Windows 嵌套导出路径过长。每次运行将完整摘要另存至 `test-output/historical-reviews/session-<会话标识>.json`。

```powershell
$historyRepo = 'D:\cases\control-agent-harness'
$env:CONTROL_TEST_PYTHON = (Resolve-Path '.venv\Scripts\python.exe').Path
node scripts/replay-engineering-reviews.mjs $historyRepo --combined

$firstRun = 'D:\cases\first-run'
$secondRun = 'D:\cases\second-run'
node scripts/replay-engineering-reviews.mjs $historyRepo --formal $firstRun $secondRun
```

正式运行目录下各有 `operations.json` 和 `workspace`。第二条默认沿用的物理资格产物必须存在。历史会话未随源码分发；应指向持有这两段历史的原仓。`--formal` 保存 `formal-card-counts.json`，含逐阶段操作名和不可变卡 ID。`--combined` 额外执行上述一轮独立的真实计算。

```powershell
Push-Location harness-plugin
node ../vendor/deepseek-harness/node_modules/tsdown/dist/run.mjs --config tsdown.config.ts
node --test tests/client-confirmation-card.test.mjs
Pop-Location
```

客户端回归使用编译后的 Web 插件、React 和 jsdom 验证点击、重复点击、断网后按同一身份续跑以及工作台交互。传输层为测试实现。历史回放另行使用原生 Harness 命令、会话投影与 Python worker 检查签名和作业记录。
