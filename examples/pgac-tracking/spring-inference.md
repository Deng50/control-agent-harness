# 弹簧交付策略的单拍推理耗时

实验使用已通过原对象验收的第二份弹簧策略 `external_optimized_policy-10fd9f9e13cb`。网络结构为 5 → 32 → 16 → 1，隐层使用 tanh，全部参数使用 float64。原始交付包中 `model.pt` 的 SHA-256 是 `01408376ffb3be0f1b4d11a9266daf2a1c0008f5d83d21726abd7131741bc9e7`。

原验收计时取留出集 MPC 访问的前 64 个控制时刻。这些时刻覆盖两条轨迹。原始记录的中位数是 MPC 96.85 µs、PGAC 网络 627.50 µs。MPC 直接调用已加载的控制函数，网络组装当前特征后调用已加载策略的 `predict`。网络自身的校验、缩放与动作投影都计时。模块加载、对象推进和 Harness 外层结果核验在计时区间之外。

弹簧 MPC 在加载时预先求出六步二次型 Hessian 的逆。每拍先算无约束解并检查可行性，只有不满足约束的时刻才调用 SLSQP。完整 24 条轨迹的 1,056 个专家上下文中，36 拍调用了 SLSQP。中位数主要反映直接求解分支。

## 同机分段与整拍复测

每种控制器在 1,056 个相同输入上循环 9 遍，每拍轮换调用顺序，共计 9,504 次。下表单位为 µs。前三个网络的计时均包含从当前物理观测组装特征。末列的冻结入口在控制循环开始前一次性复制权重、缩放和约束，运行时使用 NumPy 的 float64 矩阵和激活函数。

| 耗时 | 原交付网络 | 优化后默认 Torch 入口 | 冻结 NumPy 入口 |
|---|---:|---:|---:|
| 特征组装、校验与归一化，中位 | 60.15 | 41.50 | 11.40 |
| MLP 前向，中位 | 44.30 | 43.50 | 7.10 |
| 输出反归一化及有限性检查，中位 | 22.00 | 8.20 | 4.50 |
| 动作幅值与增量约束，中位 | 72.40 | 3.10 | 2.30 |
| 返回结果，中位 | 9.40 | 1.90 | 0.40 |
| **整拍，中位** | **222.20** | **104.10** | **26.40** |
| **整拍，P95** | **371.89** | **182.50** | **47.10** |

同轮 MPC 整拍中位为 45.50 µs，P95 为 114.56 µs。直接解那一组的中位为 45.20 µs，调用 SLSQP 那一组为 2,522.05 µs。旧网络在单拍中多次将输入、原始输出、上一实际力送入 Torch 做类型、形状、有限性和边界检查；微小张量的分派开销超过了三层线性运算本身。默认入口保留 Torch 的线性和激活运算，单通道物理投影直接比较标量的幅值、上一力与变化率界限。冻结入口还能省去每拍的 Tensor 转换和通用网络分派。输入与原始输出的有限性检查以及幅值与增量交集均保留。

相对同轮旧网络，优化后的默认入口快 2.13 倍，冻结入口快 8.42 倍。相对该 MPC，冻结入口的中位用时降低 42.0%。原验收记录中的 MPC 计时还包含第二次重复测量 104.45 µs；历史表按照展示的 96.85 µs 计算出 6.48 倍，历史报告只记录了整拍耗时。

## 加载与控制效果

将新 ZIP 解包，在包含 `policy_runtime.py` 的 `bundle` 目录中加载。以下两个操作在初始化时执行，随后每个控制周期只调用一次 `predict`。

```python
from policy_runtime import load_external_policy

policy = load_external_policy(".")
controller = policy.freeze_numpy_controller()
# 本案例 features 为一维 float64 数组，顺序以包内 features.json 为准。
# previous_action 为上一拍实际施加的力，一维 float64 数组。
force = controller.predict(features, previous_action=previous_action)
```

如需与原 Torch 逐拍完全相同，可直接调用 `policy.predict(features, previous_action=previous_action)`。训练或更换权重后应重新构造冻结控制器。

两种入口的 `model.pt` 文件字节和全部 737 个参数值与原交付包相同。分别在原对象上重放 24 条轨迹、共 1,056 拍，默认入口逐拍动作和状态最大差均为 0。冻结入口的最大控制力差为 8.88×10⁻¹⁶ N、位置差为 2.22×10⁻¹⁶ m、速度差为 3.61×10⁻¹⁶ m/s，各轨迹位移 RMSE 最大差为 2.78×10⁻¹⁷ m。验收容差为各自物理单位的绝对误差 10⁻¹²。三者的平均位移 RMSE 均为 0.1338678549 m，控制力 RMS 为 0.9805691206 N，每拍力增量 RMS 为 0.3953286568 N，硬约束越界均为零。

## 复现

在 Windows 仓库根目录执行以下命令。需要原实验目录中的交付凭证、原始 ZIP、对象和控制器源码、封存工况和原始逐拍轨迹。这些本机实验材料位于 `test-output/spring-seed-release-20261129`。选择空的输出目录可以保留已发布包和原始计时。

```powershell
$env:PYTHONPATH = 'src'
$env:PYTHONUTF8 = '1'
$study = 'test-output/spring-seed-release-20261129'
$out = 'test-output/spring-inference-reproduction'
$artifact = 'external_optimized_policy-10fd9f9e13cb'
.\.venv\Scripts\python.exe -B scripts/verify_policy_runtime_upgrade.py --study $study --output $out
if ($LASTEXITCODE -ne 0) { throw '策略包重放未通过' }
.\.venv\Scripts\python.exe -B scripts/bench_policy_latency.py --study $study --artifact $artifact --new-bundle "$out/bundle" --output "$out/latency.json" --passes 9
```

重放脚本用正式导出器生成新包，在独立 Python 进程中打开两个 ZIP，检查清单、模型参数和原始对象版本，再让两个控制器分别使用各自上一拍的状态和执行力。计时脚本另取相同专家输入，固定一个 CPU 线程和 batch 1，记录无插桩的整拍耗时和单独插桩的分段耗时。报告给出中位数、P95 和原始整拍样本。各段中位数对应的样本可能不同。
