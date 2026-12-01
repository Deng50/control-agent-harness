---
name: warmstart-pgac
description: 以同一对象已训练的模仿 Actor 初始化有限时域 PGAC，验证动作一致性、感知残差对滚动代价的贡献和原对象闭环表现。
---

若输入是 Harness 已登记的可执行原对象和专家，用户要求学生在线闭环训练时，读取当次运行的角色技能 `distill-controller`，按 `validate_differentiable_model`、`optimize_external_policy`、`evaluate_external_pgac` 处理。启用 `replay.mode=online` 的前提是可执行的原对象及匹配的当前全状态映射。把专家示范作为动作锚点，将学生闭环轨迹按工况和决策时刻入池。选择要交付的版本前，核对真实原对象、实际模仿张量、冻结的验证/盲测计划及各族最坏结果。以下命令复跑归档参考案例。

准备训练数据、meta、已选控制器和模仿策略（相对库根默认 runs/expert、runs/mpc、runs/imitation）。输入声明须同一对象、同一特征顺序、动作单位和量程。要求相对名义模型的真实下一状态标签，各轨迹第一条以前一动作初值开始，后续上一实际动作等于前条已执行动作。

执行 `python -m controlkit.policy optimize --actor runs/imitation --controller runs/mpc/controller.json --epochs 20 --out runs/pgac`。按[弹簧案例](../../../cases/spring/README.md)输出 nominal_only、residual_coupled 两个自编版本与 selected。原案例热管理滚动器的行为及梯度路径见[PGAC 方法](../../../knowledge/pgac.md)。训练仅改变 Actor。核验第一次更新前动作差为 0，同一 Actor 两种滚动 J 不同，训练集感知拟合在留出验证集有效，Actor 梯度非零。按验证集先冻结策略，再逐工况查看专家/基线/候选测试跟踪、幅值越界和耗时。发现更改量程先重映射并重新采数或验证；不得以加载同宽权重取代语义检查。

跟踪精度优先时按指定输出的物理 RMSE 和动作预算选优，记录各条件与模仿基线配对的变化。训练前封存独立工况，技术细节见 knowledge/pgac.md 的跟踪验收说明。

在 Harness 正式产品路径，使用 prepare_pgac_seed 绑定已核验的专家数据集，可选择仅模仿动作精度拒收的真实权重，或提供种子与网络结构做随机初始化。保留拒收状态并测量第 0 轮。随后调用 optimize_external_policy，最后用 evaluate_external_pgac 在原对象上比较 MPC、初始 Actor、固定候选。若起点只用于研究且候选未过门，交付结论为无合格版本。
