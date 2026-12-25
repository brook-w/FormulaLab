# 把 AlphaGPT 和 AlphaMaster 的哪些部分放到一起

**研究 002 · 2026-12-25**　[回到 FormulaLab](README.md) · [初次对照](baseline.md)

小范围搜索先把候选算完。算不完时，保留高分公式，每次只改一个变量或运算符，并留一部分预算探索别的方向。AlphaGPT 可以作为可选的候选来源。当前实验中，神经网络带来的额外命中较少，耗时较高。

例如，已经试出 `(x+z)/(u+x)` 比多数猜想接近答案，就保留它，尝试把最后一个 x 换成 v。这样有机会找到 `(x+z)/(u+v)`。如果反复围绕同一条错误公式打转，随机探索可以带来新起点。

## 一、怎么拆，怎么合

| 模块 | 源码观察 | 在 FormulaLab 中的取舍 |
|---|---|---|
| 生成候选 | [AlphaGPT 逐个选择符号](https://github.com/imbue-bit/AlphaGPT/blob/d851f2221dcaf4d53a707344f68ae6801e3e5af5/model_core/engine.py#L59-L109)，[原模型](https://github.com/imbue-bit/AlphaGPT/blob/d851f2221dcaf4d53a707344f68ae6801e3e5af5/model_core/alphagpt.py#L221-L271)使用多个输出头。[AlphaMaster](https://github.com/rojernotstrong/AlphaMaster/blob/ce246f23d297db75eff31538f66dea977b1f191a/model_core/alphagpt.py#L143-L161)已简化为单个输出头 | 只把输入前缀和下一个符号的分数作为接口。本次用 AlphaGPT 原类从零训练，不拼接两套网络权重 |
| 限定合法公式 | [AlphaMaster 约束采样](https://github.com/rojernotstrong/AlphaMaster/blob/ce246f23d297db75eff31538f66dea977b1f191a/model_core/engine.py#L145-L215)根据栈深和剩余位置屏蔽不合适的选择 | 实验先固定两对变量各做一次运算，再合并结果。加法、乘法交换位置只计一次，减法、除法保留次序 |
| 留下好公式 | [AlphaMaster 回放池](https://github.com/rojernotstrong/AlphaMaster/blob/ce246f23d297db75eff31538f66dea977b1f191a/model_core/engine.py#L746-L822)按得分和年龄重采样旧公式 | 本次在高分公式附近改一个符号，避免把原式重复计入探索预算。改写方法是本实验的设计，原版回放训练未复刻 |
| 计算与验证 | [AlphaGPT 计算栈](https://github.com/imbue-bit/AlphaGPT/blob/d851f2221dcaf4d53a707344f68ae6801e3e5af5/model_core/vm.py#L11)保留原尺度，[AlphaMaster 计算栈](https://github.com/rojernotstrong/AlphaMaster/blob/ce246f23d297db75eff31538f66dea977b1f191a/model_core/vm.py#L155)做信号标准化。[AlphaMaster 训练](https://github.com/rojernotstrong/AlphaMaster/blob/ce246f23d297db75eff31538f66dea977b1f191a/model_core/engine.py#L884-L923)用验证分更新最优解和候选池 | 由本仓库用原单位计算、拟合系数、检查除零。搜索时不使用最终测试数据。保留常数预测与独立回归对照 |
| 可复现性 | [注册表](https://github.com/rojernotstrong/AlphaMaster/blob/ce246f23d297db75eff31538f66dea977b1f191a/model_core/registry.py#L1-L28)和[词表版本](https://github.com/rojernotstrong/AlphaMaster/blob/ce246f23d297db75eff31538f66dea977b1f191a/model_core/vocab.py#L1-L22)能发现符号编号变动 | 下一步给导出的公式保存变量顺序、运算含义、版本、训练范围与数据分组。单靠符号名称不能检测算子实现变化 |
| 多路探索 | [多个搜索池交换候选](https://github.com/rojernotstrong/AlphaMaster/blob/ce246f23d297db75eff31538f66dea977b1f191a/model_core/island_engine.py#L21-L85)和[相似度惩罚](https://github.com/rojernotstrong/AlphaMaster/blob/ce246f23d297db75eff31538f66dea977b1f191a/model_core/engine.py#L550-L585) | 可在更大的搜索空间对照独立起点与交换候选。仅在训练数据上相似的公式可能在范围外表现不同，先保留不同结构 |

这里直接使用的外部模型类来自 AlphaGPT。AlphaMaster 提供的是方法启发。两个项目原有的金融特征、交易评分、仓位和下单逻辑均不参与 FormulaLab 的公式评分。

## 二、用相同的候选次数比较

[实验代码](hybrid.py) · [首轮 120 次](results/hybrid.csv) · [追加对照 90 次](results/hybrid_controls.csv)

三道题分别是两组和的比值 `(x+z)/(u+v)`、差乘和 `(x-z)*(u+v)`、两组乘积之和 `x*z+u*v`。目标统一取 4 加上表达式的 1.8 倍。每题 10 个种子，方法间用同一批样本。每次 300 行训练数据，四个输入均匀分布在 0.5 到 3，训练噪声标准差为信号标准差的 1%。训练结束后生成 100 行同范围样本和 100 行 x 在 4 到 6 的样本。

| 方法 | 比值 | 差乘和 | 乘积之和 | 合计 | CPU 耗时中位数 |
|---|---:|---:|---:|---:|---:|
| 从去重目录随机取 | 1 | 0 | 0 | 1/30 | 0.027 秒 |
| 目录随机取＋高分改写 | 5 | 2 | 6 | 13/30 | 0.033 秒 |
| 逐符号均匀随机 | 1 | 3 | 3 | 7/30 | 0.028 秒 |
| 逐符号随机＋高分改写 | 2 | 7 | 9 | 18/30 | 0.033 秒 |
| AlphaGPT | 0 | 0 | 6 | 6/30 | 1.812 秒 |
| AlphaGPT＋高分改写 | 5 | 6 | 9 | 20/30 | 1.503 秒 |
| 全部算完，另计预算 | 10 | 10 | 10 | 30/30 | 0.416 秒 |

**最有用的比较**是同样按符号生成、同样改写高分公式的两行。两种方法有 13 次都命中，5 次都失败，神经网络单独命中 7 次，随机方法单独命中 5 次。神经网络在比值题上多命中 3 次，在差乘和上少 1 次。仅三道题，无法证明优势可以推广。全枚举在这个规模下更快也更可靠，扩大变量数和树深后要重新计时。

### 计数与复核方法

- 7 个位置依次是 `a b r c d s t`，表示 `(a r b) t (c s d)`。变量 0 至 3 是 x、z、u、v，算子 0 至 3 是加减乘除。16,384 种写法经交换律合并后有 8,164 种。没有执行完整的代数化简。均匀抽原始符号时，能交换位置的表达式会获得更多抽样机会。因此追加了逐符号随机对照，避免把这项差异算到网络头上。
- 除全枚举外，每次计 16 批，每批 32 条不同的规范写法。无定义和常数候选也占预算。重复提案按缓存评分，空出的名额从未用目录随机补齐。改写组从第二批起每批改写 16 条，父式从训练分最高的 16 条中随机取。模型仅根据自己的提案获得反馈。搜索耗时包含模型初始化和拟合，不含公共目录的建立。不同机器耗时会有差异。
- 每条结构在训练集拟合截距和倍率，按训练 R² 选一条。表中命中衡量新样本上允许平移、缩放后的结构一致性，容差为 1e-8。另检查了所有命中编码，只出现三条目标及差乘和的反号形式。CSV 的 inside 和 outside 列使用训练时估计的系数，记录预测均方根误差，未在测试数据重拟合预测系数。
- 所有答案均可用给定语法表示。实验复用了初次研究中的比值问题，只有三个目标族。结论限于此设计，不代表真实数据发现率。上一轮使用另一种语法和重复计数方式，不能跨轮直接比较命中率。

## 三、加入嵌套结构对真实表格有用吗

[独立验证脚本](nested_benchmark.py) · [合成样本](results/nested_synthetic.csv) · [实际工况与建筑仿真逐折记录](results/nested_grouped.csv)

命令行增加了可选的 `--nested`。它直接枚举有限的成对组合，再由原有分组验证选择项数。此处没有启用神经网络。新增结构包括两组和或差相乘、和或差除以和、两个乘积相加或相减。限制为 2 到 6 个输入，避免候选矩阵过大。

前一轮的比值结构不在原候选库里。这次四个变量的候选从 72 增至 246。加入 1% 噪声，30 次均挑出该结构，外推误差中位数从 0.382 降至 0.00077。纯噪声 30 次均返回常数。这个例子是按已知缺口设计的功能检查，不能当作盲测成绩。

| 留出任务，RMSE 越低越好 | 原版 | 加入嵌套项 | 二次岭回归 |
|---|---:|---:|---:|
| 机翼噪声，五折陌生工况 | 4.36 | 4.35 | 4.31 |
| 机翼噪声，留出最高风速 | 4.90 | 6.64 | 4.53 |
| 建筑供暖，留出整种形状 | 4.45 | 4.56 | 3.91 |
| 建筑制冷，留出整种形状 | 5.23 | 4.75 | 4.47 |

最高风速测试给出了具体反例。扩展版选入了 `频率×弦长 + 攻角×风速` 这样的组合，直接把不同单位的数值相加。它在训练工况中可拟合，在陌生速度上误差增大。此次比较无法单独认定量纲问题是误差增加的原因。默认仍用原版，下一项优先研究单位约束和按输入范围留出验证，并把二次岭回归作为必须面对的参照。

## 复算

基础环境和额外依赖见 [README](README.md)。前两条命令只需基础环境。第三条需要同级外部源码和 PyTorch。

```sh
python nested_benchmark.py
python hybrid.py --controls
python hybrid.py
```
