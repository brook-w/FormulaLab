# FormulaLab

从 CSV 中寻找简短的数学公式，用从未参与选式的数据检查误差。适合实验记录、工程测量和仿真表格。核心使用 NumPy 和 pandas，在本地 CPU 上运行。

例如，给定四列数值 x、z、u、v 和一列带噪声的观测值，程序可以挑出 **x²/z**，估计系数和截距，也可以只返回常数。输出是经验关系，不能据此推断因果或宣布发现科学定律。

## 快速开始

使用 Python 3.13，在虚拟环境中运行以下命令。

```sh
git clone https://github.com/brook-w/FormulaLab.git
cd FormulaLab
python -m pip install -r requirements.txt
python formulas.py data/airfoil.csv --target db --features freq angle chord speed thick --group group
python -m unittest -v
```

把文件名替换为自己的 CSV。目标列和 1 至 15 个输入列需要是有限数值。相同实验条件下的多次测量请用同一个分组编号，至少准备五组。省略 `--group` 时按行随机切分，不适用于时间序列预测。

输出中 `equation` 是公式，`scores.search` 是它在留出数据上的误差。比较 `rmse` 和 `mae` 时越小越好。程序同时给出常数、线性、二次和二次岭回归作为参照。机翼数据的五折误差为 4.36 dB，线性回归为 4.88 dB，二次岭回归为 4.31 dB。单次运行只展示其中一折。

在上述命令末尾增加 `--nested` 可以尝试 `(x+z)/(u+v)` 等嵌套项，限 2 至 6 个输入。这个选项适合检验更复杂的关系，但可能降低外推精度。它不检查物理单位。神经网络仅用于独立对照实验。

- [AlphaGPT 与 AlphaMaster 的组合实验、耗时及反例](hybrid-study.md)
- [原型验证与两个神经网络的对照](baseline.md)
- [论文、数据与验证方法](研究依据.md)

## 复现实验

运行 `python validate.py` 和 `python transfer.py` 可重新生成两份示例 CSV、按组验证结果与合成对照。脚本会覆盖对应的派生文件。原始数据文件已随仓库提供。

额外的神经网络实验依赖外部源码和 PyTorch，本次使用 CPU 版 PyTorch 2.16.0。仅在了解并信任这些版本的源码后，才在 FormulaLab 目录下执行以下步骤。两个外部项目应与 FormulaLab 位于同一父目录。

```sh
git clone https://github.com/imbue-bit/AlphaGPT.git ../AlphaGPT
git -C ../AlphaGPT checkout --detach d851f2221dcaf4d53a707344f68ae6801e3e5af5
git clone https://github.com/rojernotstrong/AlphaMaster.git ../AlphaMaster
git -C ../AlphaMaster checkout --detach ce246f23d297db75eff31538f66dea977b1f191a
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python network.py
```

## 数据与代码

- Brooks、Pope 和 Marcolini（1989），[Airfoil Self-Noise](https://doi.org/10.24432/C5VW2C)，UCI Machine Learning Repository。派生表重命名各列，按频率之外的四项工况分组。
- Tsanas 和 Xifara（2012），[Energy Efficiency](https://doi.org/10.24432/C51307)，UCI Machine Learning Repository。原表改名为 buildings.xlsx，派生表选取六列输入，并按建筑形状分组。

两份数据均按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 提供，数据授权仅适用于对应数据。仓库未包含两个外部项目的源码或权重。FormulaLab 代码尚未指定开源许可证。
