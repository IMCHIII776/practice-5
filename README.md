# Session 5：PyTest 与 TDD 作业

已完成三份练习的 Python 实现、原题测试、补充测试和 GitHub Actions 配置。所有模型均使用 NumPy 手写梯度下降，没有调用 sklearn 模型。

## 文件对应关系

| 原题 | 完成目录 | 内容 | 最终测试数 |
| --- | --- | --- | --- |
| practice-pytest-TDD-1.md | python_practice/ | 查找重复、集合差、元组平方、字典合并、ToDo、单层展开列表 | 16 |
| practice-pytest-TDD-2.md | linear_regression_tdd/ | MyOwnLinearRegression，均方误差和梯度下降 | 5 |
| practice-pytest-TDD-3.md | logistic_regression_tdd/ | MyOwnLogisticRegression，sigmoid、交叉熵梯度、二分类预测 | 7 |

每个子目录均包含实现文件、requirements.txt、tests/、pytest.ini 和 .github/workflows/test.yml，可单独作为仓库提交。顶层另有汇总测试配置及矩阵工作流，可将整个目录作为一个仓库提交。

## 本地运行

在解压得到的 pytest_tdd_homework 目录打开终端，执行：

```bash
python -m venv .venv
```

Windows PowerShell 激活环境：

```powershell
.\.venv\Scripts\Activate.ps1
```

若当前 PowerShell 不允许激活脚本，可以直接使用 `.\.venv\Scripts\python.exe` 替代下列命令中的 `python`。

```bash
python -m pip install -r requirements.txt
python -m pytest -v
```

也可以进入任意一个项目目录，安装其 requirements.txt 后执行 `python -m pytest -v`。

本次实际运行环境为 Windows、Python 3.15.0、NumPy 2.5.4、pytest 9.2.0。GitHub Actions 按原题使用 Python 3.12；尚未在远端执行。

## 原题第 3 份测试的数据问题及处理

原题随机种子为 42，两类数据分别来自中心为 [1, 1] 与 [3, 3] 的正态分布，每类 100 个样本，标准差均为 1。样本存在重叠，不能由这个生成方法保证线性可分。

按原题参数 learning_rate=0.1、n_iters=2000 实际运行，准确率为 **0.925**，所以原题的 `assert accuracy > 0.95` 失败。该结果及未修改的原始断言见 `test_results/02_original_tests.txt`；三份原题全文保存在 `assignment_sources/`。

本作业采取以下可核查的修正：

1. 在高准确率测试 `test_logistic_regression_on_synthetic_data` 中，将第二类中心从 [3, 3] 改为 [5, 5]，保持随机种子、样本数、训练参数及 **>0.95** 的断言。实测准确率 **0.995**。测试代码中已标注这一行修改。
2. 另增 `test_original_overlapping_clusters`，保留原来的两簇数据，对该重叠数据检查准确率 >0.90，实测为 0.925。该检查与上面的 >0.95 测试是不同用例。
3. 另用独立生成的训练集和未见过的测试集检验泛化预测，准确率要求仍为 >0.95。

因此，最终 28 项通过是包含上述公开修正的数据测试结果；并非原题的全部断言在未修改情况下通过。若课程要求原样保留数据与断言，应向教师说明上述实测问题。

## TDD 与测试结果

| 阶段 | 实际结果 | 记录 |
| --- | --- | --- |
| Red：先提取原题测试，尚无实现模块 | 3 个 ModuleNotFoundError，符合原题红灯阶段 | test_results/01_red.txt |
| 首次实现后运行未修改的原题测试 | 9 passed，1 failed；暴露第 3 题的数据问题 | test_results/02_original_tests.txt |
| 修正测试数据并增加边界检查 | **28 passed** | test_results/03_green_final.txt |
| 逐个子项目独立运行 | 基础 16 passed，线性回归 5 passed，逻辑回归 7 passed | test_results/04_standalone_*.txt |

线性回归原题随机数据的实际学习结果：权重 **2.97701499**，偏置 **2.10752431**，均处于原题要求的误差范围内。

补充测试覆盖：空容器、重复项唯一性、输入不被修改、ToDo 返回副本及独立实例、仅展开一层、多特征回归、未见样本预测、常数目标、单步梯度更新、sigmoid 极值与分类阈值。sigmoid 使用与标准公式等价的稳定计算，防止 exp 在极端负输入时溢出。两类模型沿用题目接口：X 为二维 NumPy 数组，y 为一维数组；使用前先 fit。

## GitHub Actions 提交方式

顶层 `.github/workflows/test.yml` 在 main/master 分支的 push、pull_request 或手动触发时，分别进入三个项目安装依赖并运行测试。只提交其中一个项目时，使用该项目自带的工作流即可。

若提交整个作业，请让本 README、三个项目目录及顶层 .github 同处于 GitHub 仓库根目录。不要把它们再包进仓库中的一层子目录，否则工作流的相对路径需要调整。

代码与工作流均已在本地准备好。由于没有提供 GitHub 目标仓库，本次未创建仓库、未推送代码，也未声称远端 Actions 已通过。将文件上传或推送至自己的 GitHub 仓库后，在 Actions 页面查看真实运行结果。Gitee 仓库不会执行 GitHub Actions。
