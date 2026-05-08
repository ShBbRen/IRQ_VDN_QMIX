# 高级强化学习-2026春-作业三

## 作业内容

实现IQL、VDN以及QMIX算法。

## 作业描述

### 环境描述

本次作业的环境为[多智能体粒子环境(MPE)](https://pettingzoo.farama.org/environments/mpe)中的[SimpleSpread](https://pettingzoo.farama.org/environments/mpe/simple_spread)环境，其中$N$个智能体需要协作到达$N$个地标，每一步依据到达每个地表最近智能体的距离之和给出奖励，如果智能体相撞则会受到额外惩罚。智能体具有$5$维离散动作空间，从$0$至$4$依次代表代表静止以及左右下上，智能体的观测空间以及环境的状态空间请参考上述链接。

### 任务描述

在本次作业中，你将实现三种基于值函数的多智能体算法[IQL](https://arxiv.org/abs/1511.08779)，[VDN](https://arxiv.org/abs/1706.05296)和[QMIX](https://arxiv.org/abs/1803.11485)。你可以在这个[文档](https://marllib.readthedocs.io/en/latest/algorithm/jointQ_family.html#joint-q-learning-family)中找到对这三种方法的详细描述。

在IQL中每个智能体独立进行Q-Learning，把其他智能体视为环境的一部分，由于智能体独立更新决策，这种方法容易在训练中遭受非平稳(non-stationary)问题。

VDN在IQL的基础上引入价值分解概念，将全局$Q_{tot}(s,\mathbf{a})$价值函数函数分解为每个智能体单独的价值函数之和$\sum_{i}Q_i(o_i,a_i)$，这种方式有几个好处，一是通过全局价值函数缓解非稳态问题，完成了智能体之间的信度分配（credit assignment），同时不会使得网络随着智能体数目提升而产生指数爆炸问题；二是每个智能体仅仅需要访问自己的价值函数就可以完成决策，这是因为每个智能体取局部价值函数最大$\argmax_{a_i} Q_i(o_i,a_i)$的同时全局价值函数也达到了最大$\argmax_{\mathbf{a}}Q(s,\mathbf{a})$。

QMIX则扩展了VDN，通过引入一个可学习的混合网络以更灵活的方式将个体价值$Q_i$组合成全局价值$Q_{tot}$，这种方式能提升全局价值函数的表达能力，需要注意的是，混合网络需要满足$\frac{\partial Q_{tot}}{\partial Q_i}\geq0$，这样每个智能体仍然仅需访问自己的价值函数就可以完成决策。

请完成：

1. 填补`iql.py`中`IQL`类的`train`函数。
2. 填补`vdn.py`中`VDN`类的`train`函数。
3. 填补`qmix.py`中`QMIX`类的`train`函数。
4. 使用这三种算法在环境中训练智能体，将得到的学习曲线放在一张图中展现结果，横坐标为环境步数，纵坐标为策略的测试性能。（请自行编写绘制学习曲线代码）


### 代码描述

代码文件夹code由`main.py`, `iql.py`, `vdn.py`, `qmix.py`, `simple_spred.py`, `utils`和`config`组成，在开始之前，你需要先使用`bash install.sh`创建`conda`环境。

`main.py`：包含了代码的主要结构，包括算法参数设置、环境初始化、与环境交互并保存样本到回放池中、测试策略性能等等，**你可以使用`python code/main.py --policy="iql" --seed=2025`来运行IQL算法**。

`iql.py`: 包含了待填充的IQL算法，**请填补其中`IQL`类的`train`函数完成算法**。

`vdn.py`: 包含了待填充的VDN算法，**请填补其中`VDN`类的`train`函数完成算法**。

`qmix.py`: 包含了待填充的QMIX算法，**请填补其中`QMIX`类的`train`函数完成算法**。注意，我们已经提前为你写好了Mixer网络，你可以通过调用`self.mixer(agent_qs, state)`来将智能体单独的Q值混合为联合Q。

`episode_runner.py`: 包含了与环境交互产生数据的代码。

`simple_spread.py`: 包含了包装`MPE-SimpleSpread`环境的代码。

`config`: 该文件夹中包含了算法的超参数配置，你可以根据实验需求自行调整。

`utils`: 其中包含了三个文件，`algo_utils.py`包含经验回放池等类的功能实现，你可以不必阅读，因为我们已经在train函数中罗列出了所有你会用到的量，以及它们的`shape`。`log_utils.py`包含实验日志类的功能实现，当你成功运行后，它会在终端打印算法运行信息，并将一些实验指标记录到tensorboard文件中。`timehelper.py`包含算法运行时间的估算。

运行后，你可以会看到一个创建的`result`文件夹，你可以使用`tensorboard --logdir=results/...`以监测实验指标。

### Tips

1. `train`函数中的`mask`量包含需要被掩码的信息，`mask`的`shape`为`(batch_size, episode_length, 1)`，你可以认为其代表`batch_size*episode_length`个样本是否有效，在计算出`loss`后，你需要考虑对其`shape`进行调整，并将其与`loss`相乘以得到最后实际的`loss`。
2. `reward`量被使用`RunningMeanStd`算法进行了一定的标准化，这是因为该环境的奖励都是负的，且变化范围较大（从-10到0都有可能），将其标准化后方便控制损失函数量级，稳定训练。

## 思考题（选做）

在IQL，VDN和QMIX这三个方法中，当算法收敛后，每个智能体的价值函数$Q_i$是否为其真实价值函数？为什么？

## 提交方式

完成的作业请在课程页面的上传文件接口处上传提交。上传的格式为一份压缩文件，命名为'学号\_姓名'的格式，例如'MG20370001\_张三.zip'。文件中需包含原始code文件夹中补充完善的所有文件，以及性能对比图'performance.png'和实验报告'Document.pdf' ，注意，请不要将实验保存的数据`result`放入提交的文件夹中，实验报告至少需要包含：

1. 你如何实现IQL、VDN和QMIX。
2. 对实验结果的分析。
3. 思考题（选做）

文档模板参见'Document3.tex'。 
