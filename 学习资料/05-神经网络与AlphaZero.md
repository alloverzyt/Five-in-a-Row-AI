# 05 神经网络与 AlphaZero

> 目标：用神经网络替代手工估值函数，并通过自对弈让网络越来越强。
> 这部分是"加分项"，但也是课程里最前沿、最值得写进报告的部分。

---

## 1. 为什么神经网络能帮上下棋

传统方法的两个痛点：

1. **估值函数靠人设计**：棋型表、权重全靠调参，写得好不好全凭经验。
2. **策略靠搜索发现**：浅层搜索时，AI 没有"棋感"，会走废棋。

神经网络同时解决这两点：

| 网络输出 | 作用 | 替代传统方法中的 |
| --- | --- | --- |
| 策略 `p(s, a)` | 每个着法的先验概率（直觉） | 着法排序 / 候选裁剪 |
| 价值 `v(s)` | 当前局面的胜率估计（判断） | 估值函数 |

AlphaZero 的核心循环：

```
自我对弈（用 MCTS 产生着法）→ 得到 (局面, 搜索策略 π, 最终胜负 z)
        ↑                                      ↓
   更新网络权重  ←——————  训练网络拟合 π 和 z
```

**关键点**：搜索产生的高质量数据反过来训练网络，网络又让下一次搜索更强。这是"搜索"与"直觉"的闭环。

---

## 2. 把棋盘变成张量

CNN 要求固定形状的输入。五子棋天然适合：`C × 15 × 15`。

推荐的 4 个通道（plane）：

| 通道 | 内容 | 说明 |
| --- | --- | --- |
| 0 | 己方棋子位置（0/1） | 当前行棋方 |
| 1 | 对方棋子位置（0/1） | |
| 2 | 上一手位置（one-hot） | 帮助网络关注局部战场 |
| 3 | 当前行棋方（全 0 或全 1） | 让网络知道轮到谁 |

```python
import numpy as np

def encode(board, to_move):
    B = 15
    x = np.zeros((4, B, B), dtype=np.float32)
    for r in range(B):
        for c in range(B):
            v = board.get(r, c)
            if v == to_move:
                x[0, r, c] = 1
            elif v != 0:
                x[1, r, c] = 1
    if board.last_move:
        r, c = board.last_move
        x[2, r, c] = 1
    if to_move == 2:
        x[3, :, :] = 1
    return x
```

**注意视角**：网络永远以"当前行棋方"为第一视角。这样网络学到的模式与颜色无关，泛化更好，也天然支持黑白对称。

---

## 3. 网络结构：策略-价值双头网络

```mermaid
flowchart LR
    In[输入 4×15×15] --> Stem[卷积 3×3 + BN + ReLU]
    Stem --> Res[4~10 个残差块]
    Res --> PH[策略头 1×1 卷积]
    PH --> P[225 个 logits]
    Res --> VH[价值头 1×1 卷积]
    VH --> V[tanh → -1~1]
```

- **残差块**：让网络可以堆深而不退化（借鉴 ResNet）。
- **策略头**：输出 225 维 logits，softmax 后即"先验概率"。
- **价值头**：输出 `tanh` 后的标量，`+1` 表示当前行棋方必胜，`-1` 表示必败。

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv1 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(ch)
        self.conv2 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(ch)

    def forward(self, x):
        y = F.relu(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        return F.relu(x + y)


class PolicyValueNet(nn.Module):
    def __init__(self, board_size=15, in_ch=4, ch=64, blocks=4):
        super().__init__()
        self.n = board_size
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(ch),
            nn.ReLU(inplace=True),
        )
        self.tower = nn.Sequential(*[ResBlock(ch) for _ in range(blocks)])

        # 策略头
        self.p_conv = nn.Conv2d(ch, 2, 1, bias=False)
        self.p_bn = nn.BatchNorm2d(2)
        self.p_fc = nn.Linear(2 * board_size * board_size, board_size * board_size)

        # 价值头
        self.v_conv = nn.Conv2d(ch, 1, 1, bias=False)
        self.v_bn = nn.BatchNorm2d(1)
        self.v_fc1 = nn.Linear(board_size * board_size, 64)
        self.v_fc2 = nn.Linear(64, 1)

    def forward(self, x):
        h = self.tower(self.stem(x))

        p = F.relu(self.p_bn(self.p_conv(h))).flatten(1)
        p = self.p_fc(p)                       # logits，需配合合法着法 mask

        v = F.relu(self.v_bn(self.v_conv(h))).flatten(1)
        v = torch.tanh(self.v_fc2(F.relu(self.v_fc1(v))))
        return p, v.squeeze(-1)
```

**规模建议**（课程算力有限时）：

| 棋盘 | 通道 | 残差块 | 参数量（约） | 训练难度 |
| --- | ---: | ---: | ---: | --- |
| 6×6（仍按五连，棋局短） | 32 | 2 | 10 万 | 可在 CPU 上跑通 |
| 9×9 | 64 | 4 | 100 万 | 需要 GPU |
| 15×15 | 64~128 | 4~10 | 100 万~500 万 | 需要较多算力 |

> **强烈建议先在 8×8 或 9×9 上验证算法正确性**（能学会挡四、成五），再迁到 15×15。直接上 15×15 往往练很久仍然很弱。

---

## 4. PUCT：让 MCTS 用上网络

AlphaZero 的搜索仍是 MCTS 四步，但两处替换：

1. **选择**用 PUCT 而不是 UCT：

```
选择值(s, a) = Q(s, a) + c_puct × P(s, a) × √(Σ_b N(s, b)) / (1 + N(s, a))
```

- `P(s, a)`：网络给出的先验概率（"棋感"）。
- `Q(s, a)`：MCTS 统计出的平均价值。
- 分子 `√ΣN` 随着父节点访问增多而增大，分母压制被访问过多的着法。

2. **模拟**不再随机下到终局，而是**叶子节点直接用价值网络输出 `v`**（省掉 rollout）。

### 4.1 根节点加噪声（保证探索）

自对弈时，在根节点的先验上加 Dirichlet 噪声：

```python
noise = np.random.dirichlet([0.3] * len(moves))
priors = (1 - eps) * priors + eps * noise      # eps ≈ 0.25
```

否则网络容易一直走同一种开局，数据多样性不足。

### 4.2 温度控制

MCTS 访问次数 `N` 转成策略目标：

```
π(a) ∝ N(a)^(1/T)
```

- 开局 `T = 1`（随机性强，探索多）。
- 中后盘 `T → 0`（取访问最多的着法）。

---

## 5. 训练循环

### 5.1 自对弈产生数据

```python
def self_play_game(net, mcts_sims=400, temp_moves=10):
    board = Board()
    records = []          # [(state_tensor, pi_vector, player)]

    while not board.is_over():
        pi = run_mcts(board, net, simulations=mcts_sims, dirichlet=True)
        records.append((encode(board, board.to_move), pi, board.to_move))

        move = np.random.choice(len(pi), p=pi) if board.move_count < temp_moves \
               else int(np.argmax(pi))
        board.play(*divmod(move, 15))       # move 是一维下标，转成 (r, c)

    winner = board.winner
    data = []
    for state, pi, player in records:
        z = 0.0 if winner is None else (1.0 if winner == player else -1.0)
        data.append((state, pi, z))      # z 从"该局面行棋方"视角
    return data
```

**关键**：价值目标 `z` 必须从**该局面行棋方**的视角定义。如果记录时视角混乱，训练必然不收敛。

### 5.2 损失函数

```
L = (z - v)² - πᵀ log p + λ‖θ‖²
    └──┬──┘   └───┬───┘
    价值误差    策略交叉熵
```

```python
def alpha_zero_loss(logits, value, target_pi, target_z):
    logp = F.log_softmax(logits, dim=1)
    policy_loss = -(target_pi * logp).sum(dim=1).mean()
    value_loss = F.mse_loss(value, target_z)
    return policy_loss + value_loss
```

### 5.3 完整流程

```
初始化网络 θ
重复 N 轮：
    1. 用当前网络自对弈 M 局，收集 (s, π, z) 存入回放池
    2. 从回放池采样 mini-batch，最小化 L，更新 θ
    3. 用新网络与"最佳网络"对弈 100 局
       胜率 > 55% → 新网络成为最佳网络并保存
```

### 5.4 数据增强：8 种对称变换

五子棋棋盘具有正方形对称性。每个样本可以生成 8 个等价样本（4 次旋转 × 2 次镜像），数据量直接 ×8：

```python
def augment(state, pi, z):
    """state: (C,15,15); pi: (225,) 需要同步变换。"""
    out = []
    s, p = state, pi.reshape(15, 15)
    for k in range(4):                      # 4 次旋转
        state_k = np.rot90(s, k, axes=(1, 2))
        pi_k = np.rot90(p, k)
        out.append((state_k, pi_k.flatten(), z))
        out.append((np.flip(state_k, axis=2), np.flip(pi_k, axis=1).flatten(), z))
    return out
```

> 注意：如果做了镜像/旋转，**策略标签必须同步变换**，否则标签就错了。这是最常见的实现 bug。

---

## 6. 落地策略：三条可行路线

### 路线 A：AlphaZero 简化版（最有课程价值）

- 小棋盘（8×8 / 9×9）+ 小网络（32~64 通道，2~4 残差块）。
- 每步 MCTS 200~800 次模拟。
- 训练到能明显看到"从乱下到会堵四、会做活三"的进步曲线。
- 报告里放：loss 曲线、对随机/贪心 AI 的胜率曲线、训练前后棋谱对比。

### 路线 B：神经网络当估值函数（性价比最高）

不做自对弈，直接用监督学习：

1. 用你的 Alpha-Beta AI 自对弈生成几十万局面，标注"最终胜负"或"搜索分值"。
2. 训练价值网络（甚至可以同时训练策略网络）。
3. 把网络接入 Alpha-Beta 作为叶子估值，或用网络做着法排序。

效果通常立竿见影，且训练量远小于 AlphaZero。

### 路线 C：NNUE（工程向）

NNUE（Efficiently Updatable Neural Network）是"增量可更新"的小型网络，专为棋类引擎设计：落子只更新少量输入特征，评估速度极快。开源五子棋引擎 **Rapfi** 就同时使用传统评估与 NNUE 混合评估，是很好的参考实现。

---

## 7. 常见坑

| 坑 | 表现 | 原因/对策 |
| --- | --- | --- |
| 价值标签视角错 | loss 不降，AI 自杀 | `z` 必须相对"该局面行棋方" |
| 策略标签未变换 | 数据增强后 AI 变弱 | 旋转/镜像时 π 必须同步变换 |
| 未屏蔽非法着法 | AI 下在已有棋子处 | softmax 前把非法位置 logits 设为 `-inf` |
| 只训练不评估 | 自我感觉良好 | 每轮与旧模型对弈，胜率 >55% 才替换 |
| 学习率过大 | loss 震荡 | Adam，`lr=1e-3` 起，后期衰减 |
| 数据太少 | 过拟合少量开局 | 回放池要足够大，加入 Dirichlet 噪声 |
| 直接上 15×15 | 训练很久仍很弱 | 先小棋盘验证，再迁移（可用小棋盘权重初始化） |
| 与搜索脱节 | 网络很强但搜索很慢 | 网络前向要在 GPU 上批量化，MCTS 里避免逐个样本推理 |

---

## 8. 延伸阅读

### 论文（按难度排序）

- AlphaZero Gomoku（arXiv 2309.01294，把 AlphaZero 用到五子棋，含网络结构与训练细节）：
  <https://arxiv.org/pdf/2309.01294.pdf>
- AlphaGomoku: An AlphaGo-based Gomoku AI using Curriculum Learning（arXiv 1809.10595，课程学习思路）：
  <https://arxiv.org/pdf/1809.10595>
- Reinforcement Learning for Gomoku（UCLA 课程报告，9×9 棋盘、AlphaGo Zero 复现）：
  <https://www.physics.ucla.edu/~kevinchen/coding/gomoku.pdf>
- AlphaGomoku: Applying Alpha Zero to the Game of Gomoku：
  <https://mwshumway.github.io/data/alphagomoku.pdf>
- Mastering Chess and Shogi by Self-Play with a General Reinforcement Learning Algorithm（AlphaZero 原始论文）：
  <https://arxiv.org/pdf/1712.01815>
- AlphaGo Zero: Starting from scratch（DeepMind 官方博客，通俗版）：
  <https://deepmind.com/discover/blog/alphago-zero-starting-from-scratch/>

### 教程与视频

- PyTorch 60 分钟入门（张量、自动求导、训练循环）：
  <https://pytorch.org/tutorials/beginner/deep_learning_60min_blitz.html>
- 3Blue1Brown 神经网络系列（可视化理解反向传播）：
  <https://www.3blue1brown.com/topics/neural-networks>
- 从零开始构建 AlphaGo – Eric Jang（B 站，MCTS + 网络的工程视角）：
  <https://www.bilibili.com/video/BV19qLA6BEHx/>
- 机器下棋的历史与启示——从"深蓝"到 AlphaZero（中文综述，适合写报告背景）：
  <https://castjournals.cast.org.cn/joweb/kjdb/CN/PDF/10.3981/j.issn.1000-7857.2019.19.012>

### 参考实现

- Rapfi（Gomocup 冠军引擎，C++，含传统评估 + NNUE 混合方案）：
  <https://github.com/dhbloo/rapfi>

上一章：[04-MCTS蒙特卡洛树搜索](04-MCTS蒙特卡洛树搜索.md)
下一章：[06-学习路线与资源清单](06-学习路线与资源清单.md)
