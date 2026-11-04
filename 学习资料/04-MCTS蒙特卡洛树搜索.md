# 04 MCTS 蒙特卡洛树搜索

> 目标：不依赖精确估值函数，靠**大量随机模拟**统计"哪一步赢得多"，把算力集中在最有希望的分支上。
> 课程重点之一，也是 AlphaGo/AlphaZero 的搜索骨架。

---

## 1. 直觉：从"穷举"到"抽样"

Minimax 要遍历所有分支，靠估值函数判断叶子；MCTS 换了个思路：

1. 随便按某种策略把棋下完，看谁赢（一次**模拟**）。
2. 重复几万次，统计每个着法的胜率。
3. 把模拟次数**多分配给看起来有希望的分支**。

它不需要设计棋型分值表，只需要一个"能下到终局"的模拟器。代价是需要大量采样，且结果有方差。

**核心矛盾：探索（exploration）vs 利用（exploitation）**

- 只利用：一直下当前胜率最高的着法，可能错过被低估的好棋。
- 只探索：每个着法平均分配次数，等于没学。
- UCT 公式就是这两者的平衡器。

---

## 2. 四个步骤

每轮迭代重复：**选择 → 扩展 → 模拟 → 回传**。

```mermaid
flowchart LR
    S[选择 Selection<br/>按 UCT 从根走到叶子] --> E[扩展 Expansion<br/>给叶子加一个新子节点]
    E --> R[模拟 Rollout<br/>随机/启发式下到终局]
    R --> B[回传 Backpropagation<br/>胜败沿路径更新]
    B --> S
```

### 2.1 选择（Selection）

从根节点开始，每层选择 UCT 值最大的子节点，直到到达"还有未尝试着法"的节点或终局。

### 2.2 扩展（Expansion）

从该节点的未尝试着法中取一个，创建新子节点。

### 2.3 模拟（Rollout / Simulation）

从新节点开始，双方按**默认策略**（通常是随机，或简单启发式）轮流下棋，直到分出胜负或达到步数上限。

### 2.4 回传（Backpropagation）

把模拟结果沿路径向上更新：每个节点的访问次数 `N += 1`，胜利次数 `W += 结果`。

---

## 3. UCT 公式

```
UCT(child) = W/N + c × √( ln(N_parent) / N )
             └──┬──┘   └────────┬────────┘
              利用项            探索项
```

| 符号 | 含义 |
| --- | --- |
| `W/N` | 该子节点的平均胜率（利用） |
| `N` | 该子节点被访问次数 |
| `N_parent` | 父节点访问次数 |
| `c` | 探索常数，理论值 `√2 ≈ 1.414`，实践中常调 0.5~2 |

**直觉**：

- 访问次数少 → 探索项大 → 鼓励尝试（"没试过的都值得看看"）。
- 平均胜率高 → 利用项大 → 继续深挖。
- 随着 `N` 增大，探索项衰减，逐渐收敛到最优分支。

> UCT = Upper Confidence Bound applied to Trees，来自多臂老虎机（bandit）的 UCB1 算法。它保证（在无限采样下）收敛到最优着法。

---

## 4. 代码骨架

```python
import math, random

C = 1.414


class Node:
    __slots__ = ("move", "parent", "children", "untried", "wins", "visits", "player")

    def __init__(self, move, parent, untried, player):
        self.move = move            # 从父节点走到这里的着法
        self.parent = parent
        self.children = []
        self.untried = untried      # 尚未扩展的着法列表
        self.wins = 0.0             # 从 player 视角累计的胜利
        self.visits = 0
        self.player = player        # 走完 move 后轮到谁执子（= 走到此节点的行棋方）

    def uct(self, c=C):
        if self.visits == 0:
            return float("inf")     # 未访问的节点优先扩展
        exploit = self.wins / self.visits
        explore = c * math.sqrt(math.log(self.parent.visits) / self.visits)
        return exploit + explore

    def best_child(self, c=C):
        return max(self.children, key=lambda ch: ch.uct(c))

    def best_move(self):
        # 最终选访问次数最多的着法（比选胜率更稳）
        return max(self.children, key=lambda ch: ch.visits).move


def mcts(board, color, iterations=5000):
    root = Node(move=None, parent=None,
                untried=board.candidate_moves(), player=color)

    for _ in range(iterations):
        node = root

        # 1. 选择（注意：要把路径上的着法真正落到棋盘上）
        while not node.untried and node.children:
            node = node.best_child()
            board.play(node.move)

        # 2. 扩展
        if node.untried and not board.is_over():
            move = node.untried.pop()
            board.play(move)
            child = Node(move=move, parent=node,
                         untried=board.candidate_moves(),
                         player=3 - node.player)
            node.children.append(child)
            node = child

        # 3. 模拟
        winner = rollout(board, node.player)

        # 4. 回传
        while node is not None:
            node.visits += 1
            if winner is None:
                node.wins += 0.5
            elif winner == node.player:
                node.wins += 1.0
            node = node.parent

        # 撤销本轮所有落子，回到根局面
        board.undo_all()

    return root.best_move()
```

### 4.1 模拟策略

```python
def rollout(board, player, max_steps=80):
    """从当前局面随机/启发式下到终局，返回胜者（None 表示和棋/步数上限）。"""
    for _ in range(max_steps):
        if board.is_full():
            return None
        moves = board.candidate_moves()
        if not moves:
            return None
        move = random.choice(moves)     # 基线：纯随机
        board.play(move)
        if board.check_win(*move, player):
            return player
        player = 3 - player
    return None                         # 步数上限：视作和棋
```

> 注意：落子后必须记录并最终撤销。实现时更推荐**复制局面**（`board.copy()`）而不是共享棋盘，避免撤销逻辑出错。MCTS 每轮模拟的棋盘互相独立，复制成本可接受。

### 4.2 为什么最终选"访问次数最多"而不是"胜率最高"

访问次数最多的分支是被 UCT 反复验证过的分支，方差更小。
若选"胜率最高"，可能选中一个只被访问 3 次、恰好全胜的着法——典型的采样噪声。

---

## 5. MCTS 在五子棋上的现实问题

### 5.1 随机模拟极难赢

五子棋是**强战术**游戏：随机落子几乎不可能凑出五连。纯随机 rollout 的胜负信号很稀疏，导致：

- 大量模拟返回"步数上限→和棋"，胜率趋近 0.5，无法区分好坏。
- 需要几十万次模拟才能稍微靠谱，实时对局等不起。

### 5.2 改进方向

| 改进 | 做法 | 效果 |
| --- | --- | --- |
| 启发式 rollout | 只从已有棋子邻域选点；优先堵对方四、成自己的五 | 胜负信号立刻变强 |
| 截断 rollout + 估值 | 模拟 K 步后用估值函数打分（不再是 0/1） | 显著降低方差 |
| RAVE / AMAF | 用"着法在全树中的平均表现"加速早期评价 | 收敛更快 |
| 先验策略（PUCT） | 用神经网络/启发式给每个着法一个先验概率 `P` | AlphaZero 的核心 |
| 求解器（solver） | 发现必胜/必败分支时直接标记，不再模拟 | 战术局面下很强 |

### 5.3 PUCT（AlphaZero 版本）

```
选择值 = Q(s,a) + c_puct × P(s,a) × √(Σ_b N(s,b)) / (1 + N(s,a))
```

用神经网络的策略输出 `P(s,a)` 替代"均匀先验"，用价值网络替代 rollout，详见 [05 章](05-神经网络与AlphaZero.md)。

### 5.4 分支控制

五子棋候选点可达几十个，MCTS 宽度压力大。常用做法：

- 只扩展"邻域 + 威胁点"。
- 每层只保留 Top-K 候选（K=16~32）。
- 用启发式估值给候选排序，作为扩展顺序。

---

## 6. MCTS vs Alpha-Beta

| 维度 | Alpha-Beta | MCTS |
| --- | --- | --- |
| 依赖 | 精确估值函数 | 模拟器 + 采样 |
| 结果 | 确定性（同局面同结果） | 随机性（需固定种子） |
| 时间控制 | 迭代加深，随时中断 | 天然 anytime，迭代次数可配 |
| 战术精度 | 高（能算清杀棋） | 低（除非加 solver / 深度 rollout） |
| 战略直觉 | 取决于估值表 | 大量采样后可自动发现 |
| 五子棋表现 | **强**（主流引擎方案） | 中等（需大量改进） |
| 实现难度 | 中 | 中（但调参多） |
| 课程价值 | 核心 | 对比实验的核心 |

**结论**：本项目以 Alpha-Beta 为主力，MCTS 作为对照实现。实验报告里最有价值的结论往往是："在相同时间预算下，Alpha-Beta + 估值在五子棋上显著优于朴素 MCTS，原因是……"

---

## 7. 调参清单

| 参数 | 建议 | 说明 |
| --- | --- | --- |
| 迭代次数 | 1000~20000 | 由时间预算决定，改为"按时间循环"更实用 |
| 探索常数 `c` | 0.5~2.0 | 太小易早熟，太大像随机 |
| rollout 深度上限 | 30~100 | 太长浪费时间，太短信号不足 |
| 候选点数量 K | 16~32 | 控制宽度 |
| 随机种子 | 固定 | 保证实验可复现 |

**调试技巧**：打印根节点每个子节点的 `(visits, winrate)`，如果访问分布几乎均匀，说明 `c` 太大或 rollout 没信号；如果全部集中在第一步，说明 `c` 太小。

---

## 8. 延伸阅读

- 蒙特卡洛树搜索（MCTS）简介（中科大课件，四步与 UCB 公式）：
  <http://staff.ustc.edu.cn/~jianmin/lecture/ai2025/MCTS.pdf>
- 蒙特卡洛树搜索·智源社区 AI 知识树（四步循环 + UCT 解释）：
  <https://hub.baai.ac.cn/knowledge-tree/f161df38-96c1-48fc-bb22-d57ae5144524>
- MIT OpenCourseWare：Monte Carlo Tree Search（视频课，含 AlphaGo 讨论）：
  <https://ocw.mit.edu/courses/16-412j-cognitive-robotics-spring-2016/resources/advanced-lecture-4-monte-carlo-tree-search/>
- 从零开始构建 AlphaGo – Eric Jang（B 站搬运，MCTS 作为"策略改进算子"的讲解）：
  <https://www.bilibili.com/video/BV19qLA6BEHx/>
- 跟我学 AI：计算机是如何学会下棋的（五）AlphaGo 如何下棋（B 站专栏）：
  <https://m.bilibili.com/opus/640421203499024390>
- Monte Carlo Tree Search（Wikipedia，含 UCT、RAVE 等变体）：
  <https://en.wikipedia.org/wiki/Monte_Carlo_tree_search>
- Monte Carlo Tree Search（Stanford CME 323 报告，UCT 公式推导）：
  <https://stanford.edu/~rezab/classes/cme323/S15/projects/montecarlo_search_tree_report.pdf>

上一章：[03-博弈树与Minimax-AlphaBeta](03-博弈树与Minimax-AlphaBeta.md)
下一章：[05-神经网络与AlphaZero](05-神经网络与AlphaZero.md)
