# 03 博弈树、Minimax 与 Alpha-Beta 剪枝

> 目标：把"我走一步、对手走一步"展开成一棵树，在树上选出让最坏情况也最好的着法。
> 这是本项目传统 AI 的核心，也是课程重点。

---

## 1. 博弈树（Game Tree）

### 1.1 三个前提

算法成立依赖博弈满足：

1. **双人**、**零和**（我赢 = 你输，没有平局以外的中间态）。
2. **完全信息**（双方都能看到整个棋盘）。
3. **确定性**（没有随机因素，落子结果确定）。

五子棋完全满足，所以 Minimax / Alpha-Beta 适用。

### 1.2 树的形状

- **节点**：一个棋盘局面 `s`。
- **边**：一步合法着法 `a`，从 `s` 到 `s' = result(s, a)`。
- **层**：根为当前行棋方（MAX），子节点是对手（MIN），交替。
- **叶子**：终局，或达到搜索深度。

```
                根（MAX：我方）
        /            |            \
     着法 a1        a2            a3
      /   \        /   \         /   \
   MIN   MIN    MIN   MIN     MIN   MIN      ← 对手回应
   / \   / \    / \   / \     / \   / \
  ...  ...                                 ← 估值函数打分
```

**规模估计**：候选点 40 个、深度 6，节点数约 `40^6 ≈ 4×10^9`。
必须靠"减分支"（候选裁剪）+ "剪枝"（Alpha-Beta）才能落地。

---

## 2. Minimax：让最坏情况最好

### 2.1 定义

```
V(s) = 终局: 胜负值（+∞ / -∞ / 0）
     = MAX 层: max_{a} V(result(s, a))
     = MIN 层: min_{a} V(result(s, a))
     = 深度到限: evaluate(s)
```

含义：我选对自己最有利的；对手也会选对**我**最不利的。这就是"最坏情况下的最优"。

### 2.2 原始实现

```python
INF = float("inf")

def minimax(state, depth, maximizing):
    if depth == 0 or state.is_terminal():
        return state.evaluate()          # 从 MAX 方视角

    if maximizing:
        best = -INF
        for move in state.candidate_moves():
            state.play(move)
            best = max(best, minimax(state, depth - 1, False))
            state.undo()
        return best
    else:
        best = INF
        for move in state.candidate_moves():
            state.play(move)
            best = min(best, minimax(state, depth - 1, True))
            state.undo()
        return best
```

根节点需要单独记录"哪个着法取到了最优值"，否则只知道分值不知道下哪。

### 2.3 Negamax：更简洁的等价形式

利用零和性质 `V_min(s) = -V_max(s)`，把 MAX/MIN 合并：

```python
def negamax(state, depth, color):
    if depth == 0 or state.is_terminal():
        return color * state.evaluate()   # color = +1 / -1

    best = -INF
    for move in state.candidate_moves():
        state.play(move)
        val = -negamax(state, depth - 1, -color)
        state.undo()
        best = max(best, val)
    return best
```

代码量减半，且更容易加剪枝。**推荐用 Negamax**。

---

## 3. Alpha-Beta 剪枝

### 3.1 为什么能剪

搜索是深度优先的。如果已经确定"某个分支不可能比已找到的结果更好"，就不必再看它剩下的子节点。

两个边界：

- `alpha`：MAX 方**已经能保证**的下界（"我至少能拿这么多"）。
- `beta`：MIN 方**能保证**的上界（"对手最多让我拿这么多"）。

**剪枝条件**：`alpha >= beta` → 当前节点剩余的兄弟分支全部剪掉。

### 3.2 直观例子

```
        MAX
       /   \
   MIN(3)  MIN(?)
   / \      / \
  3   5    2   ?
```

左边 MIN 已确认值为 3（MAX 至少能拿 3）。右边 MIN 第一个孩子是 2，说明右边 MIN 的值 ≤ 2，对 MAX 而言不如 3，剩下的 `?` 不用看。

这就是"**对手不会配合你**"带来的剪枝。

### 3.3 代码（Negamax 版）

```python
INF = float("inf")

def alphabeta(state, depth, alpha, beta, color):
    """返回从 color 视角的估值。color = +1 表示当前行棋方是"我"。"""
    if state.is_terminal():
        return color * state.terminal_score()
    if depth == 0:
        return color * state.evaluate()

    moves = state.candidate_moves()
    moves = order_moves(state, moves)          # 关键：着法排序

    best = -INF
    for move in moves:
        state.play(move)
        val = -alphabeta(state, depth - 1, -beta, -alpha, -color)
        state.undo()

        if val > best:
            best = val
        if best > alpha:
            alpha = best
        if alpha >= beta:                      # 剪枝
            break
    return best
```

根节点调用：`alphabeta(board, depth, -INF, +INF, +1)`，并单独记录 argmax 的着法。

### 3.4 复杂度

| 情况 | 节点数 | 说明 |
| --- | --- | --- |
| 无剪枝 | `b^d` | 同 Minimax |
| 完美排序 | `b^(d/2)` | 等效深度翻倍 |
| 随机排序 | 约 `b^(3d/4)` | 实际介于两者之间 |

其中 `b` 为分支因子、`d` 为深度。**这就是为什么着法排序至关重要**：同样 1 秒，排序好的能多搜 2~3 层。

### 3.5 剪枝率指标（报告里很好用）

```
剪枝率 = 1 - 实际访问节点数 / 理论节点数(b^d)
```

或者用"相同深度下，加剪枝前后访问节点数之比"来展示效果。

---

## 4. 工程优化清单（按性价比排序）

### 4.1 候选着法裁剪（收益最大）

只搜已有棋子 2 格内的点（见 01 章）。分支因子从 225 降到 30~50。

### 4.2 着法排序（收益第二大）

好棋先搜，剪枝才多。排序依据：

1. **必胜/必堵着法最优先**（成五点、堵对方成五点）。
2. 落子后的**估值增量**降序（用增量估值，避免重复算全盘）。
3. **历史启发**：某个点在过去搜索中经常引发剪枝，就优先试。
4. **杀手着法**：同一层产生过剪枝的着法优先。
5. 置换表中记录的最佳着法优先（`TT move`）。

```python
def order_moves(state, moves):
    scored = []
    for mv in moves:
        state.play(mv)
        s = state.evaluate_fast()     # 增量估值
        state.undo()
        scored.append((s, mv))
    scored.sort(reverse=True)
    return [mv for _, mv in scored]
```

### 4.3 迭代加深（Iterative Deepening）

从深度 1 开始逐层加深，直到时间用完：

```python
def search_iterative(board, time_limit):
    best_move = None
    for depth in range(1, MAX_DEPTH + 1):
        if time_left() < estimate_cost(depth):
            break
        best_move = search_root(board, depth)   # 用上一层的最优着法做排序先验
    return best_move
```

好处：

- **随时可中断**，保证不超时。
- 浅层结果可以给深层做**着法排序**，提高剪枝率。
- 本质是"用时间换深度"的自适应策略。

### 4.4 置换表（Transposition Table）

不同着法顺序可能到达同一局面，重复搜索是浪费。用 Zobrist 哈希做缓存：

```python
class TTEntry:
    __slots__ = ("depth", "score", "flag", "best_move")
    # flag: EXACT / LOWER(>=alpha) / UPPER(<=beta)

def alphabeta_tt(state, depth, alpha, beta, color):
    key = state.zobrist_key()
    entry = TT.get(key)
    if entry and entry.depth >= depth:
        if entry.flag == EXACT:
            return entry.score
        if entry.flag == LOWER:
            alpha = max(alpha, entry.score)
        elif entry.flag == UPPER:
            beta = min(beta, entry.score)
        if alpha >= beta:
            return entry.score
    ...
```

注意：**分值要与搜索深度/路径相关**（"mate distance"问题），存表时最好保存"距终局步数"，否则会出现"延迟获胜"的 bug。

### 4.5 其他

- **空着裁剪（null move）**：五子棋中慎用（威胁密度高，容易误剪）。
- **无效着法裁剪（futility pruning）**：浅层判断"这步怎么走都好不了"时直接跳过。
- **静态搜索（quiescence）**：在深度边界继续展开"冲四/成五"等强制着法，缓解地平线效应。五子棋里可用"只展开四类威胁着法"的简化版。
- **并行搜索**：根节点各着法并行（多进程），实现简单、收益直接。

---

## 5. 深度与时间控制

```python
import time

class TimeUp(Exception):
    pass

def alphabeta_timed(state, depth, alpha, beta, color, deadline):
    if time.time() > deadline:
        raise TimeUp
    ...
```

在根节点捕获 `TimeUp`，返回上一层已完成的最优着法。**永远不要在没有时间控制的情况下跑深度 ≥ 6 的搜索**，否则答辩演示时可能卡死。

经验值（Python，15×15，候选点裁剪后）：

| 深度 | 单步耗时（量级） | 强度 |
| --- | --- | --- |
| 2 | 毫秒级 | 很弱，只会堵四 |
| 4 | 0.1~0.5 s | 业余入门 |
| 6 | 数秒（需优化） | 能赢多数同学 |
| 8 | 需置换表 + 增量估值 | 较强 |

如果 Python 太慢，优先做增量估值与候选裁剪，再考虑换语言。

---

## 6. 正确性验证方法

1. **对照测试**：深度 3 时，Alpha-Beta 的结果必须与无剪枝 Minimax **完全一致**（分值相同、最优着法相同）。这是发现剪枝 bug 的最有效手段。
2. **对称性测试**：把棋盘左右翻转，最优着法的分值应相同（可能存在多个等价最优着法）。
3. **必胜局面测试**：构造"我方有活四"的局面，深度 2 必须选出成五点。
4. **必堵局面测试**：构造"对方有冲四"的局面，深度 2 必须堵。
5. **节点计数**：分别统计剪枝前后节点数，确认剪枝真的生效（不是写错了条件导致全剪）。

常见错误：

- 剪枝条件写成 `alpha > beta`（应该是 `>=`，在整数估值下几乎等价，但边界情形会多搜）。
- Negamax 中忘了取负：`val = -alphabeta(...)`。
- 传参顺序错：子节点应传 `(-beta, -alpha)`。
- `play/undo` 不成对，导致棋盘状态污染（表现为"AI 下在已有棋子的位置"）。
- 置换表没考虑深度，返回了浅层结果。

---

## 7. 延伸阅读

- AI 基础课第 6 课｜有对手时：博弈树 + Minimax（B 站视频，直观讲解回传过程）：
  <https://www.bilibili.com/video/BV1dhMZ61EW2/>
- Minimax with Alpha-Beta Pruning 剪枝例题步骤详解（B 站视频，手算剪枝过程）：
  <https://www.bilibili.com/video/BV11QdmBEEzV/>
- 五子棋 AI 优化：α-β 剪枝（掘金，讲清剪枝条件）：
  <https://juejin.cn/post/7145080191001237>
- FE.GAME 五子棋 AI 博弈算法实践（SegmentFault，前端实现完整流程）：
  <https://segmentfault.com/a/1190000042430368>
- 基于 Python 的 AI 五子棋实现（极大极小值搜索和 alpha beta 剪枝）：
  <https://blog.csdn.net/weixin_40651515/article/details/125012703>
- 人工智能导论·对抗搜索（南大课件，含 Alpha-Beta 与 AlphaZero 概览）：
  <http://www.lamda.nju.edu.cn/guolz/IntroAI/fall2025/slides/lec4.pdf>
- Minimax（Wikipedia，定义与伪代码）：
  <https://en.wikipedia.org/wiki/Minimax>
- Alpha–beta pruning（Wikipedia，含复杂度与排序讨论）：
  <https://en.wikipedia.org/wiki/Alpha%E2%80%93beta_pruning>

上一章：[02-估值函数与棋型识别](02-估值函数与棋型识别.md)
下一章：[04-MCTS蒙特卡洛树搜索](04-MCTS蒙特卡洛树搜索.md)
