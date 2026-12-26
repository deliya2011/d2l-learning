# CAICP-J 复习资料（问过 + 错过）

这份材料把 12 月四套自出卷、B13 口试、以及平时问过的 Python / 概念问题集中起来。错题按“错在哪”整理；API 按“怎么用”速查；最后附易混对照和编程套路。

## 1 错题清单

### 1.1 12 月自出卷

| 卷 | 题 | 考点 | 我的答案 | 正确 | 错因 |
|---|---|---|---|---|---|
| 12-22 | 判断 20 | 回归不能用于任何分类任务 | 对 | 错 | 说法绝对化：回归模型也能当分类的近似/基线 |
| 12-22 | 判断 21 | 元组内的列表可修改 | 错 | 对 | 元组不可变，但里面装的列表可变 |
| 12-22 | 判断 22 | 遍历列表时 `pop` 输出仍是原列表 | 对 | 错 | 边遍历边删会跳元素/越界 |
| 12-22 | 判断 23 | `d[5,6]` 的键是元组 `(5,6)` | 对 | 错 | 误当两个键 `5` 和 `6` |
| 12-23 | 单选 6 | `[[0]*2]*2` 浅拷贝 | B | C | 以为两行独立 |
| 12-23 | 判断 25 | 切片 `[1:2]` 的结果 | 对 | 错 | 切片半开，结果是 `[2]` |
| 12-24 | 单选 5 | 函数没有 `return` 返回 `None` | A | C | 把 `print` 的字符串当返回值 |
| 12-24 | 单选 9 | 凯撒加密 `dog` → `grj` | B | D | 字母多移了一位 |
| 12-24 | 判断 19 | 划分训练/测试应保证分布一致 | 错 | 对 | 随机划分也要保证分布 |
| 12-25 | 单选 7 | 稳定排序：同 key 保持原顺序 | B | C | 以为同长度按字母序 |
| 12-25 | 多选 13 | `__name__`、try/except/finally/raise | 未答 | BCDE | 没学透 |
| 12-25 | 判断 22 | `random.shuffle` 原地改、返回 `None` | 对 | 错 | 以为返回新列表 |

### 1.2 更早的错题（11 月，来自错题本）

| 考点 | 错因 | 一句话纠正 |
|---|---|---|
| 准确率分母 | 只算 TP | 准确率 = (TP+TN)/全部，不是 TP 占比 |
| 二项 vs 正态 | 大 n 近似当“就是” | 独立二元重复是二项，n 大才近似正态 |
| 列表传参 | 漏 A、错选 C | 改元素外部可见；重新绑定不影响；不自动复制 |
| 脱敏伦理 | 少选 | 脱敏也是合规做法 |
| GPU 快慢 | 按“不总是”判错 | 题干说“常”，GPU 常比 CPU 快（规模大时） |
| 特征抽象 | 理解窄 | 两个属性描述实体就是特征抽象 |
| 标签 vs 特征 | 把标签当输入 | 要预测的目标是标签，输入是特征 |
| `dict.get` | 加了旧值 | `d.get(k, 0) + 1` 才是计数，别叠加 |
| 格式化 | `round` 不补零 | 补零用 `f"{x:.2f}"` |
| `split(",")` | 当成 join/replace | `split` 返回列表，不是字符串 |
| 验证集/测试集 | 错安到验证集 | 验证集可反复用；测试集只用一次 |
| PEP 8 | 常量规则用到变量 | 变量小写+下划线，常量全大写 |
| 多重赋值 | 以为要临时变量 | `a, b = b, a` 可直接交换 |
| 类属性 | 混淆实例/类属性 | `a.items = [...]` 只给实例绑定 |
| Gate 状态累计 | 用了旧值 | 循环内状态要逐步跟踪，每轮更新 |

### 1.3 编程题踩过的坑

| 题 | 踩过的坑 |
|---|---|
| 词频 Top-K | `split(" ")` 遇连续空格/空文本产生空串 → 用 `split()` |
| 矩阵旋转 90° | `rotate = []` 后直接 `rotate[i][j]` 越界 → 先建 `[[0]*n for _ in range(n)]` |
| 数岛屿 | 条件写成 `grid[i][j]`（起点）、漏 `vis[nx][ny]`、边界 `>` 写成 `>=` → 死循环/越界 |
| 班级平均分 | 第一行 `n` 被当学生行；`fill` 要先跳过 `people[0]` |
| 螺旋方阵 | 边界收缩写进 for 里；`range` 端点少 +1；`if` 放 for 后面 |
| 银行排队 | `sum = time - x` 覆盖不累加；窗口空闲时等待为负 → `start = max(x, time)` |
| 缺失值填充 | `n, m` 写反；`table.copy()` 浅拷贝；内层 `i` 覆盖外层 |

### 1.4 B13 口试题缺口

- **Q4 三种张量属性**：`nn.Parameter` 会训练+进 state_dict；普通张量都不；`register_buffer` 不训练但进 state_dict
- **Q5 共享参数的验证**：参数个数减少（不是两倍）；改共享权重则输出跟着变
- **Q6 为什么 no_grad**：权重是叶子张量，开启梯度时原地改会报 `a leaf Variable ... in-place`
- **Q3 Sequential 缺什么**：分支/跳连（ResNet）、共享参数、前向里的控制流

## 2 Python 语法与 API 速查

### 2.1 字符串

| 操作 | 写法 | 结果 |
|---|---|---|
| 按空白切 | `"  a  b ".split()` | `['a', 'b']`（自动跳连续空白） |
| 按分隔符切 | `"a,b,,c".split(",")` | `['a', 'b', '', 'c']`（保留空串） |
| 只切几次 | `"a,b,c".split(",", 1)` | `['a', 'b,c']` |
| 去首尾空白 | `"  hi  ".strip()` | `'hi'`（中间不动） |
| 连接 | `"-".join(["a", "b"])` | `'a-b'` |
| 计数 | `"hello".count("l")` | `2` |
| 大写 | `"abc".upper()` | `'ABC'`（返回新串） |
| 查找 | `"abc".find("d")` | `-1` |
| 查找（会报错） | `"abc".index("d")` | `ValueError` |
| 切片 | `[1,2,3][1:2]` | `[2]`（半开） |
| 负索引 | `[1,2,3][-1]` | `3` |
| 格式化 | `f"{3.14159:.2f}"` | `'3.14'`（补零） |

### 2.2 列表 / 元组 / 字典 / 集合

**列表**

```python
a.sort(key=..., reverse=True)     # 原地，返回 None
b = sorted(a, key=len)            # 新列表
```

- `sorted` / `sort` 是**稳定**的：key 相同保持原顺序
- `append` 加一个；`extend` 逐个展开
- `[[0]*2]*2` 浅拷贝：两行共享同一列表；新建用 `[[0]*n for _ in range(n)]`

**元组**

- 不可变；`(1,)` 是单元素元组；`a, b = 1, 2` 是解包；可作字典键
- 元组里装的列表**可以**修改（`(1, [2, 3])[1].append(4)` 合法）

**字典**

```python
d = {}                       # 空字典
d["a"] = 1                   # 赋值
d.get("b", 0)                # 无键返回默认 0，不报错
d.items()                    # (键, 值) 对，遍历/排序/推导式常用
d.keys() / d.values()        # 视图，可用 list() 转列表
{k: v for k, v in d.items() if v % 2 == 0}    # 字典推导式
```

- 键必须可哈希：数字、字符串、元组可以；列表不行
- `d[5, 6]` 的键是元组 `(5, 6)`，不是两个键

**集合**

```python
A | B     # 并集
A & B     # 交集
A - B     # 差集
A ^ B     # 对称差 = 并集 - 交集
A.add(x) / A.remove(x) / A.discard(x)
```

- 自动去重、无序、`in` 比列表快
- `remove` 删不存在的元素抛 `KeyError`；`discard` 不报

### 2.3 函数

```python
def total(*nums, scale=1):      # *nums 收位置参数成元组；scale 只能关键字传
    return sum(nums) * scale

total(1, 2, 3)                  # 6
total(1, 2, 3, scale=2)         # 12
```

- 没有 `return` → 返回 `None`
- `return a, b` → 返回元组 `(a, b)`
- **默认参数不要用可变对象**（`def f(x, lst=[])` 会跨调用共享）
- `lambda x: x + 1` 等价于小型 `def`
- 闭包：内层函数改外层变量要 `nonlocal`；`y = x` 是别名；`m = [9]` 不改外部、`m[0] = 9` 才改
- 作用域 LEGB：Local → Enclosing → Global → Built-in

### 2.4 常用库

**math**

```python
math.floor(2.9)   # 2    向下
math.ceil(2.1)    # 3    向上
math.sqrt(16)     # 4.0  float
math.pi           # 3.14159...
math.pow(2, 3)    # 8.0  float
int(3.9)          # 3    向零截断，不是 floor
math.floor(-2.1)  # -3
```

**random**

```python
random.seed(42)           # 固定种子 → 结果可复现
random.randint(1, 6)      # 1..6 含两端
random.randrange(1, 6)    # 1..5 不含 6
random.choice([1, 2, 3])  # 取一个元素
random.sample(a, k)       # 取 k 个不重复，返回新列表
random.shuffle(a)         # 原地打乱，返回 None
```

**os.path**

```python
os.path.join("data", "train.csv")      # 'data/train.csv'（Linux）
os.path.basename("/home/user/report.txt")  # 'report.txt'
os.path.dirname("/home/user/report.txt")   # '/home/user'
os.path.split("/home/user/report.txt")     # ('/home/user', 'report.txt')
os.path.splitext("report.txt")             # ('report', '.txt')
```

**模块**

```python
import math               # math.sqrt(...)
from math import sqrt     # sqrt(...)
import math as m          # m.sqrt(...)
if __name__ == "__main__": ...   # 被 import 时不执行
```

### 2.5 内置与格式化

| 写法 | 结果 |
|---|---|
| `round(3.14159, 2)` | `3.14`（数值，不补零） |
| `f"{22.5:.2f}"` | `'22.50'`（补零，字符串） |
| `len("hello")` | `5` |
| `sum([1,2,3])` | `6` |
| `max([1,3,2])` | `3` |
| `any([False, True])` | `True` |
| `all([True, False])` | `False` |
| `list(enumerate(["a","b"]))` | `[(0,'a'), (1,'b')]` |
| `range(1, 6, 2)` | `1, 3, 5` |
| `range(5, 0, -1)` | `5, 4, 3, 2, 1` |

- 判缺失用 `is None`，不要用 `if not v`（0 也是合法值）
- `sum += not t[0] is None for t in table` 不合法——`sum()` 才接生成器

### 2.6 异常

```python
try:
    ...
except ValueError:
    ...
except (KeyError, IndexError):
    ...
finally:
    ...          # 无论如何都执行
raise ValueError("...")
```

常见异常：`IndexError`（下标越界）、`KeyError`（字典无键）、`TypeError`（类型不对）、`NameError`（变量未定义）、`ValueError`（值不合法）、`ZeroDivisionError`（除以零）。

## 3 概念速查

### 3.1 评估指标

| 指标 | 公式 | 本卷例子（TP=70, FN=30, FP=10, TN=890） |
|---|---|---|
| 准确率 | (TP+TN)/全部 | 960/1000 = 96% |
| 精确率 | TP/(TP+FP) | 70/80 = 87.5% |
| 召回率 | TP/(TP+FN) | 70/100 = 70% |
| F1 | 2TP/(2TP+FP+FN) | 140/180 ≈ 0.78 |

- **误报 = FP**（实际不缺车、模型说缺）；**漏报 = FN**（实际缺车、模型说不缺）
- 不平衡数据时准确率会骗人：全判“不缺车”也有 90% 准确率，召回率却是 0

### 3.2 概率与统计

- 独立事件：$P(A\cap B)=P(A)P(B)$；二项期望 $np$；古典概型（不放回/放回）
- 容斥：$P(A\cup B)=P(A)+P(B)-P(A\cap B)$
- 期望：掷骰子 3.5；方差 = 各 $(x-\bar x)^2$ 的平均
- 中位数（排序取中间）、众数（出现最多）、均值（受极端值影响）

### 3.3 其他考点

- **稳定排序**：同 key 保持原顺序
- **内积**：$\sum a_ib_i$；垂直时 0；余弦相似度
- **欧氏距离**：$\sqrt{\sum(a_i-b_i)^2}$
- **ASCII**：`'A'`=65、`'a'`=97，差 32
- **统计图**：趋势→折线；分布→直方图/条形；占比→饼图；两变量关系→散点
- **数据划分**：训练/测试分布尽量一致；测试集只用一次；用全部数据标准化=泄漏
- **缺失值**：均值/中位数/众数/单独一类/删除；填充会引入偏差
- **AI 简史**：图灵测试（1950）、达特茅斯（1956）、感知机（1958）、深蓝（1997）、ImageNet（2012）、AlphaGo（2016）、ChatGPT（2022）
- **CPU/GPU**：CPU 串行/分支；GPU 并行/大矩阵；小规模 GPU 可能更慢
- **六步**：问题定义 → 数据收集 → 预处理 → 模型训练 → 评估调优 → 部署

### 3.4 深度学习（B13/B14）

- **MLP**：线性 + ReLU 交替；没有非线性，多层线性仍是线性
- **B13**：继承 `nn.Module`，写 `__init__`（第一行 `super().__init__()`）和 `forward`；调用 `net(x)` 走 `__call__`（hook 生效）；`nn.Parameter` 才是可训练参数；`ModuleList` 装层、`ParameterList` 装参数；`state_dict` 存模型；共享参数 = 同一个层对象用两次
- **B14**：自定义层用 `nn.Parameter`/`register_buffer`；`load_state_dict` 查键名与形状；`.to(device)` 搬张量与模型；混合设备报错

## 4 易混对照表

| 容易混 | 区别 |
|---|---|
| `split()` vs `split(" ")` | 前者跳连续空白、不产生空串；后者保留空串 |
| `find` vs `index` | 找不到时前者返回 -1，后者抛 `ValueError` |
| `round` vs `:.2f` | 前者返回数值不补零；后者格式化字符串补零 |
| `sort()` vs `sorted()` | 前者原地、返回 None；后者返回新列表 |
| `append` vs `extend` | 前者加一个元素；后者逐个展开加入 |
| `remove` vs `discard` | 前者删不存在抛 KeyError；后者不报 |
| `list.copy()` vs 逐行复制 | 前者浅拷贝（行共享）；后者 `[row[:] for row in t]` 才独立 |
| `m = [9]` vs `m[0] = 9` | 前者重新绑定外部不变；后者改原列表 |
| `is None` vs `not v` | 前者只判 None；后者 0、""、[] 都为假 |
| 误报 vs 漏报 | 误报 FP（负例报正）、漏报 FN（正例报负） |
| 精确率 vs 召回率 | 精确率分母是预测正例；召回率分母是真实正例 |
| 验证集 vs 测试集 | 验证集可反复调参；测试集只用一次 |
| `randint` vs `randrange` | 前者含两端；后者不含结束值 |
| `shuffle` vs `sample` | 前者原地改返回 None；后者返回新列表 |
| `math.floor` vs `int()` | 负数不同：floor(-2.1)=-3，int(-2.1)=-2 |
| `range` vs `list` | `range(0,5) == [0,1,2,3,4]` 是 False |
| 浅拷贝 vs 深拷贝 | `[[0]*2]*2` 共享行；`[[0]*2 for _ in range(2)]` 独立 |
| `Parameter` vs 普通张量 | 前者训练+保存；后者都不 |
| 普通张量 vs `register_buffer` | 前者不训练不保存；后者不训练但保存 |

## 5 编程题套路

### 5.1 二维列表

```python
# 新建 n×m 零矩阵
mat = [[0] * m for _ in range(n)]

# 边界/方向
for dx, dy in ((1,0), (-1,0), (0,1), (0,-1)):
    nx, ny = x + dx, y + dy
    if 0 <= nx < n and 0 <= ny < m:
        ...

# 旋转 90°：new[i][j] = old[n-1-j][i]
# 螺旋：top/bottom/left/right 四边界，每条边 for，走完收缩；if 判断放 for 前
```

### 5.2 字符串/字典/排序

```python
words = text.lower().split()
counts = {}
for w in words:
    counts[w] = counts.get(w, 0) + 1
pairs = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
return pairs[:k]
```

### 5.3 模拟

```python
# 银行排队
time = 0
total = 0
for arrive, service in records:
    start = max(arrive, time)
    total += start - arrive
    time = start + service
return round(total / len(records), 2)
```

### 5.4 按列统计 / 缺失值

```python
n, m = len(table), len(table[0])
fill = [row[:] for row in table]
for j in range(m):
    vals = [table[i][j] for i in range(n) if table[i][j] is not None]
    avg = round(sum(vals) / len(vals), 1) if vals else None
    for i in range(n):
        if table[i][j] is None:
            fill[i][j] = avg
return fill
```

### 5.5 检查清单

- 输入第一行/前几行是否需要跳过（班级平均分）
- 用 `split()` 而不是 `split(" ")`
- 边界：`0 <= nx < n`、`not vis[nx][ny]`、先标记再入栈
- 空列表/空输入/全 None：先判空再除
- 不修改传入的列表：浅拷贝坑
- 排序：`key=lambda x: (-x[1], x[0])`
- 输出格式：`f"{x:.2f}"`，`round` 不补零
- 用 `is None` 而不是 `not v`

## 6 考前 10 分钟速查

1. `split()` 无参；`split(sep)` 保留空串
2. 切片半开 `[a:b]`，负索引 `[-1]`
3. `sorted(..., key=..., reverse=...)` 稳定；`sort()` 原地返回 None
4. 字典：`items()`、`get(k, 0)`、推导式；键必须可哈希
5. 集合：`| & - ^`；`remove` 报错、`discard` 不报
6. 函数：无 return → None；`return a,b` → 元组；`*args` 元组
7. `round` 不补零；`f"{x:.2f}"` 补零
8. `random.shuffle` 原地返回 None；`seed` 可复现
9. `math.floor(-2.1) = -3`；`int(-2.1) = -2`
10. 准确率 96% 也可能没用（不平衡）；召回 = TP/(TP+FN)；F1 = 2TP/(2TP+FP+FN)
11. 误报 = FP，漏报 = FN
12. 训练/测试同分布；测试集只用一次；缺失值均值/中位数填充、全空列保留
13. 继承 `nn.Module` → `super().__init__()` → `forward`；`net(x)` 不是 `forward`
14. 会训练用 `nn.Parameter`；会存不训练用 `register_buffer`；`no_grad()` 才能原地改权重
15. 共享参数 = 同一个层用两次
