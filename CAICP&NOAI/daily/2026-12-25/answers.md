# 2026-12-25 第二轮模拟卷 答案与解析

## 一、单选题

| 题 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| 答案 | A | B | C | D | A | B | C | C | A | B |

- **1 A**：TP=70、FN=30、FP=10、TN=890。准确率 = (70+890)/1000 = 96%；召回率 = 70/(70+30) = 70%；精确率 = 70/(70+10) = 87.5%；F1 = 2·70/(2·70+30+10) = 140/180 ≈ 0.78。
- **2 B**：8 位码拆成 2+3+3：`07 | 230 | 156` → 区域 07、批次 230、序号 156。
- **3 C**：100 件里错 1 件，1200 件期望错 12 件（$1200\times0.01$）。
- **4 D**：Linux 下 `os.path.join("data","train.csv")` → `data/train.csv`；`os.path.basename` 取最后一段 → `report.txt`。
- **5 A**：`random.shuffle` 原地打乱顺序，元素不变；`sorted(a)` 后仍 `[1,2,3,4,5]`，长度 5。
- **6 B**：`split()` 得 `['hello','world']` → `join` 成 `hello-world`；`count("l")`：hello 里 2 个 + world 里 1 个 = 3；`upper()` → `HELLO WORLD`。
- **7 C**：`sorted(..., key=len, reverse=True)` 按长度降序；banana 与 cherry 同为 6，稳定排序保持原顺序 → `['banana','cherry','apple']`；`words.sort()` 原地按字典序 → `['apple','banana','cherry']`。
- **8 C**：`d.keys()` 是视图，`list()` 转成 `['a','b','c']`；字典推导式筛出偶数值 → `{'b': 2}`。
- **9 A**：`*nums` 收 1、2、3 → `sum` 6，`scale` 默认 1 → 6；`scale=2` → 12。
- **10 B**：$\mathbf{a}\cdot\mathbf{b}=1\times3+2\times4=11$。

## 二、多选题

| 题 | 11 | 12 | 13 | 14 | 15 | 16 |
|---|---|---|---|---|---|---|
| 答案 | ABCD | ABC | BCDE | ABC | BCDE | ABDE |

- **11 ABCD**：E 错——"是否缺车"是标签，不是特征。
- **12 ABC**：D 错——`A ^ B`（对称差）是 `{1, 4}`，不是 `{1,2,3,4}`；E 错——`remove` 删不存在的元素抛 `KeyError`（`discard` 才不报）。
- **13 BCDE**：A 错——模块被 import 时 `__name__` 不是 `"__main__"`，那个块不执行。
- **14 ABC**：D 错——元组可作字典的键；E 错——`a, b = 1, 2, 3` 数量不匹配会 `ValueError`。
- **15 BCDE**：A 错——两枚硬币至少一个正面是 3/4，不是 1/2。
- **16 ABDE**：C 错——占比适合饼图，折线图适合趋势。

## 三、判断题

| 题 | 17 | 18 | 19 | 20 | 21 | 22 | 23 | 24 | 25 | 26 |
|---|---|---|---|---|---|---|---|---|---|---|
| 答案 | × | √ | √ | √ | × | × | √ | × | √ | √ |

- **17 ×**：`int(3.9)` 是 3（向零截断），不是 4。
- **18 √**：字符串不可变，`upper()` 返回新字符串。
- **19 √**：`append` 加一个元素；`extend` 把可迭代对象的元素逐个加入。
- **20 √**：`dict.keys()` 返回视图对象，`list()` 可转列表。
- **21 ×**：`remove` 不存在的元素抛 `KeyError`；`discard` 不抛。
- **22 ×**：`shuffle` 原地打乱并返回 `None`。
- **23 √**：`math.pi` 是常量，`math.pow(2,3)` 返回 `8.0`（float）。
- **24 ×**：方差越大，数据越分散。
- **25 √**：`finally` 无论如何都执行。
- **26 √**：ASCII 中 `'A'`=65、`'a'`=97，差 32。

## 四、编程题 1 参考代码（螺旋方阵）

```python
def spiral(n):
    mat = [[0] * n for _ in range(n)]
    top, bottom, left, right = 0, n - 1, 0, n - 1
    num = 1
    while top <= bottom and left <= right:
        # 上边：从左到右
        for j in range(left, right + 1):
            mat[top][j] = num
            num += 1
        top += 1
        # 右边：从上到下
        for i in range(top, bottom + 1):
            mat[i][right] = num
            num += 1
        right -= 1
        # 下边：从右到左（要先检查 top <= bottom，避免只剩一行时重复填）
        if top <= bottom:
            for j in range(right, left - 1, -1):
                mat[bottom][j] = num
                num += 1
            bottom -= 1
        # 左边：从下到上（检查 left <= right）
        if left <= right:
            for i in range(bottom, top - 1, -1):
                mat[i][left] = num
                num += 1
            left += 1
    return mat
```

**要点**：

- 四个变量 `top/bottom/left/right` 圈定当前外圈；每填完一条边收缩一条边界
- 下边和左边要 `if` 检查边界，否则只剩一行/一列时会重复填
- $n=1$ 直接得 `[[1]]`

## 五、编程题 2 参考代码（银行排队）

```python
def average_wait(records):
    free_at = 0
    total_wait = 0
    for arrive, service in records:
        start = max(arrive, free_at)
        total_wait += start - arrive
        free_at = start + service
    return round(total_wait / len(records), 2)
```

**要点**：

- `free_at` 表示窗口下一次空闲的时刻，初始 0
- 每位客户：`start = max(arrive, free_at)`；等待 = `start - arrive`；更新 `free_at = start + service`
- 样例：`[(0,3),(2,4),(4,1),(10,2)]` → 等待 0、1、3、0 → 平均 1.00
- 样例：`[(0,5),(1,1),(2,1)]` → 等待 0、4、4 → 平均 2.67
- 样例：`[(0,2),(5,3),(9,1)]` → 全部 0 等待 → 0.00

## 六、本卷考点分布（重点：前几套没考到的库 API）

| 题 | 考点 | 前几套状态 |
|---|---|---|
| 1 | 混淆矩阵 + F1 计算 | **F1 首次考** |
| 2 | 编码/解码（条形码拆位） | J1-17 新出法 |
| 3 | 独立事件 / 二项期望 | 期望首次考 |
| 4 | **`os` 模块**（path.join / basename） | **首次考** |
| 5 | **`random` 其余函数**（shuffle） | 首次考 |
| 6 | **字符串 `join` / `count` / `upper`** | **join 首次考** |
| 7 | **`sorted(key=, reverse=)` 稳定排序 + `list.sort()`** | **key 首次考** |
| 8 | **字典 `keys()` / `items()` / 字典推导式** | **首次考** |
| 9 | **`*args` 与关键字默认参数** | **首次考** |
| 10 | 向量内积计算 | J2-15 |
| 11 | 数据泄漏 / 特征 / 时间划分 / 阈值 | 综合材料 |
| 12 | **集合运算符 `| & - ^`、`remove/discard`** | 新出法 |
| 13 | **`try/except/finally/raise`、`__name__`** | 新出法 |
| 14 | **元组解包、单元素元组、`tuple()`** | **首次考** |
| 15 | 独立事件、期望、方差 | **方差首次考** |
| 16 | 统计图选择（折线/直方图/饼图/散点） | J1-16 新出法 |
| 17–26 | `int()` 截断、`upper`、`append/extend`、`keys()` 视图、`remove/discard`、`shuffle`、`math.pi/pow`、方差、`finally`、ASCII | 多为首次 |
| 27 | 二维列表 + 方向模拟（螺旋） | 新编程题 |
| 28 | 排队模拟 + 排序 + 格式化 | 新编程题 |

## 七、与前几套的差异

| 12-22 | 12-23 | 12-24 | 12-25（本卷） |
|---|---|---|---|
| 三学派、混淆矩阵、半监督、过拟合表 | AI 里程碑、数据泄漏、读图（季节） | 硬件组成、存储容量、六步排序 | **F1 计算、编码拆位、二项期望、os/random/shuffle、join、sorted key、字典推导、*args、集合运算、元组解包、方差、统计图** |
| 默认参数、dict.get、26 进制、不放回、贪心、中位数 | 闭包、浅拷贝、二进制、容斥、冒泡、random | 函数返回值、递归、格式化、散点、凯撒、math | 同上 |
| 最大池化、词频 Top-K | 矩阵旋转、汉诺塔 | 数岛屿、班级平均分 | **螺旋方阵、银行排队** |

## 八、附加题参考代码（缺失值填充）

```python
def fill_missing(table):
    n, m = len(table), len(table[0])
    col_avg = []
    for j in range(m):
        vals = [table[i][j] for i in range(n) if table[i][j] is not None]
        col_avg.append(round(sum(vals) / len(vals), 1) if vals else None)
    return [
        [v if v is not None else col_avg[j] for j, v in enumerate(row)]
        for row in table
    ]
```

**要点**：

- 先按列求均值：`vals = [table[i][j] for i in range(n) if table[i][j] is not None]`，空列填 `None` 防除零
- `round(sum(vals)/len(vals), 1)` 保留 1 位小数
- 再逐行重建：`None` 换成对应列的均值，其他原样保留
- 返回新表，不修改原 `table`
- 样例：`[[90,80,70],[None,85,75],[88,None,90]]` → `[[90,80,70],[89.0,85,75],[88,82.5,90]]`
- 边界：全 None 的列保留 None；全 None 的表原样返回

**常见错误**：

- 用 `if not v` 判缺失 → 0 分的同学会被误当成缺失
- 对全 None 列求均值 → `ZeroDivisionError`
- 在 `table` 上原地改 → 题面要求返回新表

## 九、补充：缺失值处理的知识点

| 做法 | 适用 | 注意 |
|---|---|---|
| 均值填充 | 数值列，分布较均匀 | 受极端值影响 |
| 中位数填充 | 数值列，有极端值 | 更稳健 |
| 众数填充 | 类别列 | 可能放大多数类 |
| 单独作为一类 | 类别列（one-hot 时保留"缺失"列） | 不丢信息 |
| 删除行/列 | 缺失极少或缺失过多（如 >90%） | 会丢样本/丢特征 |

缺失值填充会引入偏差，需要在“保留样本”与“不歪曲分布”之间权衡。
