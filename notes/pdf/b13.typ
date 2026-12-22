// ---- 版面 ----
// 配色：屏幕彩色，灰度打印后靠明度差与结构（边框/标签）区分
// 深蓝 #16324F 灰度约 20%，节标题 #1F4E79 约 32%，红 #A33A2E 约 40%
// 金 #C0872A 约 55%，底色都在 92% 以上，转灰度后仍是浅底
#set document(title: "B13 模型构造与参数管理", author: "d2l 私教")
#set page(paper: "a4", margin: (left: 32mm, right: 32mm, top: 18mm, bottom: 20mm))
#set page(footer: context {
  set text(size: 8pt, fill: rgb("#555"))
  grid(columns: (1fr, auto),
    text[B13 · 模型构造与参数管理],
    align(right, text[#counter(page).display("1")]),
  )
})
#set text(font: ("Noto Serif CJK SC",), lang: "zh", size: 10pt)
#set par(leading: 0.85em, justify: true, first-line-indent: 0em, spacing: 1.1em)

// 标题
#show heading.where(level: 1): it => {
  set text(size: 17pt, weight: "bold", fill: rgb("#16324F"))
  block(above: 1.6em, below: 0.9em, width: 100%,
    [#it
     #v(2pt)
     #line(length: 100%, stroke: 1.2pt + rgb("#1F4E79"))])
}
#show heading.where(level: 2): it => {
  set text(size: 12.5pt, weight: "bold", fill: rgb("#1F4E79"))
  block(above: 1.3em, below: 0.6em, it)
}
#show heading.where(level: 3): it => {
  set text(size: 10.5pt, weight: "bold", fill: rgb("#444"))
  block(above: 0.9em, below: 0.4em, it)
}

// 行内代码
#show raw.where(block: false): it => box(
  fill: rgb("#F6F8FA"), inset: (x: 2.5pt, y: 0.5pt), radius: 1.5pt,
  text(font: ("DejaVu Sans Mono", "Noto Sans CJK SC"), size: 8.8pt, fill: rgb("#8B2252"), it.text),
)
// 代码块：突破正文宽度
#show raw.where(block: true): it => block(
  width: 100%, outset: (x: 18mm), fill: rgb("#F7F7F7"),
  stroke: (left: 2pt + rgb("#1F4E79")), inset: (x: 8pt, y: 6pt), radius: 0pt,
  text(font: ("DejaVu Sans Mono", "Noto Sans CJK SC"), size: 8.4pt, it),
)

// ---- 组件 ----
#let note(body, title: "要点", color: rgb("#1F4E79"), bg: rgb("#EDF3FA")) = block(
  width: 100%, fill: bg, stroke: (left: 2.5pt + color), radius: (right: 2pt),
  inset: (x: 9pt, y: 7pt), above: 0.9em, below: 0.9em,
  [#text(size: 9pt, weight: "bold", fill: color)[#title] #h(0.4em)
   #text(size: 9.5pt)[#body]],
)
#let warn(body) = note(body, title: "坑", color: rgb("#A33A2E"), bg: rgb("#FBEFEC"))
#let box-node(body, fill: rgb("#EDF3FA"), stroke: rgb("#1F4E79"), inset: 8pt) = box(
  inset: (x: inset, y: 5pt), radius: 3pt, stroke: 0.7pt + stroke, fill: fill,
  align(center, text(size: 9.5pt)[#body]),
)
#let arrow(body) = text(size: 13pt, fill: rgb("#666"))[#body]

// 图：横向数据流，元素用节点函数给
#let flow(..items) = block(
  breakable: false, width: 100%, outset: (x: 18mm), above: 1em, below: 1em,
  grid(columns: (1fr,) * items.pos().len(), align: center + horizon,
    ..items.pos().map(x => x),
  ),
)
#let caption(body) = block(
  width: 100%, above: 0.3em, below: 1.2em,
  align(center, text(size: 8.8pt, fill: rgb("#666"))[#body]),
)

// ---- 封面 ----
#page(footer: none)[
#align(center)[
  #v(44mm)
  #text(size: 11pt, fill: rgb("#777"))[动手学深度学习 · 第二版 · 第 5 章]
  #v(8mm)
  #text(size: 26pt, weight: "bold", fill: rgb("#16324F"))[模型构造]
  #text(size: 26pt, weight: "bold", fill: rgb("#16324F"))[与参数管理]
  #v(6mm)
  #text(size: 12pt, fill: rgb("#555"))[从 Sequential 到自己的类，再到参数]
  #v(20mm)
  #block(width: 60%, stroke: (top: 0.8pt + rgb("#777")))
  #v(6mm)
  #text(size: 9.5pt, fill: rgb("#666"))[
    讲义 § B13 · 读完能自己写出 nn.Module 子类、访问与共享参数
  ]
]
#v(1fr)
#align(center, text(size: 8.5pt, fill: rgb("#777"))[
  2026-12 · 源文件 notes/pdf/b13.typ
])
]

#pagebreak()

#outline()
#pagebreak()

= B13 模型构造与参数管理

对应教材第 5 章 5.1–5.2（纸质书 4.1–4.3）。

== 0 从 `Sequential` 到自己的类

从 B06 到现在，模型一直是 `nn.Sequential(...)` 一行堆出来的。`Sequential` 表达的是“一层接一层”：层与层只能串联，前向里没有分支，也没有办法让同一个层被用两次。到了后面的卷积网络，ResNet 的跳连、DenseNet 的跨层拼接，都要在前向里写“分支”；有些模型还要在 forward 里写 `if` 或 `while`。这些用 `Sequential` 拼不出来，只能自己定义一个类。

这一章不加新模型，只把“模型是什么、参数怎么管”讲清楚。后面几章的网络都是按这里的方法自己拼出来的。

== 1 继承 `nn.Module`

=== 1.1 两个方法

自定义模型就是继承 `nn.Module` 并写两个方法：`__init__` 声明这个模型有哪些层，`forward` 定义输入怎么一路算到输出。

```python
import torch.nn as nn

class MLP(nn.Module):
    def __init__(self, num_inputs, num_hiddens, num_outputs):
        super().__init__()
        self.hidden = nn.Linear(num_inputs, num_hiddens)
        self.output = nn.Linear(num_hiddens, num_outputs)

    def forward(self, x):
        return self.output(nn.functional.relu(self.hidden(x)))
```

`__init__` 里把层赋给 `self` 的属性，`forward` 里按顺序调用它们。`nn.functional.relu` 是函数式的 ReLU，不建模块；层需要带参数，所以写成 `self.hidden = nn.Linear(...)`。

`super().__init__()` 这一句必须有。`nn.Module` 的构造函数会建好几个内部字典，用来记录子模块和参数；不调用它，接下来给 `self` 赋一个层时就会报错：

```
AttributeError: cannot assign module before Module.__init__() call
```

报错点在 `self.hidden = nn.Linear(...)` 那一行：`nn.Module.__setattr__` 要往内部字典里登记，而字典还没建起来。这个错出现得很早，容易定位。

反向传播不用写。autograd 会从 `forward` 里用到的运算自动建计算图，和 B04 里对张量运算的处理一样。

=== 1.2 `__call__` 与 `forward`

调用模型时写 `net(x)`，不写 `net.forward(x)`。`net(x)` 触发的是 `nn.Module.__call__`，它在调 `forward` 前后还做几件事——比如执行挂在前向上的 hook（回调函数，用于调试和可视化），以及维护一些内部状态。直接调 `net.forward(x)` 会跳过这些，算出来的结果一般还对，但 hook 不生效。约定就是 `net(x)`。

=== 1.3 与 `Sequential` 的关系

`nn.Sequential` 本身也是 `nn.Module` 的子类，它的 `forward` 就是“按顺序把每一层算一遍”。因此自定义模块和 `Sequential` 可以互相嵌套：`Sequential` 里放自定义模块，自定义模块里放 `Sequential`。

理解了这一点，就能自己写一个 `Sequential`。下面这个版本和 `nn.Sequential` 的行为接近：

```python
class MySequential(nn.Module):
    def __init__(self, *layers):
        super().__init__()
        for idx, layer in enumerate(layers):
            self.add_module(f"layer{idx}", layer)

    def forward(self, x):
        for layer in self.children():
            x = layer(x)
        return x
```

这里有两个方法值得记一下。`self.add_module(name, module)` 把子模块登记到 `self` 名下；平时写 `self.hidden = nn.Linear(...)` 时，`nn.Module.__setattr__` 会自动做同样的登记，所以只有在名字是动态生成的时候（例如上面的 `f"layer{idx}"`）才需要显式调用它。`self.children()` 返回子模块的迭代器，顺序与添加顺序一致——torch 内部用有序字典记子模块。

== 2 构造复杂模型

=== 2.1 嵌套

模块里可以放模块，也可以放 `Sequential`：

```python
class NestMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(20, 64), nn.ReLU(),
            nn.Linear(64, 32), nn.ReLU(),
        )
        self.dense = nn.Linear(32, 16)

    def forward(self, x):
        return self.dense(self.net(x))
```

嵌套之后参数会自动递归收集：`NestMLP().parameters()` 会给出里面所有 `Linear` 的权重与偏置，不需要手动遍历。

=== 2.2 复用同一个层

共享参数不需要特殊的 API，让同一个层对象在前向里出现两次就行：

```python
class Shared(nn.Module):
    def __init__(self):
        super().__init__()
        self.dense = nn.Linear(20, 20)

    def forward(self, x):
        x = nn.functional.relu(self.dense(x))
        return self.dense(x)
```

两次调用用的是同一个 `self.dense`，参数是同一份。反向传播时两处的梯度会累加到同一个 `.grad` 上，这正是 B04 讲的“梯度累加”。

=== 2.3 层的列表要用 `nn.ModuleList`

想动态生成若干层（例如堆 n 个隐藏层）时，不能在 `__init__` 里写一个普通列表：

```python
class Bad(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = [nn.Linear(2, 3), nn.Linear(3, 4)]   # 普通 list
```

普通列表不是 `nn.Module`，`__setattr__` 不会把里面的层登记成子模块。实测这个模型 `parameters()` 返回 0 个参数：前向照样能算（`for layer in self.layers: x = layer(x)` 是对的），但优化器收不到这些层的参数，训练时它们不更新。

正确写法是用 `nn.ModuleList`：

```python
class Good(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(2, 3), nn.Linear(3, 4)])
```

它会登记里面的每个层，实测参数是 4 个。`nn.ModuleList` 本身没有 `forward`，前向要在自己的 `forward` 里显式遍历。和 `nn.Sequential` 的区别就在这里：`Sequential` 自己定义了前向（按顺序算），`ModuleList` 只负责装，前向由你写——有控制流、有跳连时用后者。

=== 2.4 常数不是参数

书上的 `FancyMLP` 用 `params.get_constant` 造了一个“训练中不更新的权重”。torch 里对应的有三种做法，区别在于“会不会被优化器更新”和“会不会进 `state_dict`”两件事：

#table(
  columns: (1fr, 1fr, 1fr),
  stroke: 0.5pt + rgb("#999"),
  inset: 5pt,
  [写法], [训练时更新], [进 `state_dict`],
  [`self.w = nn.Parameter(torch.randn(20, 20))`], [会], [会],
  [`self.w = torch.randn(20, 20)`], [不会], [不会],
  [`self.register_buffer("w", torch.randn(20, 20))`], [不会], [会],
)

普通张量属性最接近书上的“常数”：它不参与训练，也不在 `state_dict` 里，`torch.save(net.state_dict(), ...)` 不会带上它。`register_buffer` 是另一种：不训练，但会存进 `state_dict`，适合需要保存的常量——例如 BatchNorm 的均值与方差，B18 会用到。只要这个张量要跟着训练更新，就必须用 `nn.Parameter`。

=== 2.5 控制流

`forward` 里可以写 Python 的控制流：

```python
def forward(self, x):
    x = self.dense(x)
    while x.norm() > 1:
        x = x / 2
    if x.norm() < 0.8:
        x = x * 10
    return x.sum()
```

比较要注意：`x.norm() > 1` 得到的是一个零维布尔张量，`while` 能接受它；多元素张量不行，会报 `Boolean value of Tensor with more than one value is ambiguous`。需要时用 `.item()` 取出标量再比较。

== 3 访问参数

=== 3.1 按层取

```python
net = nn.Sequential(nn.Linear(20, 256), nn.ReLU(), nn.Linear(256, 10))
net[0].weight     # (256, 20)
net[0].bias       # (256,)
net[2].weight     # (10, 256)
```

`net[0]` 拿到的是那个层对象，再按属性取权重与偏置。这两个名字来自 `nn.Linear` 内部的注册：权重叫 `weight`、偏置叫 `bias`。自定义模块里自己起的属性名（`self.hidden`）也一样，参数名字会跟着变成 `hidden.weight`。

=== 3.2 遍历参数

#table(
  columns: (1fr, 1fr),
  stroke: 0.5pt + rgb("#999"),
  inset: 5pt,
  [方法], [返回],
  [`net.parameters()`], [所有参数的迭代器（只含张量）],
  [`net.named_parameters()`], [`(名字, 张量)` 的迭代器],
  [`net.state_dict()`], [名字到张量的字典（保存模型用）],
  [`net.modules()`], [所有子模块（含自己）],
)

```python
for name, p in net.named_parameters():
    print(name, tuple(p.shape))
# 0.weight (256, 20)
# 0.bias (256,)
# 2.weight (10, 256)
# 2.bias (10,)
```

名字按“层在 `Sequential` 里的下标”拼出来；自定义模块里则是属性名，如 `hidden.weight`。

=== 3.3 按名字筛选

书上用 `collect_params('.*weight')` 按正则筛，torch 里没有这个方法，标准做法是遍历 `named_parameters()`：

```python
for name, p in net.named_parameters():
    if name.endswith("weight"):
        ...
```

这个做法在实践里很有用：想给权重和偏置设不同的 `weight_decay` 时，就是按名字把它们分到两个参数组，再传给优化器。

== 4 初始化参数

=== 4.1 默认初始化

`nn.Linear` 创建时就完成初始化了（B11 实测过：`nn.Linear(100, 50)` 的权重落在 ±0.1 之内，用的是 `kaiming_uniform_`）。所以 torch 里不需要调用 `initialize()`——那是 Gluon 的 API，torch 的层自带初始化。

=== 4.2 手动改

三种写法：

```python
# 写法一：原地改（推荐）
with torch.no_grad():
    net[0].weight.normal_(0, 0.01)
    net[0].weight.fill_(1.0)
    nn.init.xavier_uniform_(net[0].weight)

# 写法二：换掉 .data
net[0].weight.data = torch.ones_like(net[0].weight)

# 写法三：copy_（形状必须一致）
with torch.no_grad():
    net[0].weight.copy_(torch.ones_like(net[0].weight))
```

第一种要包 `no_grad()`，因为权重是叶子张量：在开启梯度的模式里原地改会报 `RuntimeError: a leaf Variable that requires grad is being used in an in-place operation`（B04 的 5.5 节遇到过）。第二种不包 `no_grad` 也能跑，因为它换的是 `.data` 这个属性的指向，绕过了原地操作的限制；但它有副作用——优化器持有的还是原来那个张量对象，换掉指向后优化器可能还在更新旧的那块存储。平时用第一种。

=== 4.3 自定义初始化

`nn.init` 里没有的分布，自己写一个普通函数就行：

```python
def my_init(t):
    with torch.no_grad():
        t.uniform_(-10, 10)
        t.mul_((t.abs() >= 5).float())
    return t

my_init(net[0].weight)
```

torch 里不需要继承 `Initializer` 类，那套是 Gluon 的设计。初始化就是“拿一个张量、原地改它”。`nn.init` 里常见的几个：

#table(
  columns: (1fr, 1fr),
  stroke: 0.5pt + rgb("#999"),
  inset: 5pt,
  [函数], [分布],
  [`nn.init.normal_(t, mean, std)`], [正态],
  [`nn.init.uniform_(t, a, b)`], [均匀],
  [`nn.init.constant_(t, v)`], [常数],
  [`nn.init.xavier_uniform_(t)`], [Xavier 均匀],
  [`nn.init.kaiming_uniform_(t)`], [He 均匀],
)

它们都是原地操作，返回的仍是传入的那个张量。

== 5 共享参数

torch 里共享参数只有一种做法：让两个地方引用同一个 `nn.Module` 对象。

```python
class TwoLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.shared = nn.Linear(8, 8)
        self.other = nn.Linear(8, 10)

    def forward(self, x):
        x = nn.functional.relu(self.shared(x))
        x = nn.functional.relu(self.shared(x))
        return self.other(x)
```

验证共享可以只看参数个数：

```python
print(sum(1 for _ in net.parameters()))   # 4 个张量（shared 2 个 + other 2 个），不是 6 个
```

`parameters()` 对同一个模块只遍历一次，不会因为前向里用了两次就多出一份。梯度则累加到同一份 `.grad` 上，与 B04 的结论一致。早期版本的书上介绍过用 `params=shared.params` 的写法，那是 Gluon 的 API，torch 里没有。

== 6 延后初始化（书上讲的这个 torch 里没有）

书上 4.3 讲的是：创建层时不指定输入维度，第一次前向时才推断。那是 Gluon 里 `Block` 的设计，本课程用的 torch 没有这个行为。

`nn.Linear(20, 256)` 创建时两个维度都要给，参数立刻存在、立刻能取：

```python
layer = nn.Linear(20, 256)
print(layer.weight.shape)   # (256, 20)
```

所以读 4.3 时只需要知道这一节不用实现、不用记：torch 里没有“参数还没建出来”的状态。B06 里 `nn.Linear(2, 1)` 的 `weight` 从来都是直接取得到的。torch 里有一个 `nn.LazyLinear` 能做到类似的事（内部用 `UninitializedParameter`），本章不用。

== 7 常见错误

#table(
  columns: (1fr, 1fr, 1fr),
  stroke: 0.5pt + rgb("#999"),
  inset: 5pt,
  [现象], [原因], [对应小节],
  [`parameters()` 是空的、训练不更新], [忘了 `super().__init__()`，子模块没登记], [1.1],
  [能算但 hook 不生效], [调了 `net.forward(x)` 而不是 `net(x)`], [1.2],
  [`parameters()` 收不到某些层], [层存进了普通 list，没登记], [2.3],
  [普通张量属性一直不变], [只有 `nn.Parameter` 进优化器], [2.4],
  [用 `weight.data = ...` 后优化器还在更新旧存储], [`.data` 换了指向], [4.2],
  [改参数报 `RuntimeError`], [忘了 `no_grad()`], [4.2],
  [以为共享参数要特殊 API], [同一个层对象用两次就够], [5],
  [`nn.Linear(256)` 报 `TypeError`], [torch 没有延后初始化], [6],
)

== 8 自测

+ 自定义一个模型要写哪两个方法？忘了 `super().__init__()` 会怎样？
+ 为什么调用时写 `net(x)` 而不是 `net.forward(x)`？
+ 想让两个层共享参数，torch 里怎么做？
+ 一个张量要跟着训练更新、另一个不更新但要存进模型文件，分别用什么？
+ `net.named_parameters()` 输出什么？拿它做“权重与偏置分开设 weight\_decay”怎么做？
+ 为什么改参数要包 `no_grad()`？
+ 书上的“延后初始化”在 torch 里对应什么？
+ `self.layers = [nn.Linear(2, 3)]` 和 `nn.ModuleList([...])` 有什么区别？

== 9 答案（做完再看）

+ `__init__` 和 `forward`。忘了 `super().__init__()` 会在第一次给 `self` 赋层时报 `AttributeError`；即使能建出来，子模块也不会被登记，`parameters()` 是空的。
+ `net(x)` 走 `nn.Module.__call__`，会处理 hook 与内部状态；直接调 `forward` 跳过这些，hook 不生效。
+ 让两个地方引用同一个 `nn.Module` 对象——同一个层在前向里调用两次，或把同一个层对象赋给两个属性。
+ 会训练更新的用 `nn.Parameter`；不训练但要进 `state_dict` 的用 `register_buffer`；普通张量属性两样都不满足。
+ `(名字, 张量)` 的迭代器，名字按模块层级拼出（`0.weight`、`hidden.bias`）。按 `name.endswith("weight")` 分成两组，传给优化器的两个参数组。
+ 权重是叶子张量，在开启梯度时原地改会报错；`no_grad()` 关掉梯度记录后可以原地改。
+ torch 没有延后初始化，`nn.Linear` 创建时就要给全输入、输出维度；类似的 `nn.LazyLinear` 本章不用。
+ 普通 list 不登记子模块，`parameters()` 收不到里面的层；`nn.ModuleList` 会登记，但自己没有 `forward`，前向要在 `forward` 里自己写。

== 附录：接口索引

#table(
  columns: (1fr, 1fr, 1fr),
  stroke: 0.5pt + rgb("#999"),
  inset: 5pt,
  [接口], [作用], [小节],
  [`class X(nn.Module)`], [自定义模块], [1.1],
  [`super().__init__()`], [必须调用，否则子模块不登记], [1.1],
  [`def forward(self, x)`], [定义前向], [1.1],
  [`nn.functional.relu(x)`], [函数式 ReLU（不建模块）], [1.1],
  [`self.add_module(name, m)`], [显式登记子模块（名字动态生成时用）], [1.3],
  [`self.children()`], [按添加顺序遍历子模块], [1.3],
  [`nn.ModuleList([...])`], [装一组层的容器，会登记子模块], [2.3],
  [`nn.Parameter(t)`], [把张量变成可训练参数], [2.4],
  [`self.register_buffer(name, t)`], [登记不训练但要保存的张量], [2.4],
  [`net[0].weight` / `.bias`], [按层下标取参数], [3.1],
  [`net.parameters()` / `net.named_parameters()`], [遍历参数], [3.2],
  [`net.state_dict()`], [名字到张量的字典], [3.2],
  [`net.modules()`], [所有子模块], [3.2],
  [`nn.init.normal_` / `uniform_` / `xavier_uniform_` / `kaiming_uniform_`], [原地初始化], [4.3],
  [`torch.no_grad()`], [关闭梯度记录，用于原地改参数], [4.2],
)
