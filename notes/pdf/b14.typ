// ---- 版面 ----
// 配色：屏幕彩色，灰度打印后靠明度差与结构（边框/标签）区分
// 深蓝 #16324F 灰度约 20%，节标题 #1F4E79 约 32%，红 #A33A2E 约 40%
// 金 #C0872A 约 55%，底色都在 92% 以上，转灰度后仍是浅底
#set document(title: "B14 自定义层、保存与加载、GPU", author: "d2l 私教")
#set page(paper: "a4", margin: (left: 32mm, right: 32mm, top: 18mm, bottom: 20mm))
#set page(footer: context {
  set text(size: 8pt, fill: rgb("#555"))
  grid(columns: (1fr, auto),
    text[B14 · 自定义层、保存与加载、GPU],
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
  #text(size: 26pt, weight: "bold", fill: rgb("#16324F"))[自定义层、保存]
  #text(size: 26pt, weight: "bold", fill: rgb("#16324F"))[与加载、GPU]
  #v(6mm)
  #text(size: 12pt, fill: rgb("#555"))[从零件到磁盘，再到设备]
  #v(20mm)
  #block(width: 60%, stroke: (top: 0.8pt + rgb("#777")))
  #v(6mm)
  #text(size: 9.5pt, fill: rgb("#666"))[
    讲义 § B14 · 读完能自己写层、存模型、把计算放到设备上
  ]
]
#v(1fr)
#align(center, text(size: 8.5pt, fill: rgb("#777"))[
  2026-12 · 源文件 notes/pdf/b14.typ
])
]

#pagebreak()

#outline()
#pagebreak()

= B14 自定义层、保存与加载、GPU

对应教材第 5 章 5.4–5.6（纸质书 4.4–4.6）。

== 0 从模型到层，再到训练之外

B13 讲的是“怎么写一个模型”。这一章往前一步，做三件独立的事：把模型里的一个零件单独写出来（自定义层）、把训练结果存到磁盘再读回来（保存与加载）、把计算放到 GPU 上（设备）。三件事都不改变模型结构，但训练和部署时都会碰到。

== 1 自定义层

层的写法和模型没有区别：继承 `nn.Module`，写 `__init__` 与 `forward`。区别只在它会被放进更大的模型里，所以两件事要留意：参数必须能被外层看见（用 `nn.Parameter` 包起来），形状要和外层传进来的张量对得上。

=== 1.1 不含参数的层

书上第一个例子是 `CenteredLayer`，把输入的均值减掉：

```python
class CenteredLayer(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return x - x.mean()
```

`x.mean()` 是对所有元素求平均，得到一个零维张量，再按广播减掉。输入 `(batch, features)` 时，它减的是所有样本所有特征的总平均，而不是每个样本减去自己的平均。要逐样本中心化，得写 `x - x.mean(dim=1, keepdim=True)`。书上用的是前者。

这个层没有参数，可以直接放进 `nn.Sequential`：

```python
net = nn.Sequential(nn.Linear(8, 128), CenteredLayer())
```

=== 1.2 含参数的层

书上实现了一个自己的全连接层。torch 的写法是：

```python
class MyDense(nn.Module):
    def __init__(self, in_units, units):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(in_units, units))
        self.bias = nn.Parameter(torch.randn(units))

    def forward(self, x):
        return nn.functional.relu(x @ self.weight + self.bias)
```

与不含参数的层相比，多出来的是 `nn.Parameter`。包住之后，`net.parameters()` 会自动包含它们，`state_dict()` 里也会出现名为 `weight`、`bias` 的键；如果直接写 `self.weight = torch.randn(...)`，`parameters()` 收不到它，优化器不会更新它，训练时它一直保持初始值——B13 的 2.4 节有一张表对比过这三种张量属性。

形状约定要注意：`x @ self.weight` 要求 `x` 的最后一维等于 `in_units`，所以这里的 `weight` 是 `(in_units, units)`。`nn.Linear` 的 `weight` 却是 `(out, in)`，因为它内部算的是 `x @ weight.T`。两种约定都合法，自己写层时用前者，套用 `nn.Linear` 时要按后者的形状来。

=== 1.3 一组参数用 `nn.ParameterList`

一层里有多个同类型的参数时（例如多个卷积核），用 `nn.ParameterList`：

```python
class MultiBias(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.biases = nn.ParameterList([nn.Parameter(torch.zeros(1)) for _ in range(n)])

    def forward(self, x):
        for b in self.biases:
            x = x + b
        return x
```

它和 B13 的 `nn.ModuleList` 是一对：`ModuleList` 装层，`ParameterList` 装参数；两者都会把里面的东西登记进模块。

== 2 保存与加载

=== 2.1 存张量

```python
torch.save(x, "x.pt")               # 存一个张量
y = torch.load("x.pt")              # 读回来

torch.save([x, y], "xy.pt")         # 存列表
torch.save({"x": x, "y": y}, "d.pt")  # 存字典
```

`torch.save` 接受任何 Python 对象，内部用 pickle 序列化，`torch.load` 读回来是同一个类型。文件名没有强制后缀，习惯用 `.pt` 或 `.pth`。

安全上要留意：`torch.load` 会执行 pickle 里的代码。只读自己生成的文件；读别人的模型时优先加 `weights_only=True`（PyTorch 2.6 起是默认值）。

=== 2.2 存模型参数

标准做法是存 `state_dict`：

```python
torch.save(net.state_dict(), "mlp.params")

net2 = MLP()
net2.load_state_dict(torch.load("mlp.params"))
```

`state_dict()` 是名字到张量的字典，例如：

```
{'hidden1.weight': tensor(...), 'hidden1.bias': tensor(...),
 'hidden2.weight': tensor(...), 'hidden2.bias': tensor(...),
 'out.weight': tensor(...), 'out.bias': tensor(...)}
```

`load_state_dict` 会检查键名与形状。键名对不上会报 `RuntimeError: Error(s) in loading state_dict for MLP: Missing key(s) in state_dict: ...`，形状对不上也会报。这能立刻发现“模型结构变了但旧参数还在用”。

它还返回一个 `_IncompatibleKeys(missing_keys, unexpected_keys)` 命名二元组，键名全对上时两个都是空列表；形状问题不走返回值，直接抛 `RuntimeError`。

验证加载是否生效时，要比较加载前后的参数。先造一个同结构但参数不同的模型：

```python
def max_diff(a, b):
    return max((p - q).abs().max().item() for p, q in zip(a.parameters(), b.parameters()))
```

加载前 `max_diff` 明显大于 0，加载后接近 0。只看加载后接近 0 不够——如果 twin 一开始就和 net 一样，加载与否都接近 0，测不出加载有没有发生。

早期版本书上的 `save_parameters` / `load_parameters` 是 Gluon API，torch 里的对应就是上面这两行。

=== 2.3 存整个模型

```python
torch.save(net, "whole.pt")
net = torch.load("whole.pt")
```

能跑，但不推荐。它把模型对象整个 pickle 下来，`torch.load` 时要能 import 到定义这个类的模块，换目录或改类名就读不出来；参数与结构也混在一起，不方便复用参数或只换结构。约定是存 `state_dict`，不存模型对象。

== 3 设备和 GPU

=== 3.1 设备的表示

```python
torch.cuda.is_available()        # True 或 False
torch.cuda.device_count()        # 几块
torch.cuda.get_device_name(0)    # 显卡型号
```

设备用 `torch.device` 表示：`torch.device("cpu")`、`torch.device("cuda")`（等价于 `"cuda:0"`）、`torch.device("cuda:1")`。写一个通用变量是常见做法：

```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
```

早期版本的 `mx.cpu()` / `mx.gpu()` 对应这里的 `"cpu"` 与 `"cuda"`。

=== 3.2 把张量放到设备上

```python
x = torch.tensor([1, 2, 3], device="cuda")   # 创建时就在显存
y = x.to("cuda")                             # 从别处搬过去
z = x.cuda()                                 # 简写，等价于 .to("cuda")
```

`.to(device)` 在设备相同时返回 `self`，不同时返回新张量（B06 实测过这件事）。`as_in_context` 这类“共享存储”的函数 torch 里没有；要复制用 `.clone()`。`.cpu()` 从显存搬回内存，与 `.to("cpu")` 等价。

=== 3.3 把模型放到设备

```python
net = MLP()
net = net.to(device)
```

`.to()` 作用在模型上时递归处理所有子模块的参数与缓冲区，且是原地改（返回同一个模型对象），所以赋值不是必须的，写上更安全。一行之后所有参数都在目标设备上：

```python
print(next(net.parameters()).device)
```

数据与模型必须在同一设备上：

```python
net = net.to("cuda")
X = X.to("cuda")
y = net(X)                      # 避免报错
```

不加 `X = X.to("cuda")` 时，报错大致是 `RuntimeError: Expected all tensors to be on the same device, but found at least two devices, cuda:0 and cpu!`。

=== 3.4 混合设备会报错

torch 不会自动搬数据：CPU 张量与 GPU 张量相加会直接报错。原因在于 CPU 与 GPU 之间的传输很慢，自动搬会让“为什么这段代码慢”难以定位；显式搬迫使人知道数据在哪。

实际训练里容易漏的有两处：批循环里忘了 `X, y = X.to(device), y.to(device)`；损失函数里自己造的临时张量没搬，例如 `torch.tensor(0.0)` 默认在 CPU，与 GPU 上的损失相加就会报错，要写成 `torch.tensor(0.0, device=device)`。

=== 3.5 规模决定 GPU 是不是更快

本机没有可用 GPU（`torch` 是 CPU 版，`torch.cuda.is_available()` 恒为 False），下面是一台带 RTX 4070 SUPER 的机器上的实测：

#table(
  columns: (1fr, 1fr, 1fr),
  stroke: 0.5pt + rgb("#999"),
  inset: 5pt,
  [运算], [CPU], [GPU],
  [2000×2000 矩阵乘法], [16 ms], [34.8 ms],
)

GPU 反而慢一倍。原因是 CUDA 调用有固定开销——内核启动、传输，以及先把两块 2000×2000 的矩阵（16 MB）搬到显存；规模小时这些开销压过了计算速度。

GPU 的优势在规模：几万维的矩阵乘、卷积、批量图像处理，以及数据已经在显存里、不用来回搬的重复运算。实践上先用 CPU 把逻辑跑通，确认对了再把 `device` 切到 `cuda`。也可以把 `device` 改成 `cpu` 与 `cuda` 各跑一次，比较总时间：GPU 更慢说明规模还压不过开销。

== 4 常见错误

#table(
  columns: (1fr, 1fr, 1fr),
  stroke: 0.5pt + rgb("#999"),
  inset: 5pt,
  [现象], [原因], [小节],
  [`parameters()` 收不到自定义层的权重，训练不更新], [没用 `nn.Parameter` 包住], [1.2],
  [自己写的层照搬 `nn.Linear` 的形状], [`x @ W` 与 `x @ W.T` 的约定相反], [1.2],
  [`CenteredLayer` 结果不是逐样本中心化], [`x.mean()` 对全部元素求平均], [1.1],
  [`torch.save(net)` 换目录后读不出来], [模型对象绑定代码结构], [2.3],
  [`load_state_dict` 报 `Missing key(s)`], [模型结构与保存时不同], [2.2],
  [`Expected all tensors to be on the same device`], [数据还在 CPU], [3.3],
  [损失里临时张量报设备错], [`torch.tensor(0.0)` 默认在 CPU], [3.4],
  [以为 `.to("cuda")` 原地改], [`.to()` 返回新张量], [3.2],
)

== 5 自测

+ 写一个含参数的自定义层，`__init__` 里必须用哪个东西包住参数？不包会怎样？
+ 自己写的层算 `x @ W`，`nn.Linear` 内部算 `x @ W.T`。两者的 `W` 形状分别是多少？
+ 存模型的标准做法是存什么？为什么不推荐 `torch.save(net)`？
+ `load_state_dict` 会检查什么？对不上说明什么？
+ 把模型放到 GPU 用哪一句？数据呢？
+ `.to("cuda")` 是原地改还是返回新张量？
+ 为什么 torch 不允许 CPU 张量与 GPU 张量直接相加？
+ `nn.ParameterList` 和 `nn.ModuleList` 有什么区别？

== 6 答案（做完再看）

+ 必须用 `nn.Parameter` 包住。不包的话 `net.parameters()` 收不到它，优化器不会更新它，训练时它一直保持初始值，而且不报错。
+ 自己的层用 `x @ W`，`W` 形状 `(in_units, units)`；`nn.Linear(in, out).weight` 形状是 `(out, in)`，因为内部算 `x @ W.T`。
+ 存 `net.state_dict()`（名字到张量的字典）。不推荐 `torch.save(net)`：它绑定代码结构（换目录、改类名读不出来），参数与结构混在一起也不方便复用。
+ 检查键名与每个张量的形状。对不上说明模型结构与保存时不同（加了层、改了维度或改了名字）——能立刻发现“结构变了但还在用旧参数”。
+ 模型：`net = net.to(device)`；数据：`X = X.to(device)`。两者必须在同一设备上。
+ 设备不同时返回新张量；设备相同时返回 `self`。
+ CPU 与 GPU 之间传输很慢，自动搬会让性能问题难以定位；显式搬迫使人知道数据在哪。
+ `ModuleList` 装层，`ParameterList` 装参数；两者都会被登记进模块。

== 附录：接口索引

#table(
  columns: (1fr, 1fr, 1fr),
  stroke: 0.5pt + rgb("#999"),
  inset: 5pt,
  [接口], [作用], [小节],
  [`class X(nn.Module)` + `nn.Parameter`], [含参数的自定义层], [1.2],
  [`nn.ParameterList([...])`], [装一组参数的容器], [1.3],
  [`torch.save(obj, path)`], [存任意 Python 对象], [2.1],
  [`torch.load(path)`], [读回来，优先 `weights_only=True`], [2.1],
  [`net.state_dict()`], [名字到张量的字典], [2.2],
  [`net.load_state_dict(d)`], [按名字加载，检查键与形状], [2.2],
  [`torch.cuda.is_available()`], [有没有可用 GPU], [3.1],
  [`torch.device("cuda")`], [设备对象], [3.1],
  [`t.to(device)` / `t.cuda()` / `t.cpu()`], [搬张量], [3.2],
  [`net.to(device)`], [把模型全部参数搬到设备], [3.3],
)
