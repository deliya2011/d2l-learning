"""
import torch
import torch.nn as nn

class Net(nn.Module):
    def __init__(self):
        self.lin = nn.Linear(4, 4) #缺少super().__init__，nn.Module的构造函数会建好几个内部字典，用来记录子模块和参数，不调用它就会报错
        self.out = nn.Linear(4, 2)

    def forward(self, x):
        x = nn.functional.relu(self.lin(x))
        x = nn.functional.relu(self.lin(x))
        return self.out(x)

net = Net()
print("参数个数:", len(net.parameters())) # 不能直接使用len，parameters返回的是迭代器，应该使用循环计数
print("权重个数:", sum(1 for n, p in net.named_parameters() if "weight" in n))

net2 = Net()
net2.lin.weight.data = torch.ones_like(net2.lin.weight) #.data绕过了原地操作的限制，但优化器持有的还是原来的张量，换掉后优化器可能还在更新旧储存,生成器没有 len，应改用 sum(1 for _ in ...)）、.data =（应改用 with torch.no_grad(): weight.fill_(1.0)
loss = net2(torch.randn(2, 4)).sum()
loss.backward()
print("lin.weight.grad:", net2.lin.weight.grad)
"""

import torch
import torch.nn as nn


class MLP(nn.Module):
    """三层全连接：20 → 64 → 32 → 3。

    - 两个隐藏层后各接一个 ReLU（用 nn.functional.relu 或 nn.ReLU 都行）
    - 层的属性名分别是 hidden1、hidden2、out（断言会按名字查参数）
    - 前向的输入形状 (batch, 20)，输出 (batch, 3)
    """

    def __init__(self):
        super().__init__()
        self.hidden1 = nn.Linear(20, 64)
        self.hidden2 = nn.Linear(64, 32)
        self.out = nn.Linear(32, 3)

    def forward(self, x):
        x = nn.functional.relu(self.hidden1(x))
        x = nn.functional.relu(self.hidden2(x))
        return self.out(x)


class SharedMLP(nn.Module):
    """一个 nn.Linear(8, 8) 在前向里被用两次。

    - 那个层叫 `shared`，形状 (8, 8) 的 Linear
    - 前向：x → shared → relu → shared → 输出
    - 输入 (batch, 8)，输出 (batch, 8)
    """

    def __init__(self):
        super().__init__()
        self.shared = nn.Linear(8, 8)

    def forward(self, x):
        x = nn.functional.relu(self.shared(x))
        return self.shared(x)


def count_by_kind(net: nn.Module) -> tuple[int, int]:
    """统计一个模型里权重与偏置各有多少个张量，返回 (权重个数, 偏置个数)。

    判断依据是参数名字：以 "weight" 结尾算权重、以 "bias" 结尾算偏置。
    其他名字的参数不计入这两个数。
    """
    cnt1, cnt2 = 0, 0
    for name, p in net.named_parameters():
        if name.endswith("weight"):
            cnt1 += 1

        if name.endswith("bias"):
            cnt2 += 1

    return cnt1, cnt2


def count_params(net: nn.Module) -> int:
    """模型里所有可训练参数的元素总数（不是张量个数）。"""
    return sum(p.numel() for p in net.parameters())


def half_zero_init(t: torch.Tensor) -> torch.Tensor:
    """把 t 原地改成一个特殊的分布：一半元素是 0，另一半是 [-10,-5] 与 [5,10] 上的均匀分布。

    做法提示：先整个填成 [-10, 10] 上的均匀分布，再把绝对值小于 5 的元素置成 0。
    返回传入的那个张量（原地改）。
    """
    with torch.no_grad():
        t.uniform_(-10, 10)
        t.mul_((t.abs() >= 5).float())
    return t


class StackedMLP(nn.Module):
    """用 nn.ModuleList 堆 num_hidden 个隐藏层，每层 (h, h) 的 Linear + ReLU，
    最后接一个 (h, num_outputs) 的 Linear 输出。

    构造签名：StackedMLP(num_inputs, h, num_hidden, num_outputs)
    前向：输入 (batch, num_inputs)，先过第一层 Linear(num_inputs, h)，
    再过 num_hidden-1 个 Linear(h, h)，最后过 Linear(h, num_outputs)。
    每个隐藏层之后都有 ReLU。

    注意：`first` 算一层，`middle` 里有 num_hidden-1 层，`out` 算一层，
    所以总层数是 num_hidden+1。属性名用 first、middle、out。
    """

    def __init__(self, num_inputs, h, num_hidden, num_outputs):
        super().__init__()
        self.first = nn.Linear(num_inputs, h)
        self.middle = nn.ModuleList([nn.Linear(h, h) for _ in range(num_hidden - 1)])
        self.out = nn.Linear(h, num_outputs)

    def forward(self, x):
        x = nn.functional.relu(self.first(x))
        for layer in self.middle:
            x = nn.functional.relu(layer(x))
        return self.out(x)
