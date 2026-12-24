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
        self.output = nn.Linear(32, 3)

    def forward(self, x):
        x = nn.functional.relu(self.hidden1(x))
        x = nn.functional.relu(self.hidden2(x))
        return self.output(x)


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
