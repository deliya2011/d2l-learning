1.继承`nn.Module`，写`__init__`和`forward`两个方法，`__init__`第一行必须是`super().__init__()`，`nn.Module`构造的内部字典，不写这个无法被调用，直接赋值会报错
2.`net(x)`比`net.forward(x)`多了hook以及维护一些内部状态，默认用这个
4.忘了
5.让同一层对象在前向里出现两次，使用同一个参数的调用
3.`nn.Sequential`是`nn.Module`的子类，它的`forward`就是按顺序把每一层算一遍
6.因为权重是叶子张量
7.(名字，张量)的迭代器，使用.endswith把后缀为weight和bias的分开存即可
8.nn.LazyLinear