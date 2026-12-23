def hanoi(n, start, end, temp):
    """
    返回把 n 个圆环从 start 柱移到 end 柱的移动步骤列表。
    :param n: 圆环个数
    :param start: 起始柱名称
    :param end: 目标柱名称
    :param temp: 辅助柱名称
    :return: 列表，元素为 (从柱, 到柱)
    """
    # 请在此处编写代码
    moves = []
    if n == 0:
        return moves
    moves.extend(hanoi(n - 1, start, temp, end))
    moves.append((start, end))
    moves.extend(hanoi(n - 1, temp, end, start))
    return moves
