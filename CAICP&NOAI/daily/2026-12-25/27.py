def spiral(n):
    """
    返回 n×n 的螺旋方阵：1 到 n*n 按顺时针螺旋填入。
    :param n: 方阵边长（n >= 1）
    :return: n 行 n 列的二维列表
    """
    # 请在此处编写代码
    grid = [[0] * n for _ in range(n)]
    top, bottom, left, right = 0, n - 1, 0, n - 1
    num = 1
    while top <= bottom and left <= right:
        for i in range(left, right + 1):
            grid[top][i] = num
            num += 1
        top += 1
        for i in range(top, bottom + 1):
            grid[i][right] = num
            num += 1
        right -= 1
        if top <= bottom:
            for i in range(right, left - 1, -1):
                grid[bottom][i] = num
                num += 1
            bottom -= 1
        if left <= right:
            for i in range(bottom, top - 1, -1):
                grid[i][left] = num
                num += 1
            left += 1
    return grid
