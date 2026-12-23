def rotate90(matrix):
    """
    把 n×n 的二维列表顺时针旋转 90°，返回新矩阵。
    :param matrix: n 行 n 列的二维列表
    :return: 旋转后的新二维列表（不修改原矩阵）
    """
    # 请在此处编写代码
    n = len(matrix[0])
    rotate = [[0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            rotate[i][j] = matrix[n - 1 - j][i]
    return rotate
