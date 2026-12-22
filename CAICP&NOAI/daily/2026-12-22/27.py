def max_pool2x2(image):
    """
    对二维数字矩阵做 2×2 最大池化。
    :param image: n 行 m 列的二维列表（n、m 都是偶数）
    :return: (n//2) 行 (m//2) 列的新二维列表
    """
    # 请在此处编写代码
    n, m = len(image), len(image[0])
    out = []
    for i in range(0, n, 2):
        row = []
        for j in range(0, m, 2):
            block = [image[i][j], image[i][j + 1], image[i + 1][j], image[i + 1][j + 1]]
            row.append(max(block))
        out.append(row)
    return out
