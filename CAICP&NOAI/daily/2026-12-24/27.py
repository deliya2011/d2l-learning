def count_islands(grid):
    """
    统计 0/1 网格中岛屿的数量。
    :param grid: n 行 m 列的二维列表，元素为 0 或 1
    :return: 岛屿数量（整数）
    """
    # 请在此处编写代码
    n, m = len(grid), len(grid[0])
    cnt = 0
    vis = [[False] * m for _ in range(n)]
    for i in range(n):
        for j in range(m):
            if grid[i][j] == 1 and not vis[i][j]:
                cnt += 1
                qp = [(i, j)]
                vis[i][j] = True
                while qp:
                    x, y = qp.pop()
                    for dx, dy in ((1, 0), (0, 1), (-1, 0), (0, -1)):
                        nx, ny = x + dx, y + dy
                        if (
                            nx < 0
                            or nx >= n
                            or ny < 0
                            or ny >= m
                            or grid[nx][ny] == 0
                            or vis[nx][ny]
                        ):
                            continue
                        else:
                            vis[nx][ny] = True
                            qp.append((nx, ny))
    return cnt
