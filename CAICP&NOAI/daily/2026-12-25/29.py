def fill_missing(table):
    n, m = len(table), len(table[0])
    fill = [row[:] for row in table]
    for j in range(m):
        vals = [table[i][j] for i in range(n) if table[i][j] is not None]
        avg = round(sum(vals) / len(vals), 1) if vals else None
        for i in range(n):
            if table[i][j] is None:
                fill[i][j] = avg
    return fill
