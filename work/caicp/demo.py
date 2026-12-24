def g(n):
    if n < 2:
        return n
    return g(n - 1) + g(n - 2)


print(g(6))
