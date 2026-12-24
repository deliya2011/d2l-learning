def class_averages(text: str) -> list:
    """
    统计每个班级的平均分并排序。
    :param text: 第一行 n，之后 n 行为 "姓名 班级 分数"
    :return: [(班级, 平均分), ...]，按平均分降序；同分按班级名升序
    """
    # 请在此处编写代码
    people = text.strip().splitlines()
    n = int(people[0])
    sums = {}
    counts = {}
    for i in range(1, n + 1):
        name, clas, score = people[i].split()
        sums[clas] = sums.get(clas, 0) + int(score)
        counts[clas] = counts.get(clas, 0) + 1
    pairs = [(clas, round(sums[clas] / counts[clas], 1)) for clas in sums]
    pairs.sort(key=lambda x: (-x[1], x[0]))
    return pairs
