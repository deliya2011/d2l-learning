def average_wait(records):
    """
    计算所有客户的平均等待时间。
    :param records: [(到达时间, 服务时长), ...]，已按到达时间升序
    :return: 平均等待时间（float，保留 2 位小数）
    """
    # 请在此处编写代码
    time = 0
    total = 0
    for x, y in records:
        start = max(x, time)
        total += start - x
        time = start + y
    return round(total / len(records), 2)
