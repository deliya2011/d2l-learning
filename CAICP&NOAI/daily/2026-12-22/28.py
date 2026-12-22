def word_top_k(text, k):
    """
    统计 text 中每个单词出现的次数，返回出现次数最多的前 k 个词。
    返回格式：[(单词, 次数), ...]
    """
    # 请在此处编写代码
    text = text.lower()
    text = text.replace(",", "").replace(".", "").replace("!", "").replace("?", "")
    words = text.split(" ")
    counts = []
    for i in range(len(words)):
        if any(t[0] == words[i] for t in counts):
            for j, (word, count) in enumerate(counts):
                if word == words[i]:
                    counts[j] = (word, count + 1)
                    break
        else:
            counts.append((words[i], 1))
    counts.sort(key=lambda kv: (-kv[1], kv[0]))
    return counts[:k]
