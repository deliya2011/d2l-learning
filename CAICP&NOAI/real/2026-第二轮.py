import random


def build_bigram_model(text: str) -> dict:
    """
    构建字符级 Bigram 模型。
    返回格式：{前一个字符: {后一个字符: 出现次数}}
    """
    model = {}
    for i in range(len(text) - 1):
        cur, nxt = text[i], text[i + 1]
        if cur not in model:
            model[cur] = {}
        model[cur][nxt] = model[cur].get(nxt, 0) + 1
    return model


# 固定训练文本
TRAIN_TEXT = (
    "the quick brown fox jumps over the lazy dog "
    "the cat sat on the mat the dog ran after the cat"
)


def generate_text(model, start_char, length):
    """根据字符级 Bigram 模型生成指定长度的文本。"""
    all_chars = sorted(set(TRAIN_TEXT))
    result = start_char
    for _ in range(length - 1):
        last = result[-1]
        if last in model and model[last]:
            candidates = list(model[last].keys())
            weights = list(model[last].values())
            next_char = random.choices(candidates, weights=weights, k=1)[0]
        else:
            # 当前字符没有后继字符记录时，
            # 从训练文本包含的所有字符中均匀随机选择
            next_char = random.choice(all_chars)
        result += next_char
    return result


def bigram_generate(start_char, length):
    """使用固定训练文本和随机种子 42 生成文本。"""
    random.seed(42)
    model = build_bigram_model(TRAIN_TEXT)
    return generate_text(model, start_char, length)
