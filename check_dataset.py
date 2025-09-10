import json
from statistics import stdev

from transformers import AutoTokenizer

if __name__ == "__main__":

    with open("./data/gemma-2-2b/meaning_dataset.json") as f:
        dataset = json.load(f)
    tokenzier = AutoTokenizer.from_pretrained("google/gemma-2-2b")

    threthold = 25
    length = []
    under_num = 0
    max_token_length = 0
    for data in dataset:
        word = data["word"]
        meaning = data["meaning"]
        meaning_tokens = tokenzier(meaning)["input_ids"]
        word_tokens = tokenzier(word)["input_ids"]
        max_token_length = max(max_token_length, len(word_tokens))
        length.append(len(meaning_tokens))
        if len(meaning_tokens) <= threthold:
            under_num += 1

    print(max_token_length)
    print(sum(length) / len(length))
    print(max(length))
    print(min(length))
    print(stdev(length))
    print(under_num / len(length))
