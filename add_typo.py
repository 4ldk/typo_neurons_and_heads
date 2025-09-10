import random


def substitute_char(word):
    index = random.randint(0, len(word) - 1)
    chars = "abcdefghijklmnopqrstuvwxyz0123456789"
    chars = chars.replace(word[index], "")
    random_char = random.choice(chars)
    return word[:index] + random_char + word[index + 1 :]


def delete_char(word):
    if len(word) == 1:
        return word
    index = random.randint(0, len(word) - 1)
    return word[:index] + word[index + 1 :]


def insert_char(word):
    index_start = 1 if word[0] == " " else 0
    index = random.randint(index_start, len(word))
    chars = "abcdefghijklmnopqrstuvwxyz0123456789"
    random_char = random.choice(chars)
    return word[:index] + random_char + word[index:]


def transpose_chars(word):
    if len(word) < 2:
        return word
    index = random.randint(0, len(word) - 2)
    return word[:index] + word[index + 1] + word[index] + word[index + 2 :]


keyboard_proximity = {
    "q": "w",
    "w": "qe",
    "e": "wr",
    "r": "et",
    "t": "ry",
    "y": "tu",
    "u": "yi",
    "i": "uo",
    "o": "ip",
    "p": "o@",
    "a": "s",
    "s": "ad",
    "d": "sf",
    "f": "dg",
    "g": "fh",
    "h": "gj",
    "j": "hk",
    "k": "jl",
    "l": "k;",
    "z": "x",
    "x": "zc",
    "c": "xv",
    "v": "cb",
    "b": "vn",
    "n": "bm",
    "m": "n,",
}


def proximity_substitute(word):
    index = random.randint(0, len(word) - 1)
    char = word[index]
    if char in keyboard_proximity:
        replacement_char = random.choice(keyboard_proximity[char])
        return word[:index] + replacement_char + word[index + 1 :]
    return word


def insert_space(word):  # sentence?
    index = random.randint(1, len(word) - 1)
    return word[:index] + " " + word[index + 1 :]


def delete_space(word):
    space_index = [i for i, char in enumerate(word) if char == " "]
    delete_index = random.choice(space_index)
    return word[:delete_index] + word[delete_index + 1 :]


def generate_random_typo(word, typo_functions=None):
    typo_functions = [
        substitute_char,
        delete_char,
        insert_char,
        transpose_chars,
        proximity_substitute,
    ]
    if len(word) < 2:
        typo_functions.pop(transpose_chars)
        typo_functions.pop(delete_char)

    typo_function = random.choice(typo_functions)
    return typo_function(word)


if __name__ == "__main__":

    from transformers import AutoTokenizer

    word = " important"
    for _ in range(5):
        typo_word = generate_random_typo(word)
        print(f"Original: {word}, Typo: {typo_word}")

    tokenizer = AutoTokenizer.from_pretrained("google/gemma-2-2b")

    original_tokens = tokenizer.tokenize(word)
    typo_tokens = tokenizer.tokenize(typo_word)
    print("original sequence:", original_tokens)
    print("typo sequence:", typo_tokens)
