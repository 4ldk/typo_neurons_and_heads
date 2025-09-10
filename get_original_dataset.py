import json

from nltk.corpus import wordnet as wn
from nltk.corpus import words
from tqdm import tqdm


def get_original_dataset():
    data = []
    for word in tqdm(words.words()):
        syn = wn.synsets(word)
        if len(syn) != 0:
            syn = syn[0]
            meaning = syn.definition()
            data.append({"word": word, "meaning": meaning})

    with open("./data/original_data.json", "w") as f:
        json.dump(data, f, indent=2)


if __name__ == "__main__":
    get_original_dataset()
