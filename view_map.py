import json
import pickle

import matplotlib.pyplot as plt
import seaborn as sns
import torch

from typo_heads import get_attn
from utils import add_typo_to_data, load_model, make_prompt, seed_everything

if __name__ == "__main__":
    model_name = "google/gemma-2-9b"
    data_size = 5000
    typo_num = 1
    i = 90

    seed_everything(42)
    file = f"./outputs/heads/{model_name.split('/')[-1]}/{data_size}_Num{typo_num}_3Cmp.pkl"

    with open(file, "rb") as f:
        _, typo_sorted_vals, _ = pickle.load(f)

    tokenizer, model = load_model(model_name)
    model.eval()

    data_path = "./data/gemma-2-2b/correct_dataset_100_Num1.json"
    with open(data_path) as f:
        dataset = json.load(f)
    data = dataset[i]

    data = add_typo_to_data(data, tokenizer, typo_type="insert_char", typo_num=typo_num)
    inputs = make_prompt(data["typo_ids"], tokenizer, word=data["word"])
    attn_map = get_attn(model, inputs)

    fig, ax = plt.subplots(3, 3)
    pos = [[1, 10], [4, 6], [29, 2]]
    for i, (layer, h) in enumerate(pos):
        start_index = data["start_index"][0]
        map = attn_map[layer, h, start_index:-1, :-1]
        sns.heatmap(
            map,
            ax=ax[i, 0],
            cmap="YlOrRd",
            xticklabels=True,
            yticklabels=True,
            cbar=False,
        )

        tokens = tokenizer.convert_ids_to_tokens(inputs[0])
        ax[i, 0].set_xticklabels(tokens[:-1], fontsize=8, rotation=90)
        ax[i, 0].set_yticklabels(tokens[start_index:-1], fontsize=8, rotation=0)
        # ax[0, i].text(0.4, 0.9, f"Layer{layer+1} Head{h+1}", ha="center", fontsize=20)
        # plt.tight_layout(rect=[0, 0.05, 1, 0.95])

        # plt.show()

    inputs = make_prompt(data["original_ids"], tokenizer, word=data["word"])
    attn_map = get_attn(model, inputs)

    for i, (layer, h) in enumerate(pos):
        start_index = data["start_index"][0]
        map = attn_map[layer, h, start_index:-1, :-1]
        sns.heatmap(
            map,
            ax=ax[i, 1],
            cmap="YlOrRd",
            xticklabels=True,
            yticklabels=True,
            cbar=False,
        )

        tokens = tokenizer.convert_ids_to_tokens(inputs[0])
        ax[i, 1].set_xticklabels(tokens[:-1], fontsize=8, rotation=90)
        ax[i, 1].set_yticklabels(tokens[start_index:-1], fontsize=8, rotation=0)

    inputs = make_prompt(data["splited_ids"], tokenizer, word=data["word"])
    attn_map = get_attn(model, inputs)

    for i, (layer, h) in enumerate(pos):
        start_index = data["start_index"][0]
        map = attn_map[layer, h, start_index:-1, :-1]
        sns.heatmap(
            map,
            ax=ax[i, 2],
            cmap="YlOrRd",
            xticklabels=True,
            yticklabels=True,
            cbar=False,
        )

        tokens = tokenizer.convert_ids_to_tokens(inputs[0])
        ax[i, 2].set_xticklabels(tokens[:-1], fontsize=8, rotation=90)
        ax[i, 2].set_yticklabels(tokens[start_index:-1], fontsize=8, rotation=0)

    plt.show()
