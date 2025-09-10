import pickle

import numpy as np


def normalize_scores(neurons):
    scores = list(neurons.values())
    min_score, max_score = min(scores), max(scores)
    if max_score == min_score:
        return {neuron: 0.5 for neuron in neurons.keys()}

    return {
        neuron: (score - min_score) / (max_score - min_score)
        for neuron, score in neurons.items()
    }


def dcg(relevances, k):
    relevances = np.array(relevances)[:k]
    return np.sum((2**relevances - 1) / np.log2(np.arange(2, k + 2)))


def ndcg(sorted_neurons_A, sorted_neurons_B, k, reverse=False):
    A_scores = {s_n["position"]: s_n["diff"] for s_n in sorted_neurons_A}
    A_scores = normalize_scores(A_scores)

    if reverse:
        A_scores = {idx: 1 - score for idx, score in A_scores.items()}

    B_relevances = [A_scores[item["position"]] for item in sorted_neurons_B]
    ideal_relevances = sorted(A_scores.values(), reverse=True)

    if reverse:
        B_relevances = B_relevances[::-1]

    dcg_score = dcg(B_relevances, k)
    idcg_score = dcg(ideal_relevances, k)

    return dcg_score / idcg_score if idcg_score > 0 else 0.0


def load_neurons(
    model_name="google/gemma-2-2b", data_size=100, typo_num=1, vs_org=True, heads=False
):
    target = "heads" if heads else "neurons"
    data_type = "VsOrg" if vs_org else "3Cmp"
    with open(
        f"./outputs/{target}/{model_name.split('/')[-1]}/{data_size}_Num{typo_num}_{data_type}.pkl",
        "rb",
    ) as f:
        original_sorted_neurons, typo_sorted_neurons, splited_sorted_neurons = (
            pickle.load(f)
        )

    original_sorted_neurons = sorted(
        original_sorted_neurons, key=lambda x: x["diff"], reverse=True
    )
    typo_sorted_neurons = sorted(
        typo_sorted_neurons, key=lambda x: x["diff"], reverse=True
    )
    splited_sorted_neurons = sorted(
        splited_sorted_neurons, key=lambda x: x["diff"], reverse=True
    )

    return original_sorted_neurons, typo_sorted_neurons, splited_sorted_neurons


if __name__ == "__main__":

    model_name = "Qwen/Qwen2.5-14B"
    data_size = 5000
    typo_num = 1
    vs_org = False

    _, typo_neurons_1, _ = load_neurons(model_name, data_size, 1, vs_org, False)
    _, typo_neurons_16, _ = load_neurons(model_name, data_size, 16, vs_org, False)

    k = int(len(typo_neurons_16) * 0.015)

    NDCG_top = ndcg(typo_neurons_16, typo_neurons_1, k, reverse=False)

    print("neurons NDCG:", NDCG_top)

    _, typo_neurons_1, _ = load_neurons(model_name, data_size, 1, vs_org, True)
    _, typo_neurons_16, _ = load_neurons(model_name, data_size, 16, vs_org, True)

    k = int(len(typo_neurons_16) * 0.015)

    NDCG_bottom = ndcg(typo_neurons_16, typo_neurons_1, k, reverse=True)

    print("heads NDCG:", NDCG_bottom)
    # print("Final Score:", final_score)
