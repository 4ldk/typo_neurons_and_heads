import math
import pickle

import matplotlib.pyplot as plt
import seaborn as sns
import torch
from matplotlib.colors import TwoSlopeNorm

from convert_outputs import chage_cmpt


def visualize_neurons(
    original_sorted_neurons,
    typo_sorted_neurons,
    splited_sorted_neurons,
    original_output=True,
):

    ranks = range(len(original_sorted_neurons))
    original_diff = [original_sorted_neurons[r]["diff"] for r in ranks]
    typo_diff = [typo_sorted_neurons[r]["diff"] for r in ranks]
    splited_diff = [splited_sorted_neurons[r]["diff"] for r in ranks]

    if original_output:
        plt.plot(ranks, original_diff, c="b", label="original neurons")
    plt.plot(ranks, typo_diff, c="r", label="typo neurons")
    plt.plot(ranks, splited_diff, c="g", label="splited neurons")
    plt.legend(fontsize=12)
    plt.xlabel("Rank of Neurons")
    plt.ylabel("Δn")
    plt.legend()
    plt.show()

    maxLayerNum = max([neuron["position"][0] for neuron in typo_sorted_neurons])

    xs = [i / maxLayerNum for i in range(maxLayerNum + 1)]
    size = int(len(typo_sorted_neurons) * 0.005)

    if original_output:
        oys = [0] * (maxLayerNum + 1)
        for neuron in original_sorted_neurons[:size]:
            if neuron["diff"] < 0:
                continue
            layerPosition = neuron["position"][0] / maxLayerNum
            oys[xs.index(layerPosition)] += 1

        plt.plot(
            xs, oys, c="b", linewidth=1.0, markersize=3.0, label="original neurons"
        )

    tys = [0] * (maxLayerNum + 1)
    for neuron in typo_sorted_neurons[:size]:
        if neuron["diff"] < 0:
            continue
        layerPosition = neuron["position"][0] / maxLayerNum
        tys[xs.index(layerPosition)] += 1
    plt.plot(xs, tys, c="r", linewidth=1.0, markersize=3.0, label="typo neurons")

    sys = [0] * (maxLayerNum + 1)
    for neuron in splited_sorted_neurons[:size]:
        if neuron["diff"] < 0:
            continue
        layerPosition = neuron["position"][0] / maxLayerNum
        sys[xs.index(layerPosition)] += 1
    plt.plot(xs, sys, c="g", linewidth=1.0, markersize=3.0, label="splited neurons")

    plt.legend(fontsize=12)
    plt.xlabel("Relative Layer Position")
    plt.ylabel("Number of Neurons")
    plt.show()


def visualize_attentions(sorted_attn):
    pos_in_layer = [s_v["position"][1] for s_v in sorted_attn]
    head = max(pos_in_layer) + 1
    attn_map = torch.zeros(len(sorted_attn) // head, head)
    for s_a in sorted_attn:
        attn_map[s_a["position"][0], s_a["position"][1]] = s_a["diff"]

    norm = TwoSlopeNorm(vmin=attn_map.min(), vmax=attn_map.max(), vcenter=0)
    ax = sns.heatmap(
        attn_map, cmap="coolwarm", norm=norm, xticklabels=True, yticklabels=True
    )
    ax.set_yticklabels(range(1, len(sorted_attn) // head + 1))
    ax.invert_yaxis()

    digit = 1 - int(
        math.log10(min(abs(attn_map.min().item()), abs(attn_map.max().item())))
    )
    min_ticks = round(attn_map.min().item() + 0.1**digit, digit)
    max_ticks = round(attn_map.max().item() - 0.1**digit, digit)
    if min_ticks == 0:
        min_ticks = round(attn_map.min().item() + 0.1 ** (digit + 1), digit + 1)
    if max_ticks == 0:
        max_ticks = round(attn_map.max().item() - 0.1 ** (digit + 1), digit + 1)

    colorbar = ax.collections[0].colorbar
    colorbar.set_ticks([min_ticks, 0, max_ticks])
    colorbar.set_ticklabels([f"{min_ticks}", "0", f"{max_ticks}"])

    ax.set_xlabel("Head")
    ax.set_ylabel("Layer")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0, ha="right")
    plt.show()


if __name__ == "__main__":

    model_name = "google/gemma-2-27b"
    spector = ["neurons", "heads"][0]
    data_size = 5000
    typo_num = 16
    vs_org = False
    change_type = [None, "v2t", "t2v"][0]
    save = False

    attn_out = "typo"

    data_type = "VsOrg" if vs_org else "3Cmp"
    file = f"./outputs/{spector}/{model_name.split('/')[-1]}/{data_size}_Num{typo_num}_{data_type}.pkl"

    if change_type is not None:
        top = "max"  # if spector == "neurons" else "min"
        original_sorted_vals, typo_sorted_vals, splited_sorted_vals = chage_cmpt(
            file, change_type=change_type, top=top
        )
        if save:
            data_type = "VsOrg" if change_type == "t2v" else "3Cmp"
            with open(
                f"./outputs/{spector}_{model_name.split('/')[-1]}-{data_size}_Num{typo_num}_{data_type}.pkl",
                "wb",
            ) as f:
                pickle.dump(
                    [original_sorted_vals, typo_sorted_vals, splited_sorted_vals], f
                )
    else:
        with open(file, "rb") as f:
            original_sorted_vals, typo_sorted_vals, splited_sorted_vals = pickle.load(f)

    print("original")
    for line in original_sorted_vals[:5]:
        print(line)
    print("typo")
    for line in typo_sorted_vals[:5]:
        print(line)
    print("split")
    for line in splited_sorted_vals[:5]:
        print(line)

    if spector == "neurons":
        original_output = (not vs_org) or (vs_org and change_type == "v2t")
        visualize_neurons(
            original_sorted_vals,
            typo_sorted_vals,
            splited_sorted_vals,
            original_output=original_output,
        )

    elif spector == "heads":
        if attn_out == "original":
            visualize_attentions(original_sorted_vals)
        elif attn_out == "typo":
            visualize_attentions(typo_sorted_vals)
        elif attn_out == "splited":
            visualize_attentions(splited_sorted_vals)
