import math
import pickle

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from matplotlib.colors import TwoSlopeNorm
from scipy.interpolate import interp1d


def visualize_neurons(num_1, num_16):

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    for neurons, line, color, label in num_1:
        diff = [neurons[r]["diff"] for r in range(len(neurons))]
        rank = 1 - (np.array(range(len(neurons))) / len(neurons))
        axes[0, 0].plot(rank, diff, line, c=color, label=label, linewidth=3)

    axes[0, 0].set_xlabel("Rank of neurons over Δn", fontsize=24)
    axes[0, 0].set_ylabel("Δn", fontsize=24)
    axes[0, 0].legend(fontsize=20)
    axes[0, 0].tick_params(axis="both", labelsize=24)

    for neurons, line, color, label in num_1:
        maxLayerNum = max([neuron["position"][0] for neuron in neurons])
        size = int(len(neurons) * 0.005)
        xs = [i / maxLayerNum for i in range(maxLayerNum + 1)]
        ys = [0] * (maxLayerNum + 1)
        for neuron in neurons[:size]:
            if neuron["diff"] < 0:
                continue
            layerPosition = neuron["position"][0] / maxLayerNum
            ys[xs.index(layerPosition)] += 1
        ys = np.array(ys) / len(neurons) * 100
        axes[1, 0].plot(xs, ys, line, c=color, linewidth=3, markersize=3.0, label=label)

    axes[1, 0].set_xlabel("Relative Layer Position", fontsize=24)
    axes[1, 0].set_ylabel("Percentage of Neurons", fontsize=24)
    axes[1, 0].legend(fontsize=20)
    axes[1, 0].tick_params(axis="both", labelsize=24)

    for neurons, line, color, label in num_16:
        diff = [neurons[r]["diff"] for r in range(len(neurons))]
        rank = 1 - (np.array(range(len(neurons))) / len(neurons))
        axes[0, 1].plot(rank, diff, line, c=color, label=label, linewidth=3)

    axes[0, 1].set_xlabel("Rank of neurons over Δn", fontsize=24)
    axes[0, 1].set_ylabel("Δn", fontsize=24)
    axes[0, 1].legend(fontsize=20)
    axes[0, 1].tick_params(axis="both", labelsize=24)

    for neurons, line, color, label in num_16:
        maxLayerNum = max([neuron["position"][0] for neuron in neurons])
        size = int(len(neurons) * 0.005)
        xs = [i / maxLayerNum for i in range(maxLayerNum + 1)]
        ys = [0] * (maxLayerNum + 1)
        for neuron in neurons[:size]:
            if neuron["diff"] < 0:
                continue
            layerPosition = neuron["position"][0] / maxLayerNum
            ys[xs.index(layerPosition)] += 1
        ys = np.array(ys) / len(neurons) * 100
        axes[1, 1].plot(xs, ys, line, c=color, linewidth=3, markersize=3.0, label=label)

    axes[1, 1].set_xlabel("Relative Layer Position", fontsize=24)
    axes[1, 1].set_ylabel("Percentage of Neurons", fontsize=24)
    axes[1, 1].legend(fontsize=20, loc="upper right", bbox_to_anchor=(0.9, 1.0))
    axes[1, 1].tick_params(axis="both", labelsize=24)

    fig.text(0.30, 0.04, r"$t=1$", ha="center", fontsize=24)
    fig.text(0.80, 0.04, r"$t=16$", ha="center", fontsize=24)
    plt.tight_layout(rect=[0, 0.05, 1, 0.95])

    plt.show()


def interpolate_zero_crossings(x, y):
    x = np.array(x)
    y = np.array(y)
    f = interp1d(x, y, kind="linear", fill_value="extrapolate")
    dense_x = np.linspace(x.min(), x.max(), 1000)
    dense_y = f(dense_x)
    return dense_x, dense_y


def visualize_neurons_diff(*args):

    fig, ax = plt.subplots()
    for neurons_A, neurons_B, line, color, label in args:
        maxLayerNum = max([neuron["position"][0] for neuron in neurons_A])
        size = int(len(neurons_A) * 0.005)
        xs = [i / maxLayerNum for i in range(maxLayerNum + 1)]
        ys_A = [0] * (maxLayerNum + 1)
        for neuron in neurons_A[:size]:
            if neuron["diff"] < 0:
                continue
            layerPosition = neuron["position"][0] / maxLayerNum
            ys_A[xs.index(layerPosition)] += 1
        ys_B = [0] * (maxLayerNum + 1)
        for neuron in neurons_B[:size]:
            if neuron["diff"] < 0:
                continue
            layerPosition = neuron["position"][0] / maxLayerNum
            ys_B[xs.index(layerPosition)] += 1

        ys = (np.array(ys_A) - np.array(ys_B)) / len(neurons_A) * 100
        xs, ys = interpolate_zero_crossings(xs, ys)
        ax.plot(xs, ys, line, c=color, linewidth=6, markersize=3.0, label=label)
        ax.fill_between(xs, ys, 0, where=(ys > 0), color="pink", alpha=0.3)
        ax.fill_between(xs, ys, 0, where=(ys < 0), color="gray", alpha=0.3)

    ax.axhline(0, color="black", linestyle="-", linewidth=3)
    ax.text(0.4, 0.0035, "Activated \n  when not damaged", color="red", fontsize=36)
    ax.text(0.2, -0.008, "Activated \n  when damaged", color="black", fontsize=36)

    ax.legend(fontsize=36)
    ax.set_xlabel("Relative Layer Position", fontsize=36)
    ax.set_ylabel("Percentage of Neurons", fontsize=36)
    ax.tick_params(axis="both", labelsize=36)
    plt.show()


def visualize_attentions(num_1, num_16):

    fig, axes = plt.subplots(2, 3, figsize=(10, 8))
    for i, neurons_sets in enumerate((num_1, num_16)):
        for j, (heads, _, _, label) in enumerate(neurons_sets):

            pos_in_layer = [s_v["position"][1] for s_v in heads]
            head = max(pos_in_layer) + 1
            attn_map = torch.zeros(len(heads) // head, head)
            for s_a in heads:
                attn_map[s_a["position"][0], s_a["position"][1]] = s_a["diff"]

            sns.heatmap(
                attn_map,
                ax=axes[i, j],
                cmap="coolwarm",
                xticklabels=True,
                yticklabels=True,
                vmin=attn_map.min(),
                vmax=-attn_map.min(),
                center=0,
                cbar_kws={"shrink": 0.8},
            )
            axes[i, j].invert_yaxis()

            digit = 1 - int(
                math.log10(min(abs(attn_map.min().item()), abs(attn_map.max().item())))
            )
            min_ticks = round(attn_map.min().item() + 0.1**digit, digit)
            max_ticks = round(attn_map.max().item() - 0.1**digit, digit)
            if min_ticks == 0:
                min_ticks = round(attn_map.min().item() + 0.1 ** (digit + 1), digit + 1)
            if max_ticks == 0:
                max_ticks = round(attn_map.max().item() - 0.1 ** (digit + 1), digit + 1)

            colorbar = axes[i, j].collections[0].colorbar
            colorbar.set_ticks([min_ticks, 0, max_ticks, -min_ticks])
            colorbar.set_ticklabels(
                [f"{min_ticks}", "0", f"{max_ticks}", f"{-min_ticks}"]
            )
            colorbar.ax.tick_params(labelsize=18)

            if i == 1:
                axes[i, j].set_xlabel("Head", fontsize=18)
            if j == 0:
                axes[i, j].set_ylabel("Layer", fontsize=18)

            axes[i, j].set_xticks(range(0, attn_map.shape[1], 3))
            axes[i, j].set_xticklabels(
                range(0, attn_map.shape[1], 3), rotation=0, ha="right"
            )

            axes[i, j].set_yticks(range(1, attn_map.shape[0] + 1, 4))
            axes[i, j].set_yticklabels(range(1, attn_map.shape[0] + 1, 4))

            axes[i, j].tick_params(axis="both", labelsize=18)
    plt.show()


if __name__ == "__main__":

    data_size = 5000
    data = ["neurons", "heads"][0]

    """
    file = f"./outputs/{data}/gemma-2-2b/{data_size}_Num1_3Cmp.pkl"
    with open(file, "rb") as f:
        _, data_2b_num1, _ = pickle.load(f)

    file = f"./outputs/{data}/gemma-2-9b/{data_size}_Num1_3Cmp.pkl"
    with open(file, "rb") as f:
        _, data_9b_num1, _ = pickle.load(f)

    file = f"./outputs/{data}/gemma-2-27b/{data_size}_Num1_3Cmp.pkl"
    with open(file, "rb") as f:
        _, data_27b_num1, _ = pickle.load(f)

    file = f"./outputs/{data}/gemma-2-2b/{data_size}_Num16_3Cmp.pkl"
    with open(file, "rb") as f:
        _, data_2b_num16, _ = pickle.load(f)

    file = f"./outputs/{data}/gemma-2-9b/{data_size}_Num16_3Cmp.pkl"
    with open(file, "rb") as f:
        _, data_9b_num16, _ = pickle.load(f)

    file = f"./outputs/{data}/gemma-2-27b/{data_size}_Num16_3Cmp.pkl"
    with open(file, "rb") as f:
        _, data_27b_num16, _ = pickle.load(f)

    num_1 = (
        (data_2b_num1, "-", "blue", "2b"),
        (data_9b_num1, "--", "green", "9b"),
        (data_27b_num1, "-.", "orange", "27b"),
    )
    num_16 = (
        (data_2b_num16, "-", "blue", "2b"),
        (data_9b_num16, "--", "green", "9b"),
        (data_27b_num16, "-.", "orange", "27b"),
    )

    if data == "neurons":
        visualize_neurons(num_1, num_16)
    else:
        visualize_attentions(num_1, num_16)

    """
    file = "./outputs/neurons/gemma-2-2b/100_Num1_3Cmp_correct.pkl"
    with open(file, "rb") as f:
        _, neurons_2b_cor, _ = pickle.load(f)
    file = "./outputs/neurons/gemma-2-2b/100_Num1_3Cmp_incorrect.pkl"
    with open(file, "rb") as f:
        _, neurons_2b_incor, _ = pickle.load(f)

    file = "./outputs/neurons/gemma-2-9b/100_Num1_3Cmp_correct.pkl"
    with open(file, "rb") as f:
        _, neurons_9b_cor, _ = pickle.load(f)
    file = "./outputs/neurons/gemma-2-9b/100_Num1_3Cmp_incorrect.pkl"
    with open(file, "rb") as f:
        _, neurons_9b_incor, _ = pickle.load(f)

    visualize_neurons_diff(
        (neurons_2b_cor, neurons_2b_incor, "-", "blue", "2b"),
        (neurons_9b_cor, neurons_9b_incor, "--", "green", "9b"),
    )
    # """
