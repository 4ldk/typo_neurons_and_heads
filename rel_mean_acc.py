import argparse
import json

import joblib
import numpy as np
import torch
from matplotlib import pyplot as plt
from scipy.stats import pearsonr, spearmanr
from tqdm import tqdm
from transformers import AutoConfig

from utils import load_model

hide_progress_bar = False


def count_extreme_dims_per_sample(data, selected_dims, percentile=99.9):
    abs_data = np.abs(data)
    thresholds = np.percentile(abs_data, percentile, axis=0)

    sample_counts = np.zeros(data.shape[0], dtype=int)
    for d in selected_dims:
        idxs = np.where(abs_data[:, d] > thresholds[d])[0]
        sample_counts[idxs] += 1

    return sample_counts


def compute_accuracy(gold_words, logits, model, sample_extreme_counts, batch_size=500):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()

    with torch.no_grad():
        lm_head = model.get_output_embeddings()
    lm_head = lm_head.to(device)

    N_data, N_typos, _ = logits.shape
    flat_size = N_data * N_typos

    typo_h = torch.from_numpy(logits.reshape(-1, logits.shape[-1]))
    pred_ids = np.empty(flat_size, dtype=int)
    for start in tqdm(range(0, flat_size, batch_size), disable=hide_progress_bar):
        end = min(start + batch_size, flat_size)
        h_batch = typo_h[start:end].to(device)
        with torch.no_grad():
            logits_batch = lm_head(h_batch)
        batch_preds = torch.argmax(logits_batch, dim=1).cpu().numpy()
        pred_ids[start:end] = batch_preds
        del h_batch, logits_batch
        torch.cuda.empty_cache()

    all_idxs = np.arange(flat_size)
    heavy_idxs = all_idxs[sample_extreme_counts > 0]
    nonheavy_idxs = all_idxs[sample_extreme_counts == 0]
    gold_words_flat = np.repeat(gold_words, N_typos)

    def decode_token(tok_id):
        token = tokenizer._convert_id_to_token(tok_id)
        for pfx in ("Ġ", "##"):
            if token.startswith(pfx):
                token = token[len(pfx) :]
        return token.lower()

    pred_tokens = [decode_token(i) for i in pred_ids]
    gold_tokens = [w.lower() for w in gold_words_flat]

    def is_match(pred, gold):
        return pred == gold[: len(pred)]

    def accuracy(idxs):
        correct = sum(is_match(pred_tokens[i], gold_tokens[i]) for i in idxs)
        return correct / len(idxs)

    return {
        "overall_accuracy": accuracy(all_idxs),
        "heavy_accuracy": accuracy(heavy_idxs),
        "nonheavy_accuracy": accuracy(nonheavy_idxs),
    }


def mean_relative_change_all(orig, diff):
    rel = np.abs(diff) / (np.abs(orig[:, None, :]) + 1e-9)
    return np.mean(rel, axis=2)


def analyze_relchange_vs_accuracy(
    model,
    tokenizer,
    original_hidden,
    typo_hidden_diff,
    gold_words,
    batch_size=500,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    lm_head = model.get_output_embeddings().to(device)

    hidden_t = original_hidden[:, None, :] + typo_hidden_diff
    N_data, N_typos, D = hidden_t.shape
    flat_size = N_data * N_typos

    rel_change = mean_relative_change_all(original_hidden, typo_hidden_diff)
    rel_flat = rel_change.ravel()

    typo_h = torch.tensor(hidden_t.reshape(-1, D), dtype=torch.float32, device=device)
    pred_ids = np.empty(flat_size, dtype=int)
    for start in tqdm(range(0, flat_size, batch_size), disable=hide_progress_bar):
        end = min(start + batch_size, flat_size)
        h_batch = typo_h[start:end]
        with torch.no_grad():
            logits_batch = lm_head(h_batch)
        batch_preds = logits_batch.argmax(dim=1).cpu().numpy()
        pred_ids[start:end] = batch_preds
        del h_batch, logits_batch
        torch.cuda.empty_cache()

    gold_words_flat = np.repeat(gold_words, N_typos)

    def decode_token(tok_id):
        token = tokenizer._convert_id_to_token(int(tok_id))
        for pfx in ("Ġ", "##"):
            if token.startswith(pfx):
                token = token[len(pfx) :]
        return token.lower()

    pred_tokens = [decode_token(i) for i in pred_ids]
    gold_tokens = [w.lower() for w in gold_words_flat]

    def is_match(pred, gold):
        return pred == gold[: len(pred)]

    correct = np.array(
        [is_match(p, g) for p, g in zip(pred_tokens, gold_tokens)], dtype=bool
    )

    mean_corr = rel_flat[correct].mean()
    mean_incorr = rel_flat[~correct].mean()
    pearson_r, _ = pearsonr(rel_flat, correct.astype(float))
    spearman_r, _ = spearmanr(rel_flat, correct.astype(float))

    print(f"Total pairs:       {flat_size}")
    print(f"Overall accuracy:  {correct.mean():.4f}")
    print(f"Mean relΔ (correct):   {mean_corr:.6f}")
    print(f"Mean relΔ (incorrect): {mean_incorr:.6f}")
    print(f"Pearson r: {pearson_r:.4f}, Spearman r: {spearman_r:.4f}")

    bins = np.linspace(
        min(np.log10(rel_flat)), np.percentile(np.log10(rel_flat), 100), 40
    )
    plt.figure(figsize=(10, 5))
    plt.hist(
        np.log10(rel_flat[correct]), bins=bins, density=True, alpha=0.6, label="Correct"
    )
    plt.hist(
        np.log10(rel_flat[~correct]),
        bins=bins,
        density=True,
        alpha=0.6,
        label="Incorrect",
    )
    plt.xlabel("Mean Relative Change(Log)")
    plt.ylabel("Density")
    plt.title("Distribution of Mean Relative Change\n(Correct vs Incorrect)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("./outputs/rel_acc_log_qwen.png", dpi=300, bbox_inches="tight")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", default="google/gemma-2-2b")
    parser.add_argument("--data_path", default="./data/gemma-2-2b/meaning_dataset.json")
    parser.add_argument("--use_data_typo", action="store_true")
    parser.add_argument("--data_size", type=int, default=5000)
    parser.add_argument("--typo_num", type=int, default=1)
    parser.add_argument("--layer", type=int, default=-1)
    parser.add_argument("--iter", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--percentile", type=float, default=99.9)

    args = parser.parse_args()

    if args.layer == -1:
        max_layer = AutoConfig.from_pretrained(args.model_name).num_hidden_layers
        layer = max_layer
    else:
        layer = args.layer
    with open(
        f"./outputs/var_data_{args.model_name.split('/')[-1]}_{args.typo_num}_{layer}.pkl.bz2",
        "rb",
    ) as f:
        var_data = joblib.load(f)

    originals = var_data["original"]
    typos = var_data["typo"]

    typo_logits = typos["logits"]
    typo_logits_flat = typo_logits.reshape(-1, typo_logits.shape[-1])

    ranks = np.argsort(np.std(typo_logits_flat, axis=0))
    top_dims = np.argsort(ranks)[:30]
    bottom_dims = np.argsort(ranks)[-30:]
    selected_dims = np.concatenate([top_dims, bottom_dims])

    sample_extreme_counts = count_extreme_dims_per_sample(
        data=typo_logits_flat,
        selected_dims=np.argsort(ranks),
        percentile=args.percentile,
    )

    tokenizer, model = load_model(args.model_name)
    with open(args.data_path) as f:
        dataset = json.load(f)
    dataset = dataset[: args.data_size]
    first_token_ids = [
        tokenizer.encode(line["word"], add_special_tokens=False)[0] for line in dataset
    ]
    correct_ids = np.array(first_token_ids)

    results = compute_accuracy(
        gold_words=[line["word"] for line in dataset],
        logits=typos["logits"] + originals["logits"][:, None, :],
        model=model,
        sample_extreme_counts=sample_extreme_counts,
    )

    print(f"Overall accuracy:      {results['overall_accuracy']:.4f}")
    print(f"Heavy-event accuracy:   {results['heavy_accuracy']:.4f}")
    print(f"Non-heavy-event accuracy:{results['nonheavy_accuracy']:.4f}")
    # """
    analyze_relchange_vs_accuracy(
        model,
        tokenizer,
        originals["logits"],
        typos["logits"],
        [line["word"] for line in dataset],
    )
