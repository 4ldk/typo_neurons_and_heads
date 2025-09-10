import argparse
import json

import joblib
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoConfig

from utils import load_model, seed_everything

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def hidden_to_prob(h, lm_head):
    logits = lm_head(h)
    return F.softmax(logits, dim=-1)


def js_distance(p, q, eps=1e-12):
    p = p.clamp_min(eps)
    q = q.clamp_min(eps)
    m = 0.5 * (p + q)
    kl_pm = (p * (p.log() - m.log())).sum(-1)
    kl_qm = (q * (q.log() - m.log())).sum(-1)
    return torch.sqrt(0.5 * (kl_pm + kl_qm))


def compute_js_stats_per_data(orig_hidden, typo_diff, typo_correct, lm_head, device):
    n_data, t_max, _ = typo_diff.shape
    stats = []

    lm_head = lm_head.to(device).eval()
    orig_hidden = orig_hidden.to(device)
    typo_diff = typo_diff.to(device)
    typo_correct = typo_correct.to(torch.bool)

    for idx in tqdm(range(n_data)):
        h_orig = orig_hidden[idx]
        h_typos = h_orig + typo_diff[idx]
        h_stacked = torch.cat([h_orig[None, :], h_typos], 0)

        probs = hidden_to_prob(h_stacked.to(device), lm_head)
        p = probs[0]
        q = probs[1:]

        dist = js_distance(p, q).cpu()
        correct_mask = typo_correct[idx]

        mean_all = float(dist.mean())
        mean_corr = float(dist[correct_mask].mean()) if correct_mask.any() else None
        mean_inc = float(dist[~correct_mask].mean()) if (~correct_mask).any() else None

        stats.append(
            {
                "data_id": int(idx),
                "num_typo": int(q.size(0)),
                "mean_js_all": mean_all,
                "mean_js_correct": mean_corr,
                "mean_js_incorrect": mean_inc,
            }
        )
    return stats


def aggregate_global(stats):
    all_vals, corr_vals, inc_vals = [], [], []
    for d in stats:
        all_vals.append(d["mean_js_all"])
        if d["mean_js_correct"] is not None:
            corr_vals.append(d["mean_js_correct"])
        if d["mean_js_incorrect"] is not None:
            inc_vals.append(d["mean_js_incorrect"])

    return {
        "N_data": len(stats),
        "JS_all_mean": float(np.mean(all_vals)) if all_vals else None,
        "JS_corr_mean": float(np.mean(corr_vals)) if corr_vals else None,
        "JS_incorr_mean": float(np.mean(inc_vals)) if inc_vals else None,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", default="google/gemma-2-2b")
    parser.add_argument("--data_path", default="./data/gemma-2-2b/meaning_dataset.json")
    parser.add_argument("--data_size", type=int, default=5000)
    parser.add_argument("--typo_num", type=int, default=1)
    parser.add_argument("--layer", type=int, default=-1)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    seed_everything(args.seed)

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
    original_hidden = torch.from_numpy(var_data["original"]["logits"])
    typo_hidden_diff = torch.from_numpy(var_data["typo"]["logits"])
    typo_correct = torch.from_numpy(var_data["typo"]["correct"])

    typo_hidden_diff_flat = typo_hidden_diff.reshape(-1, typo_hidden_diff.shape[-1])
    typo_hidden = (typo_hidden_diff + original_hidden[:, None, :]).reshape(
        -1, typo_hidden_diff.shape[-1]
    )

    tokenizer, model = load_model(args.model_name)
    lm_head = model.get_output_embeddings()

    per_data = compute_js_stats_per_data(
        original_hidden, typo_hidden_diff, typo_correct, lm_head, device
    )
    global_sum = aggregate_global(per_data)

    print(
        json.dumps({"global": global_sum, "per_data_sample": per_data[-5:]}, indent=2)
    )
