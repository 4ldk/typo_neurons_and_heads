import argparse
import json
import os
import pickle
import random

import torch
from tqdm import tqdm

from utils import add_typo_to_data, get_rank, load_model, make_prompt, seed_everything


class AttentionInspector:
    def __init__(self, targetLayer):
        self.attention_weights = []
        self.featureHandle = targetLayer.register_forward_hook(self.feature)

    def feature(self, model, input, output):
        self.attention_weights.append(output[1].detach().cpu())

    def release(self):
        self.featureHandle.remove()


def get_uni_distribution(x):
    row_values = row_values = 1 / torch.arange(1, x.shape[-1] + 1, dtype=torch.float32)
    matrix = row_values.unsqueeze(1).expand_as(x)
    distribution = torch.tril(matrix)
    return distribution


def get_entropy(attention_map):

    entropy = -torch.sum(attention_map * torch.log2(attention_map + 1e-9), dim=-1)

    uni_dist = get_uni_distribution(attention_map)
    uni_entropy = -torch.sum(uni_dist * torch.log2(uni_dist + 1e-9), dim=-1)

    normed_entropy = (entropy + 1e-9) / (uni_entropy + 1e-9)
    score = 1 - normed_entropy

    return score.mean(dim=-1)


def get_attn(model, input_ids):
    model.eval()
    with torch.no_grad():
        if (
            "GemmaForCausalLM" in str(type(model))
            or "LlamaForCausalLM" in str(type(model))
            or "Gemma2ForCausalLM" in str(type(model))
            or "Qwen2ForCausalLM" in str(type(model))
        ):
            AttnInspectors = [
                AttentionInspector(layer.self_attn) for layer in model.model.layers
            ]
        elif "GPTNeoXForCausalLM" in str(type(model)):  # 未検証
            AttnInspectors = [
                AttentionInspector(layer.self_attn) for layer in model.gpt_neox.layers
            ]
        elif "PhiForCausalLM" in str(type(model)):  # 未検証
            AttnInspectors = [
                AttentionInspector(layer.self_attn) for layer in model.model.layers
            ]
        else:
            print("model is not supported!")

        input_ids = input_ids.to(model.device)
        _ = model(input_ids, output_attentions=True, use_cache=False)

        for actInspector in AttnInspectors:
            actInspector.release()
        attn = torch.cat(
            [
                torch.cat(AttnInspector.attention_weights, dim=1)
                for AttnInspector in AttnInspectors
            ],
            dim=0,
        )

    return attn


def get_entropies(data, model, tokenizer, typo_num=1, use_data_typo=False):

    original_entropy = None
    typo_entropy = None
    splited_entropy = None

    for line in tqdm(data):
        line = add_typo_to_data(
            line,
            tokenizer,
            typo_type="insert_char",
            typo_num=typo_num,
            use_data_typo=use_data_typo,
        )
        original_inputs = make_prompt(
            line["original_ids"], tokenizer, word=line["word"]
        )
        typo_inputs = make_prompt(line["typo_ids"], tokenizer, word=line["word"])
        splited_inputs = make_prompt(line["splited_ids"], tokenizer, word=line["word"])

        o_attn = get_attn(model, original_inputs)
        o_ent = get_entropy(o_attn)
        if original_entropy is None:
            original_entropy = o_ent
        else:
            original_entropy += o_ent

        t_attn = get_attn(model, typo_inputs)
        t_ent = get_entropy(t_attn)
        if typo_entropy is None:
            typo_entropy = t_ent
        else:
            typo_entropy += t_ent

        s_attn = get_attn(model, splited_inputs)
        s_ent = get_entropy(s_attn)
        if splited_entropy is None:
            splited_entropy = s_ent
        else:
            splited_entropy += s_ent

    return (
        original_entropy / len(data),
        typo_entropy / len(data),
        splited_entropy / len(data),
    )


def find_attn(data, model, tokenizer, vs_org=False, typo_num=1, use_data_typo=False):
    original_attn, typo_attn, splited_attn = get_entropies(
        data, model, tokenizer, typo_num=typo_num, use_data_typo=use_data_typo
    )

    original_sorted_attn = get_rank(original_attn, [typo_attn, splited_attn])

    sub_attn = original_attn if vs_org else [original_attn, splited_attn]
    typo_sorted_attn = get_rank(typo_attn, sub_attn)

    sub_attn = original_attn if vs_org else [original_attn, typo_attn]
    splited_sorted_attn = get_rank(splited_attn, sub_attn)
    return original_sorted_attn, typo_sorted_attn, splited_sorted_attn


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", default="google/gemma-2-2b")
    parser.add_argument("--data_path", default="./data/gemma-2-2b/meaning_dataset.json")
    parser.add_argument("--data_size", type=int, default=100)
    parser.add_argument("--typo_num", type=int, default=1)
    parser.add_argument("--vs_org", action="store_true")
    parser.add_argument("--non_visualize", action="store_true")
    parser.add_argument("--dataset_shaffle", action="store_true")
    parser.add_argument("--use_data_typo", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_name", type=str, default=None)

    args = parser.parse_args()
    seed_everything(args.seed)
    with open(args.data_path) as f:
        dataset = json.load(f)

    data_type = "VsOrg" if args.vs_org else "3Cmp"
    tokenizer, model = load_model(args.model_name)
    model.eval()

    if args.dataset_shaffle:
        dataset = random.sample(dataset, args.data_size)
    else:
        dataset = dataset[: args.data_size]

    original_sorted_attn, typo_sorted_attn, splited_sorted_attn = find_attn(
        dataset,
        model,
        tokenizer,
        vs_org=args.vs_org,
        typo_num=args.typo_num,
        use_data_typo=args.use_data_typo,
    )

    if not os.path.exists(f"./outputs/heads/{args.model_name.split('/')[-1]}"):
        os.makedirs(f"./outputs/heads/{args.model_name.split('/')[-1]}")
    if args.output_name is None:
        output_file = f"./outputs/heads/{args.model_name.split('/')[-1]}/{args.data_size}_Num{args.typo_num}_{data_type}.pkl"
    else:
        output_file = f"./outputs/heads/{args.output_name}.pkl"
    with open(output_file, "wb") as f:
        pickle.dump([original_sorted_attn, typo_sorted_attn, splited_sorted_attn], f)

    print("original")
    for line in original_sorted_attn[:5]:
        print(line)
    print("typo")
    for line in typo_sorted_attn[:5]:
        print(line)
    print("split")
    for line in splited_sorted_attn[:5]:
        print(line)

    print(sum([attn["diff"] for attn in typo_sorted_attn]) / len(typo_sorted_attn))
    print(max([attn["diff"] for attn in typo_sorted_attn]))
    print(min([attn["diff"] for attn in typo_sorted_attn]))
