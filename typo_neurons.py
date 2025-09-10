import argparse
import json
import os
import pickle
import random

import torch
from tqdm import tqdm

from utils import add_typo_to_data, get_rank, load_model, make_prompt, seed_everything
from visualize import visualize_neurons


class OutputInspector:
    def __init__(self, targetLayer):
        self.layerOutputs = []
        self.featureHandle = targetLayer.register_forward_hook(self.feature)

    def feature(self, model, input, output):
        self.layerOutputs.append(output.detach().cpu())

    def release(self):
        self.featureHandle.remove()


def get_acts(model, input_ids):
    model.eval()
    with torch.no_grad():
        if (
            "GemmaForCausalLM" in str(type(model))
            or "LlamaForCausalLM" in str(type(model))
            or "Gemma2ForCausalLM" in str(type(model))
            or "Qwen2ForCausalLM" in str(type(model))
        ):
            actInspectors = [
                OutputInspector(layer.mlp.act_fn) for layer in model.model.layers
            ]
        elif "GPTNeoXForCausalLM" in str(type(model)):
            actInspectors = [
                OutputInspector(layer.mlp.act) for layer in model.gpt_neox.layers
            ]
        elif "PhiForCausalLM" in str(type(model)):
            actInspectors = [
                OutputInspector(layer.mlp.activation_fn) for layer in model.model.layers
            ]
        else:
            print("model is not supported!")

        input_ids = input_ids.to(model.device)

        _ = model(input_ids, use_cache=False)

        for actInspector in actInspectors:
            actInspector.release()

        acts = torch.cat(
            [
                torch.cat(actInspector.layerOutputs, dim=1)
                for actInspector in actInspectors
            ],
            dim=0,
        ).transpose(0, 1)

    return acts


def get_averaged_act(data, model, tokenizer, typo_num=1, use_data_typo=False):

    original_acts = None
    typo_acts = None
    splited_acts = None

    original_total_points = 0
    variant_total_points = 0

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

        oa = []
        acts = get_acts(model, original_inputs)
        for s, ori_e in zip(line["start_index"], line["original_end_index"]):
            original_total_points += ori_e - s
            oa.append(acts[s:ori_e])
        original_total_points -= line["word_start_index"]
        oa.append(acts[line["word_start_index"] :])
        oa = torch.concatenate(oa, dim=0).sum(dim=0)
        if original_acts is None:
            original_acts = oa
        else:
            original_acts += oa

        ta = []
        acts = get_acts(model, typo_inputs)
        for s, var_e in zip(line["start_index"], line["variant_end_index"]):
            variant_total_points += var_e - s
            ta.append(acts[s:var_e])
        variant_total_points -= line["word_start_index"]
        ta.append(acts[line["word_start_index"] :])
        ta = torch.concatenate(ta, dim=0).sum(dim=0)
        if typo_acts is None:
            typo_acts = ta
        else:
            typo_acts += ta

        sa = []
        acts = get_acts(model, splited_inputs)
        for s, var_e in zip(line["start_index"], line["variant_end_index"]):
            sa.append(acts[s:var_e])
        sa.append(acts[line["word_start_index"] :])
        sa = torch.concatenate(sa, dim=0).sum(dim=0)
        if splited_acts is None:
            splited_acts = sa
        else:
            splited_acts += sa

    original_acts /= original_total_points
    typo_acts /= variant_total_points
    splited_acts /= variant_total_points

    return original_acts, typo_acts, splited_acts


def find_neurons(data, model, tokenizer, vs_org=False, typo_num=1, use_data_typo=False):
    original_acts, typo_acts, splited_acts = get_averaged_act(
        data, model, tokenizer, typo_num=typo_num, use_data_typo=use_data_typo
    )

    original_sorted_neurons = get_rank(original_acts, [typo_acts, splited_acts])

    sub_acts = original_acts if vs_org else [original_acts, splited_acts]
    typo_sorted_neurons = get_rank(typo_acts, sub_acts)

    sub_acts = original_acts if vs_org else [original_acts, typo_acts]
    splited_sorted_neurons = get_rank(splited_acts, sub_acts)
    return original_sorted_neurons, typo_sorted_neurons, splited_sorted_neurons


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

    original_sorted_neurons, typo_sorted_neurons, splited_sorted_neurons = find_neurons(
        dataset,
        model,
        tokenizer,
        vs_org=args.vs_org,
        typo_num=args.typo_num,
        use_data_typo=args.use_data_typo,
    )

    if not os.path.exists(f"./outputs/neurons/{args.model_name.split('/')[-1]}"):
        os.makedirs(f"./outputs/neurons/{args.model_name.split('/')[-1]}")
    if args.output_name is None:
        output_file = f"./outputs/neurons/{args.model_name.split('/')[-1]}/{args.data_size}_Num{args.typo_num}_{data_type}.pkl"
    else:
        output_file = f"./outputs/neurons/{args.output_name}.pkl"
    with open(output_file, "wb") as f:
        pickle.dump(
            [original_sorted_neurons, typo_sorted_neurons, splited_sorted_neurons], f
        )

    print("original")
    for line in original_sorted_neurons[:5]:
        print(line)
    print("typo")
    for line in typo_sorted_neurons[:5]:
        print(line)
    print("split")
    for line in splited_sorted_neurons[:5]:
        print(line)

    if not args.non_visualize:
        visualize_neurons(
            original_sorted_neurons,
            typo_sorted_neurons,
            splited_sorted_neurons,
            original_output=True,
        )
