import argparse
import json
import os
import random

import torch
from tqdm import tqdm

from get_original_dataset import get_original_dataset
from utils import LLM, add_typo_to_data, load_model, make_prompt, seed_everything


def name_check(text, names):
    for name in names:
        if name in text:
            return True
    return False


def custom_json_dump(data, file_path, list_keys=[]):

    entry_str = json.dumps(data, indent=2)
    delete_n = False

    out = ""
    for e in entry_str.split("\n"):
        if name_check(e, list_keys):
            out += e
            delete_n = True
        elif delete_n:
            if "]" in e:
                out = out[:-1]
                out += e.replace(" ", "") + "\n"
                delete_n = False
            else:
                out += e.replace(" ", "") + " "
        else:
            out += e + "\n"
    with open(file_path, "w") as f:
        f.write(out)


def rank_list(lst):
    sorted_lst = sorted(lst, reverse=True)
    return [sorted_lst.index(x) + 1 for x in lst]


def create_dataset(llm, threshold=0):
    if not os.path.isfile("./data/original_data.json"):
        get_original_dataset()
    with open("./data/original_data.json") as f:
        original_dataset = json.load(f)

    dataset = []
    prompt_ids = tokenizer(
        "Q. What is the word that means the following?\n", return_tensors="pt"
    )["input_ids"][0]
    for original_data in tqdm(original_dataset):
        word = original_data["word"]
        meaning = original_data["meaning"]

        prompt = (
            f"Q. What is the word that means the following?\n{meaning}\nA. That is '"
        )
        inputs = tokenizer(prompt, return_tensors="pt")
        input_ids = inputs["input_ids"]

        with torch.no_grad():
            output_word = llm.generate_word(input_ids)

        if word.lower() == output_word.lower():

            output_tokens = tokenizer(
                word, return_tensors="pt", add_special_tokens=False
            )
            output_ids = output_tokens["input_ids"]
            prob = llm.get_prob(input_ids, output_ids)
            if prob >= threshold:
                meaning_tokens = tokenizer(
                    meaning, return_tensors="pt", add_special_tokens=False
                )
                meaning_ids = meaning_tokens["input_ids"][0]
                meaning_range = [
                    prompt_ids.size(0),
                    prompt_ids.size(0) + meaning_ids.size(0),
                ]
                importance = llm.get_importance(input_ids, output_ids)
                importance = importance[meaning_range[0] : meaning_range[1]]
                importance_rank = rank_list(importance)

                data = {
                    "id": len(dataset),
                    "word": word,
                    "meaning": meaning,
                    "prob": prob,
                    "meaning_ids": meaning_ids.tolist(),
                    "importance": importance,
                    "importance_rank": importance_rank,
                }
                dataset.append(data)
                tqdm.write(f"{len(dataset)}. {word}: {meaning}")

    return dataset


def extract_dataset(
    dataset,
    num=100,
    method="top",
    llm=None,
    typo_num=None,
    get_random=False,
    save_typo=False,
):
    if get_random:
        dataset = random.sample(dataset, k=len(dataset))

    if method == "top":
        output_dataset = dataset[:num]
        rest_dataset = dataset[num:]
    elif method == "bottom":
        output_dataset = dataset[-num:]
        rest_dataset = dataset[:-num]
    elif method in ["correct", "incorrect"]:
        output_dataset = []
        rest_dataset = []
        all_rest = False
        bar = tqdm(dataset)
        for data in bar:
            if all_rest:
                rest_dataset.append(data)
            else:
                typo_data = add_typo_to_data(
                    data, llm.tokenizer, "insert_char", typo_num=typo_num
                )
                typo_inputs = make_prompt(typo_data["typo_ids"], llm.tokenizer)
                output_word = llm.generate_word(typo_inputs)
                correct = typo_data["word"].lower() == output_word.lower()
                if save_typo:
                    data["typo_ids"] = typo_data["typo_ids"]
                    data["splited_ids"] = typo_data["splited_ids"]
                    data["variant_end_index"] = typo_data["variant_end_index"]
                if (method == "correct" and correct) or (
                    method == "incorrect" and not correct
                ):
                    output_dataset.append(data)
                    if len(output_dataset) >= num:
                        all_rest = True
                else:
                    rest_dataset.append(data)
            bar.set_postfix_str(f"Got Data: {len(output_dataset)}/{num}")

    else:
        print("model is not supported!")
        exit(1)

    output_dataset = sorted(output_dataset, key=lambda x: x["prob"], reverse=True)
    rest_dataset = sorted(rest_dataset, key=lambda x: x["prob"], reverse=True)
    return output_dataset, rest_dataset


def save(dataset, path):
    list_keys = ["meaning_ids", "importance", "importance_rank"]
    if "typo_ids" in dataset[0].keys():
        list_keys.append("typo_ids")
    if "splited_ids" in dataset[0].keys():
        list_keys.append("splited_ids")
    if "variant_end_index" in dataset[0].keys():
        list_keys.append("variant_end_index")
    custom_json_dump(dataset, path, list_keys=list_keys)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", default="google/gemma-2-2b")
    parser.add_argument("--data_path", default=None)
    parser.add_argument("--data_size", type=int, default=100)
    parser.add_argument("--max_data_size", type=int, default=5000)
    parser.add_argument("--typo_num", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--get_top", action="store_true")
    parser.add_argument("--get_random", action="store_true")
    parser.add_argument("--get_correct", action="store_true")
    parser.add_argument("--get_incorrect", action="store_true")
    parser.add_argument("--random_correct", action="store_true")
    parser.add_argument("--save_typo", action="store_true")

    args = parser.parse_args()
    seed_everything(args.seed)

    if not os.path.exists(f"./data/{args.model_name.split('/')[-1]}"):
        os.makedirs(f"./data/{args.model_name.split('/')[-1]}")

    if args.data_path is None:
        tokenizer, model = load_model(args.model_name)
        model.eval()

        llm = LLM(model, tokenizer)
        dataset = create_dataset(llm, threshold=0)
        dataset = sorted(dataset, key=lambda x: x["prob"], reverse=True)
        save(dataset, f"./data/{args.model_name.split('/')[-1]}/meaning_dataset.json")

    else:
        with open(args.data_path) as f:
            dataset = json.load(f)
        llm = None

    dataset, _ = extract_dataset(dataset, args.max_data_size, method="top")
    if args.get_top:
        top_data_path = f"./data/{args.model_name.split('/')[-1]}/top_dataset_{args.max_data_size}.json"
        save(dataset, top_data_path)

    if args.get_random:
        random_dataset, rest_dataset = extract_dataset(
            dataset, args.data_size, method="top", get_random=True
        )
        random_data_path = f"./data/{args.model_name.split('/')[-1]}/random_dataset_{args.data_size}.json"
        rest_data_path = f"./data/{args.model_name.split('/')[-1]}/rest_dataset_{args.data_size}.json"
        save(random_dataset, random_data_path)
        save(rest_dataset, rest_data_path)

    if args.get_correct:
        if llm is None:
            tokenizer, model = load_model(args.model_name)
            model.eval()

            llm = LLM(model, tokenizer)

        correct_dataset, correct_rest_dataset = extract_dataset(
            dataset,
            args.data_size,
            method="correct",
            llm=llm,
            typo_num=args.typo_num,
            get_random=args.random_correct,
            save_typo=args.save_typo,
        )
        incorrect_dataset, _ = extract_dataset(
            correct_rest_dataset,
            args.data_size,
            method="incorrect",
            llm=llm,
            typo_num=args.typo_num,
            get_random=args.random_correct,
            save_typo=args.save_typo,
        )

        correct_data_path = f"./data/{args.model_name.split('/')[-1]}/correct_dataset_{args.data_size}_Num{args.typo_num}.json"
        save(correct_dataset, correct_data_path)
        if args.get_incorrect:
            incorrect_data_path = f"./data/{args.model_name.split('/')[-1]}/incorrect_dataset_{args.data_size}_Num{args.typo_num}.json"
            save(incorrect_dataset, incorrect_data_path)
