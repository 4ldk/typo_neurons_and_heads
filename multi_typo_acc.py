import argparse
import json
import os
import random
from copy import deepcopy

import torch
from tqdm import tqdm

from utils import LLM, add_typo_to_data, load_model, make_multi_prompt, seed_everything


def generate_prob_multi(
    llm, meaning_ids, list_of_meaning_ids, list_of_words, output_ids, word, few_shot
):

    inputs = make_multi_prompt(
        meaning_ids,
        llm.tokenizer,
        few_shot=few_shot,
        few_shot_meaning_ids=list_of_meaning_ids,
        few_shot_words=list_of_words,
    )
    output_word = llm.generate_word(inputs)
    prob = llm.get_prob(inputs, output_ids)
    return word.lower() == output_word.lower(), prob


def get_random_data(
    data,
    tokenizer,
    choosed_id,
    choice_num,
    typo_num=1,
    use_data_typo=False,
):
    candidates = [i for i in range(len(data)) if i != choosed_id]
    random_ids = random.sample(candidates, choice_num)

    results = []
    for data_id in random_ids:
        line = add_typo_to_data(
            data[data_id],
            tokenizer,
            typo_type="insert_char",
            typo_num=typo_num,
            use_data_typo=use_data_typo,
        )
        results.append(line)

    return results


def get_acc(
    data,
    model,
    tokenizer,
    typo_num=1,
    few_shot_typo_num=1,
    use_data_typo=False,
    question_num=3,
    few_shot=False,
):

    llm = LLM(model, tokenizer)

    original_acc = []
    original_probs = []

    typo_acc = []
    typo_probs = []

    splited_acc = []
    splited_probs = []

    for i, line in enumerate(tqdm(data)):

        line = add_typo_to_data(
            line,
            tokenizer,
            typo_type="insert_char",
            typo_num=typo_num,
            use_data_typo=use_data_typo,
        )
        output_ids = tokenizer(
            line["word"], return_tensors="pt", add_special_tokens=False
        )["input_ids"]

        random_lines = get_random_data(
            data,
            tokenizer,
            i,
            choice_num=question_num - 1,
            typo_num=few_shot_typo_num,
            use_data_typo=use_data_typo,
        )
        list_of_original_ids = [rl["original_ids"] for rl in random_lines]
        list_of_words = [rl["word"] for rl in random_lines]

        if typo_num == 1:
            acc, prob = generate_prob_multi(
                llm,
                line["original_ids"],
                list_of_original_ids,
                list_of_words,
                output_ids,
                line["word"],
                few_shot=few_shot,
            )
            original_acc.append(acc)
            original_probs.append(prob)
        else:
            original_acc.append(True)
            original_probs.append(1.0)

        acc, prob = generate_prob_multi(
            llm,
            line["typo_ids"],
            list_of_original_ids,
            list_of_words,
            output_ids,
            line["word"],
            few_shot=few_shot,
        )
        typo_acc.append(acc)
        typo_probs.append(prob)

        acc, prob = generate_prob_multi(
            llm,
            line["splited_ids"],
            list_of_original_ids,
            list_of_words,
            output_ids,
            line["word"],
            few_shot=few_shot,
        )
        splited_acc.append(acc)
        splited_probs.append(prob)

    original_acc = sum(original_acc) / len(original_acc)
    original_probs = sum(original_probs) / len(original_probs)

    typo_acc = sum(typo_acc) / len(typo_acc)
    typo_probs = sum(typo_probs) / len(typo_probs)

    splited_acc = sum(splited_acc) / len(splited_acc)
    splited_probs = sum(splited_probs) / len(splited_probs)

    return (
        original_acc,
        original_probs,
        typo_acc,
        typo_probs,
        splited_acc,
        splited_probs,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", default="google/gemma-2-2b")
    parser.add_argument("--data_path", default="./data/gemma-2-2b/meaning_dataset.json")
    parser.add_argument("--use_data_typo", action="store_true")
    parser.add_argument("--data_size", type=int, default=5000)
    parser.add_argument("--typo_num", type=int, default=1)
    parser.add_argument("--few_shot_typo_num", type=int, default=1)
    parser.add_argument("--question_num", type=int, default=3)
    parser.add_argument("--few_shot", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    with open(args.data_path) as f:
        dataset = json.load(f)

    seed_everything(args.seed)

    dataset = dataset[: args.data_size]
    tokenizer, model = load_model(args.model_name)
    model.eval()

    original_acc, original_probs, typo_acc, typo_probs, splited_acc, splited_probs = (
        get_acc(
            dataset,
            model,
            tokenizer,
            typo_num=args.typo_num,
            few_shot_typo_num=args.few_shot_typo_num,
            use_data_typo=args.use_data_typo,
            question_num=args.question_num,
            few_shot=args.few_shot,
        )
    )

    print(original_acc, typo_acc, splited_acc)
    print(original_probs, typo_probs, splited_probs)

    if not os.path.exists("./outputs"):
        os.makedirs("./outputs")
    with open("./outputs/multi_acc_data.txt", "a") as f:
        f.write(f"Model: {args.model_name.split('/')[-1]} DataSize: {args.data_size}\n")
        f.write(f"NumTypo: {args.typo_num} NumQuestion: {args.question_num}\n")
        f.write(
            f"FewShot: {args.few_shot} NumTypoForFewShot: {args.few_shot_typo_num}\n"
        )
        f.write("\tOrigi\tTypo\tSplited\n")
        f.write(f"Acc:\t{original_acc:.4}\t{typo_acc:.4}\t{splited_acc:.4}\n")
        f.write(f"probs:\t{original_probs:.4}\t{typo_probs:.4}\t{splited_probs:.4}\n\n")
