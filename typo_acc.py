import argparse
import json
import os
import pickle

from tqdm import tqdm

from utils import LLM, add_typo_to_data, load_model, make_prompt, seed_everything


def generate_prob(llm, input_ids, output_ids, word):
    inputs = make_prompt(input_ids, llm.tokenizer)
    output_word = llm.generate_word(inputs)
    prob = llm.get_prob(inputs, output_ids)
    return word.lower() == output_word.lower(), prob


def get_acc(data, model, tokenizer, typo_num=1, use_data_typo=False):

    llm = LLM(model, tokenizer)

    original_acc = []
    original_probs = []

    typo_acc = []
    typo_probs = []

    splited_acc = []
    splited_probs = []

    for line in tqdm(data):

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

        if typo_num == 1:
            acc, prob = generate_prob(
                llm, line["original_ids"], output_ids, line["word"]
            )
            original_acc.append(acc)
            original_probs.append(prob)
        else:
            original_acc.append(True)
            original_probs.append(1.0)

        acc, prob = generate_prob(llm, line["typo_ids"], output_ids, line["word"])
        typo_acc.append(acc)
        typo_probs.append(prob)

        acc, prob = generate_prob(llm, line["splited_ids"], output_ids, line["word"])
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
            use_data_typo=args.use_data_typo,
        )
    )

    print(original_acc, typo_acc, splited_acc)
    print(original_probs, typo_probs, splited_probs)

    if not os.path.exists("./outputs"):
        os.makedirs("./outputs")
    with open("./outputs/acc_data.txt", "a") as f:
        f.write(
            f"Model: {args.model_name.split('/')[-1]} DataSize: {args.data_size} NumTypo: {args.typo_num}\n"
        )
        f.write("\tOrigi\tTypo\tSplited\n")
        f.write(f"Acc:\t{original_acc:.4}\t{typo_acc:.4}\t{splited_acc:.4}\n")
        f.write(f"probs:\t{original_probs:.4}\t{typo_probs:.4}\t{splited_probs:.4}\n\n")
