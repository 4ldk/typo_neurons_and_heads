import argparse
import json
import pickle

from tqdm import tqdm

from utils import LLM, add_typo_to_data, load_model, make_prompt, seed_everything


def generate_inverted_prob(
    llm, input_ids, output_ids, word, heads, mode, select_mode, k=10
):
    inputs = make_prompt(input_ids, llm.tokenizer)
    output_word = llm.get_head_interved_output(
        inputs, "generate_word", heads, mode=mode, select_mode=select_mode, k=k
    )
    prob = llm.get_head_interved_output(
        inputs,
        "get_prob",
        heads,
        mode=mode,
        select_mode=select_mode,
        output_ids=output_ids,
        k=k,
    )
    return word.lower() == output_word.lower(), prob


def get_interved_score(
    model,
    tokenizer,
    data,
    heads,
    mode,
    select_mode,
    k=10,
    typo_num=1,
    use_data_typo=False,
):

    model.eval()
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

        acc, prob = generate_inverted_prob(
            llm,
            line["original_ids"],
            output_ids,
            line["word"],
            heads,
            mode,
            select_mode,
            k=k,
        )
        original_acc.append(acc)
        original_probs.append(prob)

        acc, prob = generate_inverted_prob(
            llm,
            line["typo_ids"],
            output_ids,
            line["word"],
            heads,
            mode,
            select_mode,
            k=k,
        )
        typo_acc.append(acc)
        typo_probs.append(prob)

        acc, prob = generate_inverted_prob(
            llm,
            line["splited_ids"],
            output_ids,
            line["word"],
            heads,
            mode,
            select_mode,
            k=k,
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
    parser.add_argument(
        "--heads_path", default="./outputs/heads_gemma-2-2b-100_Num1_3Cmp.pkl"
    )
    parser.add_argument(
        "--head_type", type=str, choices=["original", "typo", "splited"], default="typo"
    )
    parser.add_argument("--data_size", type=int, default=5000)
    parser.add_argument("--typo_num", type=int, default=1)
    parser.add_argument(
        "--mode", type=str, choices=["activate", "deactivate"], default="deactivate"
    )
    parser.add_argument(
        "--select_mode", type=str, choices=["top", "bottom", "random"], default="top"
    )
    parser.add_argument("--num_k", type=float, default=10)
    parser.add_argument("--use_data_typo", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    with open(args.data_path) as f:
        dataset = json.load(f)

    seed_everything(args.seed)

    with open(args.heads_path, "rb") as f:
        original_sorted_heads, typo_sorted_heads, splited_sorted_heads = pickle.load(f)
    if args.head_type == "original":
        heads = original_sorted_heads
    elif args.head_type == "typo":
        heads = typo_sorted_heads
    elif args.head_type == "splited":
        heads = splited_sorted_heads

    dataset = dataset[: args.data_size]
    tokenizer, model = load_model(args.model_name)
    model.eval()

    k = int(args.num_k) if args.num_k >= 1 else int(len(typo_sorted_heads) * args.num_k)
    original_acc, original_probs, typo_acc, typo_probs, splited_acc, splited_probs = (
        get_interved_score(
            model,
            tokenizer,
            dataset,
            heads,
            args.mode,
            args.select_mode,
            k=k,
            typo_num=args.typo_num,
            use_data_typo=args.use_data_typo,
        )
    )

    with open("./outputs/inverted_acc_data.txt", "a") as f:
        f.write(
            f"Model: {args.model_name.split('/')[-1]} DataSize: {args.data_size} NumTypo: {args.typo_num}\n"
        )
        f.write(
            f"HeadsPath: {args.heads_path.split('/')[-2]} HeadType: {args.head_type}\n"
        )
        f.write(f"Mode: {args.mode} SelectMode: {args.select_mode} k: {args.num_k}\n")
        f.write("\t\tOrigi\tTypo\tSplited\n")
        f.write(f"Acc:\t{original_acc:.4}\t{typo_acc:.4}\t{splited_acc:.4}\n")
        f.write(f"probs:\t{original_probs:.4}\t{typo_probs:.4}\t{splited_probs:.4}\n\n")
