import argparse
import json
import pickle

from tqdm import tqdm

from utils import LLM, add_typo_to_data, load_model, make_prompt, seed_everything


def generate_prob(llm, input_ids, word):
    inputs = make_prompt(input_ids, llm.tokenizer)
    output_word = llm.generate_word(inputs)

    return word.lower() == output_word.lower(), output_word


def get_score(
    model,
    tokenizer,
    data,
    typo_num=1,
    use_data_typo=False,
):

    model.eval()
    llm = LLM(model, tokenizer)
    typo_acc = []
    for line in tqdm(data):

        line = add_typo_to_data(
            line,
            tokenizer,
            typo_type="insert_char",
            typo_num=typo_num,
            use_data_typo=use_data_typo,
        )

        acc, output_word = generate_prob(llm, line["typo_ids"], line["word"])
        if line["word"].lower() != output_word.lower():
            print("=" * 20)
            print(tokenizer.decode(line["typo_ids"]))
            print("Word:\t", line["word"])
            print("Output:\t", output_word)
        typo_acc.append(acc)

    typo_acc = sum(typo_acc) / len(typo_acc)

    return typo_acc


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", default="google/gemma-2-9b")
    parser.add_argument("--data_path", default="./data/gemma-2-9b/meaning_dataset.json")
    parser.add_argument(
        "--heads_path", default="./outputs/heads/gemma-2-9b/100_Num1_3Cmp.pkl"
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
    parser.add_argument("--num_k", type=float, default=0.015)
    parser.add_argument("--use_data_typo", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    with open(args.data_path) as f:
        dataset = json.load(f)

    seed_everything(args.seed)

    dataset = dataset[: args.data_size]
    tokenizer, model = load_model(args.model_name)
    model.eval()

    typo_acc = get_score(
        model,
        tokenizer,
        dataset,
        typo_num=args.typo_num,
        use_data_typo=args.use_data_typo,
    )

    print(f"Acc:\t{typo_acc:.4}")
