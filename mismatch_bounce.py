import argparse
import json

import torch
from tqdm import tqdm

from utils import add_typo_to_data, load_model, make_prompt, seed_everything


def get_ids_and_words(input_ids, model, tokenizer):
    input_ids = torch.tensor(input_ids).to("cuda")
    outputs = model.generate(
        input_ids=input_ids,
        max_new_tokens=10,
        eos_token_id=[
            tokenizer.convert_tokens_to_ids("'"),
            tokenizer.eos_token_id,
        ],
        pad_token_id=tokenizer.eos_token_id,
        do_sample=False,
        top_p=None,
        temperature=None,
        attention_mask=torch.ones_like(input_ids).to("cuda"),
    )
    output_ids = outputs[0][len(input_ids[0]) : -1].cpu().tolist()
    output_word = tokenizer.decode(output_ids, skip_special_tokens=True)
    return output_ids, output_word


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", default="google/gemma-2-2b")
    parser.add_argument("--data_path", default=None)
    parser.add_argument("--use_data_typo", action="store_true")
    parser.add_argument("--data_size", type=int, default=5000)
    parser.add_argument("--typo_num", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--perturbation_type", type=str, default="typo")
    args = parser.parse_args()

    seed_everything(args.seed)

    tokenizer, model = load_model(args.model_name)
    model_name = args.model_name.split("/")[-1]
    model.eval()

    if args.data_path is None:
        data_path = f"./data/{model_name}/meaning_dataset.json"
    else:
        data_path = args.data_path
    with open(data_path) as f:
        dataset = json.load(f)
    dataset = dataset[: args.data_size]

    for line in tqdm(dataset):
        line = add_typo_to_data(
            line,
            tokenizer,
            typo_type="insert_char",
            typo_num=args.typo_num,
            use_data_typo=False,
        )
        output_ids = tokenizer(
            line["word"], return_tensors="pt", add_special_tokens=False
        )["input_ids"]
        original_inputs = make_prompt(line["original_ids"], tokenizer)
        typo_inputs = make_prompt(line[f"{args.perturbation_type}_ids"], tokenizer)

        original_output_ids, original_output_word = get_ids_and_words(
            original_inputs, model, tokenizer
        )
        typo_output_ids, typo_output_word = get_ids_and_words(
            typo_inputs, model, tokenizer
        )
        if typo_output_word.lower() == original_output_word.lower():
            if typo_output_ids != original_output_ids:
                with open(
                    f"outputs/{args.perturbation_type}_mismatch_{args.typo_num}.txt",
                    "a",
                ) as f:
                    f.write(
                        f"model: {model_name}, word: {line['word']}, {args.perturbation_type}_ids: {typo_output_ids}, original_ids: {original_output_ids}\n"
                    )
