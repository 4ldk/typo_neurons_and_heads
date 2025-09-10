import os
import random
import re
from collections import OrderedDict, deque
from copy import deepcopy
from itertools import combinations

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from add_typo import (delete_char, delete_space, generate_random_typo,
                      insert_char, insert_space, proximity_substitute,
                      substitute_char, transpose_chars)


class Deactivator:
    def __init__(self, targetLayer, neuronIds, mode, lastN=0):
        self.neuronIds = neuronIds

        assert mode in ["last", "all", "lastN"], "mode should be last or all"
        self.mode = mode
        self.lastN = lastN

        self.outputHandle = targetLayer.register_forward_hook(self.deactivate)

    def deactivate(self, model, input, output):
        if self.mode == "last":
            output[0, -1, self.neuronIds] *= 0
        elif self.mode == "all":
            output[0, :, self.neuronIds] *= 0
        elif self.mode == "lastN":
            output[0, -self.lastN :, self.neuronIds] *= 0
        else:
            print(f"{self.mode=} cannot be recognized")
            pass
        return output

    def release(self):
        self.outputHandle.remove()


class Activator:
    def __init__(self, targetLayer, neuronIds, mode, lastN=0):
        self.neuronIds = neuronIds

        assert mode in ["last", "all", "lastN"], "mode should be last or all"
        self.mode = mode
        self.lastN = lastN

        self.outputHandle = targetLayer.register_forward_hook(self.activate)

    def activate(self, model, input, output):
        if self.mode == "last":
            output[0, -1, self.neuronIds] += 1
        elif self.mode == "all":
            output[0, :, self.neuronIds] += 1
        elif self.mode == "lastN":
            output[0, -self.lastN :, self.neuronIds] += 1
        else:
            print(f"{self.mode=} cannot be recognized")
            pass
        return output

    def release(self):
        self.outputHandle.remove()


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(
        batch, num_key_value_heads, n_rep, slen, head_dim
    )
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


class HeadDeactivator:
    def __init__(self, targetLayer, head_ids, mode, lastN=0):
        self.head_ids = head_ids

        assert mode in ["last", "all", "lastN", "None"], "mode should be last or all"
        self.mode = mode
        self.lastN = lastN

        self.outputHandle = targetLayer.register_forward_hook(
            self.deactivate, with_kwargs=True
        )

    def deactivate(self, model, args, kwargs, output):
        hidden_states = kwargs["hidden_states"]
        bsz, q_len, _ = hidden_states.size()
        value_states = model.v_proj(hidden_states)
        value_states = value_states.view(
            bsz, q_len, model.num_key_value_heads, model.head_dim
        ).transpose(1, 2)
        value_states = repeat_kv(value_states, model.num_key_value_groups)

        attn_weight = output[1]
        n = attn_weight.size(2)
        attn_weight = attn_weight[:, :, :, :n]
        attn_output = torch.matmul(attn_weight, value_states)
        attn_output = attn_output.transpose(1, 2).contiguous()

        if self.mode == "last":
            attn_output[:, -1, self.head_ids, :] = 0
        elif self.mode == "all":
            attn_output[:, :, self.head_ids, :] = 0
        elif self.mode == "lastN":
            attn_output[:, : -self.lastN, self.head_ids, :] = 0
        elif self.mode == "None":
            pass
        else:
            print(f"{self.mode=} cannot be recognized")
            pass

        attn_output = attn_output.reshape(bsz, q_len, -1).contiguous()
        attn_output = model.o_proj(attn_output)

        output = attn_output, output[1], output[2]

        return output

    def release(self):
        self.outputHandle.remove()


def convertNeuronsToDict(neurons):
    layer2neurons = {}
    for fn in neurons:
        i, j = fn
        if i not in layer2neurons:
            layer2neurons[i] = []
        layer2neurons[i].append(j)
    return layer2neurons


class LLM:
    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer
        self.device = model.device
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def get_importance(self, input_ids, output_ids):
        self.model.eval()

        all_input_ids = torch.cat([input_ids, output_ids], dim=-1)
        embeddings = self.model.get_input_embeddings()(all_input_ids.to(self.device))
        embeddings.retain_grad()

        outputs = self.model(
            inputs_embeds=embeddings.to(self.device),
            attention_mask=torch.ones_like(all_input_ids).to(self.model.device),
            use_cache=False,
        )
        last_token_logits = outputs.logits[:, input_ids.size(1) - 1 :, :]
        output_index = torch.tensor(
            [[0, i, output_id] for i, output_id in enumerate(output_ids[0])]
        )
        loss = last_token_logits[tuple(output_index.T)].sum()

        loss.backward()

        grads = embeddings.grad[: input_ids.size(1)]
        token_importance = grads.abs().sum(dim=-1).to("cpu")

        self.model.zero_grad()
        del loss
        torch.cuda.empty_cache()

        return token_importance[0].tolist()

    def get_prob(self, input_ids, output_ids, **kwargs):
        self.model.eval()

        all_input_ids = torch.cat([input_ids, output_ids], dim=-1)

        with torch.no_grad():
            outputs = self.model(
                all_input_ids.to(self.device),
                attention_mask=torch.ones_like(all_input_ids).to(self.model.device),
                use_cache=False,
                **kwargs,
            )
            logits = outputs.logits.to("cpu")

        log_probs = []
        for i in range(output_ids.size(1)):
            target_token_id = output_ids[0, i]
            prev_token_logits = logits[:, input_ids.size(1) + i - 1, :]
            probabilities = F.softmax(prev_token_logits, dim=-1)
            token_prob = probabilities[0, target_token_id].item()
            log_probs.append(torch.log(torch.tensor(token_prob)))

        log_prob_sum = torch.sum(torch.stack(log_probs))
        probability = torch.exp(log_prob_sum).item()

        return probability

    def generate_word(self, input_ids, max_new_tokens=10, no_stop_token=False, **kwargs):
        if no_stop_token:
            eos_token_id = self.tokenizer.eos_token_id
        else: 
            eos_token_id = [
                self.tokenizer.convert_tokens_to_ids("'"),
                self.tokenizer.eos_token_id,
            ]
        if self.tokenizer.pad_token == self.tokenizer.eos_token:
            output = self.model.generate(
                input_ids.to(self.model.device),
                max_new_tokens=max_new_tokens,
                eos_token_id=eos_token_id,
                pad_token_id=self.tokenizer.pad_token_id,
                do_sample=False,
                top_p=None,
                temperature=None,
                attention_mask=torch.ones_like(input_ids).to(self.model.device),
                **kwargs,
            )
        else:
            output = self.model.generate(
                input_ids.to(self.model.device),
                max_new_tokens=max_new_tokens,
                eos_token_id=eos_token_id,
                pad_token_id=self.tokenizer.pad_token_id,
                do_sample=False,
                top_p=None,
                temperature=None,
                # attention_mask=torch.ones_like(input_ids).to(self.model.device),
                **kwargs,
            )
        output_word = self.tokenizer.decode(output[0, input_ids.size(1) : -1].to("cpu"))
        if output_word.find("'") != -1 and not no_stop_token:
            output_word = output_word[: output_word.find("'")]
        return output_word

    def get_interved_output(
        self,
        input_ids,
        func,
        neurons,
        mode="activate",
        select_mode="top",
        output_ids=None,
        k=10,
    ):
        if k == 0:
            func = getattr(self, func, None)
            assert callable(func), "function name is wrong"
            if output_ids is None:
                output = func(input_ids)
            else:
                output = func(input_ids, output_ids)
            return output

        assert mode in [
            "activate",
            "deactivate",
        ], "mode should be activate or deactivate"
        assert select_mode in ["top", "random"], "selectMode should be top or random"

        if select_mode == "top":
            targetNeurons = [neuron["position"] for neuron in neurons[:k]]
        elif select_mode == "random":
            targetNeurons = [neuron["position"] for neuron in random.sample(neurons, k)]

        if mode == "activate":
            INTERV = Activator
        else:
            INTERV = Deactivator

        layer2neurons = convertNeuronsToDict(targetNeurons)

        if (
            "GemmaForCausalLM" in str(type(self.model))
            or "LlamaForCausalLM" in str(type(self.model))
            or "Gemma2ForCausalLM" in str(type(self.model))
            or "Qwen2ForCausalLM" in str(type(self.model))
        ):
            interver = [
                INTERV(layer.mlp.act_fn, layer2neurons[i], "all")
                for i, layer in enumerate(self.model.model.layers)
                if i in layer2neurons
            ]
        elif "GPTNeoXForCausalLM" in str(type(self.model)):
            interver = [
                INTERV(layer.mlp.act, layer2neurons[i], "all")
                for i, layer in enumerate(self.model.gpt_neox.layers)
                if i in layer2neurons
            ]
        elif "PhiForCausalLM" in str(type(self.model)):
            interver = [
                INTERV(layer.mlp.activation_fn, layer2neurons[i], "all")
                for i, layer in enumerate(self.model.model.layers)
                if i in layer2neurons
            ]
        else:
            print("model is not supported!")

        func = getattr(self, func, None)
        assert callable(func), "function name is wrong"
        if output_ids is None:
            output = func(input_ids)
        else:
            output = func(input_ids, output_ids)

        for i in interver:
            i.release()

        return output

    def get_head_interved_output(
        self,
        input_ids,
        func,
        heads,
        mode="activate",
        select_mode="top",
        output_ids=None,
        k=3,
    ):
        if k == 0:
            func = getattr(self, func, None)
            assert callable(func), "function name is wrong"
            if output_ids is None:
                output = func(input_ids)
            else:
                output = func(input_ids, output_ids)
            return output

        assert mode in [
            "activate",
            "deactivate",
        ], "mode should be activate or deactivate"
        assert select_mode in [
            "top",
            "random",
            "bottom",
        ], "selectMode should be top, bottom or random"

        if select_mode == "top":
            target_heads = [head["position"] for head in heads[:k]]
        elif select_mode == "random":
            target_heads = [head["position"] for head in random.sample(heads, k)]
        elif select_mode == "bottom":
            target_heads = [head["position"] for head in heads[-k:]]

        if mode == "activate":
            INTERV = None
            print("Head Activate is comming soon")
        else:
            INTERV = HeadDeactivator

        layer2heads = convertNeuronsToDict(target_heads)

        if (
            "GemmaForCausalLM" in str(type(self.model))
            or "LlamaForCausalLM" in str(type(self.model))
            or "Gemma2ForCausalLM" in str(type(self.model))
            or "Qwen2ForCausalLM" in str(type(self.model))
        ):
            interver = [
                INTERV(layer.self_attn, layer2heads[i], "all")
                for i, layer in enumerate(self.model.model.layers)
                if i in layer2heads
            ]
        elif "GPTNeoXForCausalLM" in str(type(self.model)):
            interver = [
                INTERV(layer.self_attn, layer2heads[i], "all")
                for i, layer in enumerate(self.model.gpt_neox.layers)
                if i in layer2heads
            ]
        elif "PhiForCausalLM" in str(type(self.model)):
            interver = [
                INTERV(layer.self_attn, layer2heads[i], "all")
                for i, layer in enumerate(self.model.model.layers)
                if i in layer2heads
            ]
        else:
            print("model is not supported!")

        func = getattr(self, func, None)
        assert callable(func), "function name is wrong"
        if output_ids is None:
            output = func(input_ids, output_attentions=True)
        else:
            output = func(input_ids, output_ids, output_attentions=True)

        for i in interver:
            i.release()

        return output


def seed_everything(seed: int):

    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True


def load_model(model_name, **kwargs):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    dtype = (
        torch.bfloat16
        if model_name in ["google/gemma-2-27b", "Qwen/Qwen2.5-32B"]
        else torch.float32
    )
    device_map = "auto"
    model = AutoModelForCausalLM.from_pretrained(
        model_name, device_map=device_map, torch_dtype=torch.bfloat16, **kwargs
    )

    return tokenizer, model


def make_prompt(meaning_ids, tokenizer, word=None):
    prompt1 = tokenizer("Q. What is the word that means the following?\n")["input_ids"]
    prompt2 = tokenizer("\nA. That is '", add_special_tokens=False)["input_ids"]
    inputs = prompt1 + meaning_ids + prompt2
    if word is not None:
        output = tokenizer(f"{word}'", add_special_tokens=False)["input_ids"]
        inputs += output
    inputs = torch.tensor([inputs], dtype=torch.long)
    return inputs


def make_multi_prompt(
    meaning_ids,
    tokenizer,
    word=None,
    word_num=1,
    few_shot_meaning_ids=None,
    few_shot_words=None,
    few_shot=False,
):
    inputs = []
    if not few_shot:
        few_shot_meaning_ids = [meaning_ids] + few_shot_meaning_ids
    for i, fs_meaning_ids in enumerate(few_shot_meaning_ids, start=1):
        prompt1 = tokenizer(
            f"Q{i}. What is the word that means the following?\n",
            add_special_tokens=len(inputs) == 0,
        )["input_ids"]
        inputs += (
            prompt1
            + fs_meaning_ids
            + tokenizer("\n", add_special_tokens=False)["input_ids"]
        )
        if few_shot and few_shot_words is not None:
            inputs += tokenizer(
                f"\nA{i}. That is '{few_shot_words[i-1]}'\n\n",
                add_special_tokens=False,
            )["input_ids"]
    if few_shot:
        prompt1 = tokenizer(
            f"Q{i+1}. What is the word that means the following?\n",
            add_special_tokens=False,
        )["input_ids"]
        inputs += (
            prompt1
            + meaning_ids
            + tokenizer("\n", add_special_tokens=False)["input_ids"]
        )

        inputs += tokenizer(f"\nA{i+1}. That is '", add_special_tokens=False)[
            "input_ids"
        ]
    else:
        inputs += tokenizer(f"\nA{word_num}. That is '", add_special_tokens=False)[
            "input_ids"
        ]

    if word is not None:
        output = tokenizer(f"{word}'", add_special_tokens=False)["input_ids"]
        inputs += output
    inputs = torch.tensor([inputs], dtype=torch.long)
    return inputs


def get_subword_variation(tokenizer, word):
    split_positions = range(1, len(word))
    subword_variation = []
    vocab = tokenizer.vocab

    normal_subword = tokenizer.tokenize(word)

    test_token = tokenizer.tokenize("aaaabaaaabaaabaaaaabaa")
    prefix = re.sub("a|b", "", test_token[1])
    if " " in word:
        test_token = tokenizer.tokenize(" aa")
        space = test_token[0][0]
        word = re.sub(" ", space, word)

    for i in range(1, len(word)):
        for combination in combinations(split_positions, i):
            subwords = []
            start = 0
            append_flag = True
            for index in combination:
                subword = word[start:index]
                start = index
                if len(subwords) != 0:
                    subword = prefix + subword
                if subword in vocab:
                    subwords.append(subword)

                else:
                    append_flag = False
                    break
            if len(subwords) == 0:
                subwords.append(word)
            else:
                subwords.append(prefix + word[start:])
            if append_flag and subwords[-1] in vocab:
                subword_variation.append(subwords)
    if normal_subword not in subword_variation:
        subword_variation.append(normal_subword)
    return subword_variation, normal_subword


def flatten(lst):
    result = []
    stack = deque([lst])
    while stack:
        current = stack.pop()
        if isinstance(current, list):
            stack.extend(reversed(current))
        else:
            result.append(current)

    return result


def create_variant_sequence(tokenizer, original_ids, variant_index, variant_tokens):
    variant_ids = deepcopy(original_ids)
    for v_i, v_t in zip(variant_index, variant_tokens):
        variant_ids[v_i] = tokenizer.convert_tokens_to_ids(v_t)

    return flatten(variant_ids)


def match_token_length(tokenizer, original_word, typo_word):
    typo_tokens = tokenizer.tokenize(typo_word)

    original_tokens = tokenizer.tokenize(original_word)

    if len(typo_tokens) == len(original_tokens):
        return original_tokens

    subword_variation, _ = get_subword_variation(tokenizer, original_word)
    candidates = []
    for subwords in subword_variation:
        if len(subwords) == len(typo_tokens):
            test_token = tokenizer.tokenize("aaaabaaaabaaabaaaaabaa")
            prefix = re.sub("a|b", "", test_token[1])
            candidates.append(
                [subwords, min([len(token.replace(prefix, "")) for token in subwords])]
            )
    if len(candidates) != 0:
        candidates = sorted(candidates, key=lambda x: x[1], reverse=False)
        return candidates[-1][0]
    return original_tokens


def add_typo_to_data(
    data: dict,
    tokenizer,
    prefix_ids=None,
    typo_type=None,
    typo_num=1,
    index_range=0,
    use_data_typo=False,
    random_index=False,
):
    n = min(typo_num, len(data["importance_rank"]))
    important_index = [data["importance_rank"].index(i + 1) for i in range(n)]
    if random_index:
        important_index = random.sample(range(len(data["importance_rank"])), n)
    important_tokens = [
        tokenizer.decode(data["meaning_ids"][i_i]) for i_i in important_index
    ]

    if prefix_ids is not None:
        prefix_length = len(prefix_ids)
    else:
        pre_prompt = tokenizer("Q. What is the word that means the following?\n")[
            "input_ids"
        ]
        prefix_length = len(pre_prompt)

    original_ids = data["meaning_ids"]
    start_index = []
    original_end_index = []

    if typo_num == 0:
        typo_ids = deepcopy(original_ids)
        splited_ids = deepcopy(original_ids)
        variant_end_index = []

    elif use_data_typo:
        typo_ids = data["typo_ids"]
        splited_ids = data["splited_ids"]
        variant_end_index = data["variant_end_index"]

    else:
        if typo_type == "insert_char":
            typo_words = [insert_char(i_t) for i_t in important_tokens]
            typo_tokens = [tokenizer.tokenize(t_w) for t_w in typo_words]
            splited_tokens = [
                match_token_length(tokenizer, i_t, t_w)
                for i_t, t_w in zip(important_tokens, typo_words)
            ]

        typo_ids = create_variant_sequence(
            tokenizer, original_ids, important_index, typo_tokens
        )
        splited_ids = create_variant_sequence(
            tokenizer, original_ids, important_index, splited_tokens
        )

        variant_end_index = []

    for i, i_i in enumerate(important_index):
        start_index.append(prefix_length + i_i)
        original_end_index.append(prefix_length + i_i + 1 + index_range)
        if typo_num == 0:
            variant_end_index.append(prefix_length + i_i + 1 + index_range)
        elif not use_data_typo:
            variant_end_index.append(
                prefix_length + i_i + len(typo_tokens[i]) + index_range
            )

    outputs = {
        "original_ids": original_ids,
        "typo_ids": typo_ids,
        "splited_ids": splited_ids,
        "word": data["word"],
        "start_index": start_index,
        "original_end_index": original_end_index,
        "variant_end_index": variant_end_index,
        "word_start_index": -len(tokenizer(data["word"])) - 1,
    }
    return outputs


def get_rank(main_val, sub_val, top="max"):
    assert top in ["max", "min"]

    if type(sub_val) is not torch.Tensor:
        if top == "max":
            sub_val = torch.stack(sub_val).max(dim=0).values
        else:
            sub_val = torch.stack(sub_val).min(dim=0).values
    diff = main_val - sub_val
    descending = top == "max"
    ranks = torch.argsort(diff.flatten(), descending=descending)
    num_per_layer = diff.shape[1]
    sorted_val = []
    for r in ranks:
        position = (int(r // num_per_layer), int(r % num_per_layer))
        info = {
            "position": position,
            "main_val": main_val[position].tolist(),
            "sub_val": sub_val[position].tolist(),
            "diff": diff[position].tolist(),
        }
        sorted_val.append(info)

    return sorted_val


def get_val(sorted_val):
    pos_in_layer = [s_v["position"][1] for s_v in sorted_val]
    width = max(pos_in_layer) + 1
    val = torch.zeros(len(sorted_val) // width, width)
    for s_n in sorted_val:
        val[s_n["position"][0], s_n["position"][1]] = s_n["main_val"]
    return val


if __name__ == "__main__":
    tokenizer = AutoTokenizer.from_pretrained("google/gemma-2-2b")
    word = " project"
    subword_variation, normal_subword = get_subword_variation(tokenizer, word)

    for combo in subword_variation:
        print(combo)

    print(normal_subword)
