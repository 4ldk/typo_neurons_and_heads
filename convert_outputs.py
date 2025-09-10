import pickle

from utils import get_rank, get_val


def chage_cmpt(file_name, change_type="v2t", top="max"):
    with open(file_name, "rb") as f:
        original_sorted_vals, typo_sorted_vals, splited_sorted_vals = pickle.load(f)

    original_vals = get_val(original_sorted_vals)
    typo_vals = get_val(typo_sorted_vals)
    splited_vals = get_val(splited_sorted_vals)

    if change_type == "t2v":
        original_sorted_vals = get_rank(
            original_vals, [typo_vals, splited_vals], top=top
        )
        typo_sorted_vals = get_rank(typo_vals, original_vals, top=top)
        splited_sorted_vals = get_rank(splited_vals, original_vals, top=top)
    elif change_type == "v2t":
        original_sorted_vals = get_rank(
            original_vals, [typo_vals, splited_vals], top=top
        )
        typo_sorted_vals = get_rank(typo_vals, [original_vals, splited_vals], top=top)
        splited_sorted_vals = get_rank(
            splited_vals, [original_vals, typo_vals], top=top
        )

    return original_sorted_vals, typo_sorted_vals, splited_sorted_vals
