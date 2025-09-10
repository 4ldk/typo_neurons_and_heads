#!/bin/bash

set -eux

cd llm_typo_scope
pip install --user --upgrade -r requirements.txt

export MODEL_ACCOUNT="google"

for model_param in 2 9 27; do
    
    export MODEL_NAME="gemma-2"
    export MODEL_PATH=${MODEL_ACCOUNT}/${MODEL_NAME}-${model_param}b
    export DATASET_PATH=./data/${MODEL_NAME}-${model_param}b

    for num_typo in $(seq 1 1 16); do
        python3 ./typo_acc.py --model_name ${MODEL_PATH} --data_path ${DATASET_PATH}/meaning_dataset.json --data_size 5000 --typo_num ${num_typo}
    done

    python3 ./typo_neurons.py --model_name ${MODEL_PATH} --data_path ${DATASET_PATH}/meaning_dataset.json --data_size 5000 --typo_num 1 --non_visualize
    python3 ./typo_neurons.py --model_name ${MODEL_PATH} --data_path ${DATASET_PATH}/meaning_dataset.json --data_size 5000 --typo_num 16 --non_visualize

    python3 ./typo_neurons.py --model_name ${MODEL_PATH} --data_path ${DATASET_PATH}/random_dataset_100.json --data_size 100 --typo_num 1 --non_visualize
    python3 ./typo_neurons.py --model_name ${MODEL_PATH} --data_path ${DATASET_PATH}/random_dataset_100.json --data_size 100 --typo_num 16 --non_visualize

    python3 ./neuron_invert_test.py --model_name ${MODEL_PATH} --data_path ${DATASET_PATH}/rest_dataset_100.json --neurons_path ./outputs/neurons/${MODEL_NAME}-${model_param}b/100_Num1_3Cmp.pkl --data_size 4900 --typo_num 1 --num_k 0
    python3 ./neuron_invert_test.py --model_name ${MODEL_PATH} --data_path ${DATASET_PATH}/rest_dataset_100.json --neurons_path ./outputs/neurons/${MODEL_NAME}-${model_param}b/100_Num1_3Cmp.pkl --data_size 4900 --typo_num 1 --num_k 0.005
    python3 ./neuron_invert_test.py --model_name ${MODEL_PATH} --data_path ${DATASET_PATH}/rest_dataset_100.json --neurons_path ./outputs/neurons/${MODEL_NAME}-${model_param}b/100_Num1_3Cmp.pkl --data_size 4900 --typo_num 1 --select_mode "random" --num_k 0.005

    python3 ./typo_neurons.py --model_name ${MODEL_PATH} --data_path ${DATASET_PATH}/correct_dataset_100_Num1.json --data_size 100 --typo_num 1 --non_visualize --output_name ${MODEL_NAME}-${model_param}b/100_Num1_3Cmp_correct --use_data_typo
    python3 ./typo_neurons.py --model_name ${MODEL_PATH} --data_path ${DATASET_PATH}/incorrect_dataset_100_Num1.json --data_size 100 --typo_num 1 --non_visualize --output_name ${MODEL_NAME}-${model_param}b/100_Num1_3Cmp_incorrect --use_data_typo

    python3 ./typo_heads.py --model_name ${MODEL_PATH} --data_path ${DATASET_PATH}/meaning_dataset.json --data_size 5000 --typo_num 1 --non_visualize
    python3 ./typo_heads.py --model_name ${MODEL_PATH} --data_path ${DATASET_PATH}/meaning_dataset.json --data_size 5000 --typo_num 16 --non_visualize

    python3 ./typo_heads.py --model_name ${MODEL_PATH} --data_path ${DATASET_PATH}/random_dataset_100.json --data_size 100 --typo_num 1 --non_visualize
    python3 ./typo_heads.py --model_name ${MODEL_PATH} --data_path ${DATASET_PATH}/random_dataset_100.json --data_size 100 --typo_num 16 --non_visualize

    python3 ./head_invert_test.py --model_name ${MODEL_PATH} --data_path ${DATASET_PATH}/rest_dataset_100.json --heads_path ./outputs/heads/${MODEL_NAME}-${model_param}b/100_Num1_3Cmp.pkl --data_size 4900 --typo_num 1 --num_k 0
    python3 ./head_invert_test.py --model_name ${MODEL_PATH} --data_path ${DATASET_PATH}/rest_dataset_100.json --heads_path ./outputs/heads/${MODEL_NAME}-${model_param}b/100_Num16_3Cmp.pkl --data_size 4900 --typo_num 1 --select_mode "bottom" --num_k 0.015
    python3 ./head_invert_test.py --model_name ${MODEL_PATH} --data_path ${DATASET_PATH}/rest_dataset_100.json --heads_path ./outputs/heads/${MODEL_NAME}-${model_param}b/100_Num1_3Cmp.pkl --data_size 4900 --typo_num 1 --select_mode "random" --num_k 0.015

done