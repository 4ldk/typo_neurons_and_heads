#!/bin/bash

set -eux

cd llm_typo_scope
pip install --user --upgrade -r requirements.txt

export MODEL_ACCOUNT="google"
export MODEL_NAME="gemma-2-2b"
python3 ./create_dataset.py --model_name ${MODEL_ACCOUNT}/${MODEL_NAME} --data_size 100 --max_data_size 5000 --typo_num 1 --seed 42 --get_top --get_random --get_correct --get_incorrect --random_correct --save_typo
python3 ./create_dataset.py --model_name ${MODEL_ACCOUNT}/${MODEL_NAME} --data_path ./data/${MODEL_NAME}/meaning_dataset.json --data_size 100 --max_data_size 5000 --typo_num 16 --seed 42 --get_correct --get_incorrect --random_correct --save_typo

export ORIGINAL_DATASET_NAME=./data/${MODEL_NAME}/meaning_dataset.json
export MODEL_NAME="gemma-2-9b"
python3 ./create_dataset.py --model_name ${MODEL_ACCOUNT}/${MODEL_NAME} --data_path ${ORIGINAL_DATASET_NAME} --data_size 5000 --max_data_size 10000 --typo_num 0 --seed 42 --get_correct 
mv ./data/${MODEL_NAME}/correct_dataset_5000_Num0.json ./data/${MODEL_NAME}/meaning_dataset.json

python3 ./create_dataset.py --model_name ${MODEL_ACCOUNT}/${MODEL_NAME} --data_path ./data/${MODEL_NAME}/meaning_dataset.json --data_size 100 --max_data_size 5000 --typo_num 1 --seed 42 --get_top --get_random --get_correct --get_incorrect --random_correct --save_typo
python3 ./create_dataset.py --model_name ${MODEL_ACCOUNT}/${MODEL_NAME} --data_path ./data/${MODEL_NAME}/meaning_dataset.json --data_size 100 --max_data_size 5000 --typo_num 16 --seed 42 --get_correct --get_incorrect --random_correct --save_typo

export MODEL_NAME="gemma-2-27b"
python3 ./create_dataset.py --model_name ${MODEL_ACCOUNT}/${MODEL_NAME} --data_path ${ORIGINAL_DATASET_NAME} --data_size 5000 --max_data_size 10000 --typo_num 0 --seed 42 --get_correct 
mv ./data/${MODEL_NAME}/correct_dataset_5000_Num0.json ./data/${MODEL_NAME}/meaning_dataset.json

python3 ./create_dataset.py --model_name ${MODEL_ACCOUNT}/${MODEL_NAME} --data_path ./data/${MODEL_NAME}/meaning_dataset.json --data_size 100 --max_data_size 5000 --typo_num 1 --seed 42 --get_top --get_random --get_correct --get_incorrect --random_correct --save_typo
python3 ./create_dataset.py --model_name ${MODEL_ACCOUNT}/${MODEL_NAME} --data_path ./data/${MODEL_NAME}/meaning_dataset.json --data_size 100 --max_data_size 5000 --typo_num 16 --seed 42 --get_correct --get_incorrect --random_correct --save_typo
