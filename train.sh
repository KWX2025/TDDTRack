#!/usr/bin/env bash
set -e

python tracking/train.py --script tddtrack --config tddtrack --save_dir ./output --mode single --nproc_per_node 1 "$@"




#python ./RGBT_workspace/test_rgbt_mgpus.py --script_name tddtrack --yaml_name tddtrack --dataset_name RGBT234 --threads 12 --num_gpus 1 --epoch 20 --mode parallel && echo "Command for runid $runid executed successfully"
