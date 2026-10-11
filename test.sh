for ((runid=20; runid>=10; runid--))
do
   python ./RGBT_workspace/test_rgbt_mgpus.py --script_name tddtrack --yaml_name tddtrack --dataset_name LasHeR --threads 8 --num_gpus 1 --epoch 20 --mode parallel && echo "Command for runid $runid executed successfully"
done

for ((runid=20; runid>=10; runid--))
do
    python ./RGBT_workspace/test_rgbt_mgpus.py --script_name tddtrack --yaml_name tddtrack --dataset_name RGBT234 --threads 4 --num_gpus 4 --epoch $runid --mode parallel && echo "Command for runid $runid executed successfully"
done

for ((runid=20; runid>=10; runid--))
do
    python ./RGBT_workspace/test_rgbt_mgpus.py --script_name tddtrack --yaml_name tddtrack --dataset_name RGBT210 --threads 4 --num_gpus 4 --epoch $runid --mode parallel && echo "Command for runid $runid executed successfully"
done

for ((runid=20; runid>=10; runid--))
do
    python ./RGBT_workspace/test_rgbt_mgpus.py --script_name tddtrack --yaml_name tddtrack --dataset_name GTOT --threads 4 --num_gpus 4 --epoch $runid --mode parallel && echo "Command for runid $runid executed successfully"
done

for ((runid=20; runid>=10; runid--))
do
    python ./RGBT_workspace/test_rgbt_mgpus.py --script_name tddtrack --yaml_name tddtrack --dataset_name VTUAVST --threads 4 --num_gpus 4 --epoch $runid --mode parallel && echo "Command for runid $runid executed successfully"
done

for ((runid=20; runid>=10; runid--))
do
    python ./RGBT_workspace/test_rgbt_mgpus.py --script_name tddtrack --yaml_name tddtrack --dataset_name VTUAVLT --threads 4 --num_gpus 4 --epoch $runid --mode parallel && echo "Command for runid $runid executed successfully"
done
