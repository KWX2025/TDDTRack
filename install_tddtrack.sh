#!/usr/bin/env bash
set -e

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

echo "****************** Installing pytorch ******************"
conda install pytorch==2.3.0 torchvision==0.18.0 torchaudio==2.3.0 pytorch-cuda=12.1 -c pytorch -c nvidia -y
echo ""
echo ""
echo "****************** Installing yaml ******************"
pip install PyYAML

echo ""
echo ""
echo "****************** Installing easydict ******************"
pip install easydict

echo ""
echo ""
echo "****************** Installing cython ******************"
pip install cython

echo ""
echo ""
echo "****************** Installing opencv-python ******************"
pip install opencv-python

echo ""
echo ""
echo "****************** Installing pandas ******************"
pip install pandas -i https://pypi.tuna.tsinghua.edu.cn/simple

echo ""
echo ""
echo "****************** Installing tqdm ******************"
conda install -y tqdm

echo ""
echo ""
echo "****************** Installing coco toolkit ******************"
pip install pycocotools -i https://pypi.tuna.tsinghua.edu.cn/simple

echo ""
echo ""
echo "****************** Installing jpeg4py python wrapper ******************"
apt-get install libturbojpeg
pip install jpeg4py -i https://pypi.tuna.tsinghua.edu.cn/simple

echo ""
echo ""
echo "****************** Installing scipy ******************"
pip install scipy -i https://pypi.tuna.tsinghua.edu.cn/simple

echo ""
echo ""
echo "****************** Installing timm ******************"
pip install timm==0.5.4 -i https://pypi.tuna.tsinghua.edu.cn/simple

echo ""
echo ""
echo "****************** Installing tensorboard ******************"
pip install tb-nightly -i https://pypi.tuna.tsinghua.edu.cn/simple

echo ""
echo ""
echo "****************** Installing lmdb ******************"
pip install lmdb -i https://pypi.tuna.tsinghua.edu.cn/simple

echo ""
echo ""
echo "****************** Installing visdom ******************"
pip install visdom -i https://pypi.tuna.tsinghua.edu.cn/simple

echo ""
echo ""
echo "****************** Installing vot-toolkit python ******************"
pip install git+https://github.com/votchallenge/vot-toolkit-python -i https://pypi.tuna.tsinghua.edu.cn/simple

echo "****************** Installing mamba ******************"
pip install "$project_dir/mamba_install/causal-conv1d"
pip install "$project_dir/mamba_install/mamba-1p1p1"
pip install "$project_dir/mamba_install/selective_scan"

echo "****************** Installation complete! ******************"
