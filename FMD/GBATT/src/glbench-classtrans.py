import pytrec_eval
import argparse
import os

parser = argparse.ArgumentParser()
## Required parameters
parser.add_argument("--data_path",default=None, type=str)
#parser.add_argument("--truth_path",default="D:/mymodel/8-5maindataset/ARXIV2023/retrieve/bm25_all_trec", type=str)
parser.add_argument("--index", default=None, type=int)
args = parser.parse_args()
import torch

# 你的原始代码
file_path = args.data_path
data = torch.load(file_path, map_location="cpu")

# 核心：把每个 train_mask 转成 True 对应的索引列表
train_mask_indices = []
for mask in data.train_mask:
    # torch.nonzero() 提取所有 True 的位置，squeeze 压平成一维
    indices = torch.nonzero(mask).squeeze().tolist()
    train_mask_indices.append(indices)
classtrain=torch.tensor(train_mask_indices[args.index])


val_mask_indices = []
for mask in data.val_mask:
    # torch.nonzero() 提取所有 True 的位置，squeeze 压平成一维
    indices = torch.nonzero(mask).squeeze().tolist()
    val_mask_indices.append(indices)
classval=torch.tensor(val_mask_indices[args.index])


test_mask_indices = []
for mask in data.test_mask:
    # torch.nonzero() 提取所有 True 的位置，squeeze 压平成一维
    indices = torch.nonzero(mask).squeeze().tolist()
    test_mask_indices.append(indices)
classtest=torch.tensor(test_mask_indices[args.index])

data.trainindex=classtrain
data.valindex=classval
data.testindex=classtest


print(data)

torch.save(data, file_path)



