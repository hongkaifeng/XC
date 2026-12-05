from datasets import load_dataset
from torch.utils.data import IterableDataset, get_worker_info, Dataset
from transformers import PreTrainedTokenizer, AutoTokenizer
import os
import json
from scipy.sparse import csc_matrix
from tqdm import tqdm
import pandas as pd
import numpy as np
import torch
from ..arguments import DataArguments
# from ..utils import find_all_markers

from IPython import embed


class InferenceDataset(Dataset):

    def __init__(self, tokenizer: PreTrainedTokenizer, data_args: DataArguments, is_query: bool = False,
                 cache_dir: str = None):
        super(InferenceDataset, self).__init__()
        self.cache_dir = cache_dir
        self.processed_data_path = data_args.processed_data_path
        self.data_files = [data_args.query_path] if is_query else [data_args.corpus_path]
        self.tokenizer = tokenizer
        self.max_len = data_args.max_len
        self.proc_num = data_args.dataset_proc_num
        #self.graph = torch.load("D:/COdin/token/obgn3000_COdin_optimized.pt", map_location="cpu")
        self.graph= torch.load(data_args.graph_path, map_location="cpu")
        self.graph.cemb=self.graph.GCOdinemb
        self.HL = self.graph.HL2
        self.GBATT = self.graph.HL1
        print(self.graph)
        #import error

    @classmethod
    def load(cls, tokenizer: PreTrainedTokenizer, data_args: DataArguments, is_query: bool = False,
             cache_dir: str = None):
        data_files = [data_args.query_path] if is_query else [data_args.corpus_path]
        ext = os.path.splitext(data_files[0])[1]

        if ext in [".jsonl", ".json"]:
            if not is_query:
                raise ValueError('not implemented')
                return JsonlInferDataset(tokenizer, data_args, is_query, cache_dir)
            else:
                return JsonlQueryDataset(tokenizer, data_args, is_query, cache_dir)
        elif ext in [".tsv", ".txt", ".csv"]:
            if not is_query:
                return TsvInferDataset(tokenizer, data_args, is_query, cache_dir)
            else:
                return TsvQueryDataset(tokenizer, data_args, is_query, cache_dir)
        else:
            raise ValueError("Unsupported dataset file extension {}".format(ext))
    def get_node_emb_attn(self, node_ids):
        """根据节点索引提取对应的cemb和cembatt"""
        valid_node_ids = [idx for idx in node_ids if 0 <= idx < self.graph.num_nodes]
        if not valid_node_ids:
            return torch.empty(0, 8, 768), torch.empty(0, 8)

        node_embs = self.graph.cemb[valid_node_ids]  # [num_nodes, 8, 768]
        node_attns = self.graph.cembatt[valid_node_ids]  # [num_nodes, 8]
        return node_embs, node_attns

    def _process_func(self, example):
        #print(example)
        example_id = str(example["id"])
        # import error 断点处

        if 'text' in example:
            # 1. 保留原有tokenize逻辑（可根据需要删除，仅保留索引逻辑）
            if isinstance(example['text'], str):
                tokenized = self.tokenizer(example['text'], padding='max_length', truncation=True,
                                           max_length=self.max_len)
            else:
                tokenized = self.tokenizer.encode_plus(example['text'], truncation='only_first', padding='max_length',
                                                       max_length=self.max_len)
            tokenized['edge'] = torch.tensor([[], []]).long()

            # 2. 核心修改：通过example_id索引label_embeddings和label_attention_masks
            # 转换example_id为整数索引（需确保example_id是0-39的整数，对应label_embeddings的40个标签）
            try:
                idx = int(example_id)
                # 从graph中提取对应索引的label嵌入和attention mask
                #print(self.graph.label_embeddings[idx])
                label_emb = self.graph.label_embeddings[idx].unsqueeze(0)   # 形状：[1,8, 768]
                label_attn = self.graph.label_attention_masks[idx].unsqueeze(0)  # 形状：[8]
                #print({
                #    "text_id": example_id,
                #    'emb': label_emb,  # 标签嵌入
                #    'edge_index': torch.tensor([[], []], dtype=torch.long),
                #    'attn': label_attn,  # 标签attention mask
                #    "HL": self.HL
                ##})
                print(222222222222222222222222222222222)
                #import error
                #return 1

                # 按要求格式返回（替换原有return）
                return {
                    "text_id": example_id,
                    'emb': label_emb,  # 标签嵌入
                    'edge_index': torch.tensor([[], []], dtype=torch.long),
                    'attn': label_attn,  # 标签attention mask
                    "HL&GBATT":[torch.tensor([], device="cpu"),self.GBATT]
                    #"HL": torch.tensor([], device="cpu"),
                    #"GBATT":self.GBATT
                }
            except ValueError:
                # 处理example_id非整数的异常
                raise ValueError(f"example_id {example_id} 不是有效整数，无法索引label_embeddings")
            except IndexError:
                # 处理索引超出范围（label_embeddings共40个，索引0-39）
                raise IndexError(f"example_id {example_id} 超出label_embeddings范围（0-39）")

        else:

            if isinstance(example['x1'], str):
                tokenized = self.tokenizer(example['x1'], padding='max_length', truncation=True,
                                           max_length=self.max_len)
            else:
                x1_node_ids = [example['x1'][0]]


                x1_emb, x1_attn = self.get_node_emb_attn(x1_node_ids)
                edge1 = torch.tensor([[],[]], dtype=torch.long)

                HL_idx = self.HL[x1_node_ids[0]]
                # print(HL_idx)
                # print(HL_idx.shape)
                HL1 = self.graph.cemb[HL_idx][:, 0, :]

                G = {"text_id": example_id,'emb': x1_emb, 'attn': x1_attn,
                     'edge_index': edge1,"HL": HL1,"HL&GBATT":[torch.tensor(HL1, device="cpu"),self.GBATT]}
            #print(G)
            #import error
            return G
            #return {"text_id": example_id, 'x1': G}

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        return self._process_func(self.dataset[index])


class JsonlInferDataset(InferenceDataset):

    def __init__(self, tokenizer: PreTrainedTokenizer, data_args: DataArguments, is_query: bool = False, cache_dir: str = None):
        super(JsonlInferDataset, self).__init__(tokenizer, data_args, is_query, cache_dir)

        assert len(self.data_files) == 1

        self.dataset = []
        with open(self.data_files[0]) as f:
            readin = f.readlines()
            for line in tqdm(readin):
                self.dataset.append(json.loads(line))

        self.all_columns = self.dataset[0].keys()


# class JsonlQueryDataset(InferenceDataset):

#     def __init__(self, tokenizer: PreTrainedTokenizer, data_args: DataArguments, is_query: bool = False, cache_dir: str = None):
#         super(JsonlQueryDataset, self).__init__(tokenizer, data_args, is_query, cache_dir)

#         assert len(self.data_files) == 1

#         self.dataset = []
#         with open(self.data_files[0]) as f:
#             readin = f.readlines()
#             for idd, line in enumerate(tqdm(readin)):
#                 tmp = json.loads(line)
#                 self.dataset.append({'id':f'q_{idd}', 'text':tmp['q_text']})
#                 self.dataset.append({'id':f'k_{idd}', 'text':tmp['k_text']})

#         self.all_columns = ['id', 'text']


class JsonlQueryDataset(InferenceDataset):

    def __init__(self, tokenizer: PreTrainedTokenizer, data_args: DataArguments, is_query: bool = False, cache_dir: str = None):
        super(JsonlQueryDataset, self).__init__(tokenizer, data_args, is_query, cache_dir)

        assert len(self.data_files) == 1

        self.dataset = []
        with open(self.data_files[0]) as f:
            readin = f.readlines()
            for idd, line in enumerate(tqdm(readin)):
                tmp = json.loads(line)
                self.dataset.append(tmp)
                # self.dataset.append({'id':f'q_{idd}', 'text':tmp['q_text']})
                # self.dataset.append({'id':f'k_{idd}', 'text':tmp['k_text']})

        self.all_columns = ['id', 'text', 'n_text']


class TsvInferDataset(InferenceDataset):

    def __init__(self, tokenizer: PreTrainedTokenizer, data_args: DataArguments,
                 is_query: bool = False, cache_dir: str = None):
        super(TsvInferDataset, self).__init__(tokenizer, data_args, is_query,
                                         cache_dir)
        self.all_columns = data_args.query_column_names if is_query else data_args.doc_column_names
        if self.all_columns is not None:
            self.all_columns = self.all_columns.split(',')
        # set doc column name to be None for nq/trivia
        self.dataset = load_dataset(
            "csv",
            data_files=self.data_files,
            streaming=False,
            column_names=self.all_columns,
            delimiter='\t',
            cache_dir=cache_dir
        )["train"]
        
        if self.all_columns is None:
            self.all_columns = self.dataset[0].keys()
        if 'id' not in self.all_columns:
            ids = list(range(len(self.dataset)))
            self.dataset = self.dataset.add_column('id', ids)
            self.all_columns = ['id']+self.all_columns

class TsvQueryDataset(InferenceDataset):

    def __init__(self, tokenizer: PreTrainedTokenizer, data_args: DataArguments,
                 is_query: bool = False, cache_dir: str = None):
        super(TsvQueryDataset, self).__init__(tokenizer, data_args, is_query,
                                         cache_dir)
        self.all_columns = data_args.query_column_names
        if self.all_columns is not None:
            self.all_columns = self.all_columns.split(',')
        # set doc column name to be None for nq/trivia
        self.dataset = load_dataset(
            "csv",
            data_files=self.data_files,
            streaming=False,
            column_names=self.all_columns,
            delimiter='\t',
            cache_dir=cache_dir
        )["train"]

        if 'id' not in self.all_columns:
            ids = list(range(len(self.dataset)))
            self.dataset = self.dataset.add_column('id', ids)
            self.all_columns = ['id']+self.all_columns
