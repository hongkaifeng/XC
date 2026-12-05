import glob
import os
import pickle
from contextlib import nullcontext
from typing import Dict, List
import logging

import faiss
import numpy as np
import torch
from torch.cuda import amp
from torch.utils.data import DataLoader, IterableDataset
from tqdm import tqdm
from transformers.trainer_pt_utils import IterableDatasetShard

from ..arguments import DenseEncodingArguments as EncodingArguments
from ..dataset import EncodeCollator
from ..modeling import DenseModelForInference, DenseOutput

logger = logging.getLogger(__name__)

from IPython import embed


def move_batch_to_device(batch, device):
    """
    将batch中的所有PyTorch张量递归移到指定设备（GPU/CPU）
    适配你的batch结构：包含字典/列表嵌套的张量

    Args:
        batch: 待迁移的batch数据（字典/列表嵌套结构）
        device: torch.device对象（如cuda:0/cpu）
    Returns:
        迁移后的batch（结构与原batch一致，所有张量在指定设备）
    """
    if isinstance(batch, torch.Tensor):
        # 处理单个张量
        return batch.to(device, non_blocking=True)
    elif isinstance(batch, dict):
        # 处理字典：递归迁移每个value
        return {
            k: move_batch_to_device(v, device)
            for k, v in batch.items()
        }
    elif isinstance(batch, list):
        # 处理列表：递归迁移每个元素
        return [
            move_batch_to_device(item, device)
            for item in batch
        ]
    elif isinstance(batch, tuple):
        # 处理元组：递归迁移每个元素（转为列表再转回元组）
        return tuple(
            move_batch_to_device(item, device)
            for item in batch
        )
    else:
        # 非张量类型（如字符串/数字）直接返回
        return batch


# ======================
# 集成到你的推理代码中（修复error模块问题 + GPU迁移）
# ======================
def doc_embedding_inference(self):
    # 1. 设置GPU设备（自动检测CUDA）
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    self.model.to(device)  # 模型移到GPU
    self.model.eval()

    lookup_indices = []
    encoded = []

    # 2. 遍历dataloader（删除import error这行！）
    for (batch_ids, batch) in tqdm(self.dataloader, disable=self.args.local_process_index > 0):
        lookup_indices.extend(batch_ids)
        print(f"原始batch设备: {batch}")  # 可选：打印原始batch

        # 3. 核心：将batch所有张量移到GPU
        batch = move_batch_to_device(batch, device)
        print(f"迁移后batch设备: {batch['G'][0]['emb'].device}")  # 验证：检查emb张量设备

        # 4. 模型推理（修复amp导入 + 删除import error）
        autocast_ctx = amp_autocast() if self.args.fp16 else nullcontext()
        with autocast_ctx:
            with torch.no_grad():
                # 传入GPU上的batch进行推理
                model_output: DenseOutput = self.model(passage=batch)
                # 将输出移回CPU并转为numpy（避免GPU显存占用）
                encoded.append(model_output.p_reps.cpu().detach().numpy())


def move_to_device(data, device):
    """
    递归地将数据结构（字典/列表/张量）中的所有tensor移动到指定设备

    Args:
        data: 任意数据结构（dict/list/tensor）
        device: 目标设备（如torch.device('cuda:0')）

    Returns:
        处理后的数据结构，所有tensor已移到指定设备
    """
    if isinstance(data, torch.Tensor):
        return data.to(device, non_blocking=True)  # non_blocking加速数据传输
    elif isinstance(data, dict):
        return {k: move_to_device(v, device) for k, v in data.items()}
    elif isinstance(data, list):
        return [move_to_device(item, device) for item in data]
    elif isinstance(data, tuple):
        return tuple(move_to_device(item, device) for item in data)
    else:
        return data  # 非tensor类型直接返回


class Retriever:

    def __init__(self, model, corpus_dataset, args):
        logger.info("Initializing retriever")
        self.model = model
        self.corpus_dataset = corpus_dataset
        self.args = args
        self.doc_lookup = []
        self.query_lookup = []

        # 关键修复1：初始化index属性为None（避免属性不存在）
        self.index = None

        self.model = model.to(self.args.device)
        self.model.eval()

    def _initialize_faiss_index(self, dim: int):
        """初始化FAISS索引（确保index属性被正确赋值）"""
        logger.info(f"Initializing FAISS index with dimension: {dim}")
        cpu_index = faiss.IndexFlatIP(dim)
        self.index = cpu_index

    def _move_index_to_gpu(self):
        """将索引移到GPU（仅主进程执行）"""
        if self.index is None:
            logger.warning("Index not initialized, skip moving to GPU")
            return

        logger.info("Moving index to GPU")
        ngpu = faiss.get_num_gpus()
        if ngpu == 0:
            logger.warning("No GPU available, keep index on CPU")
            return

        gpu_resources = []
        for i in range(ngpu):
            res = faiss.StandardGpuResources()
            gpu_resources.append(res)
        co = faiss.GpuMultipleClonerOptions()
        co.shard = True
        co.usePrecomputed = False
        vres = faiss.GpuResourcesVector()
        vdev = faiss.Int32Vector()
        for i in range(0, ngpu):
            vdev.push_back(i)
            vres.push_back(gpu_resources[i])
        self.index = faiss.index_cpu_to_gpu_multiple(vres, vdev, self.index, co)

    def doc_embedding_inference(self):
        """文档嵌入推理"""
        n_gpus = torch.cuda.device_count()
        dp = (n_gpus > 1)
        if dp:
            logger.info('Data parallel across GPUs')
            self.model = torch.nn.DataParallel(self.model)

        if self.corpus_dataset is None:
            raise ValueError("No corpus dataset provided")

        if self.args.world_size > 1:
            self.corpus_dataset = IterableDatasetShard(
                self.corpus_dataset,
                batch_size=self.args.per_device_eval_batch_size,
                drop_last=False,
                num_processes=self.args.world_size,
                process_index=self.args.process_index
            )

        dataloader = DataLoader(
            self.corpus_dataset,
            batch_size=self.args.eval_batch_size,
            collate_fn=EncodeCollator(),
            num_workers=self.args.dataloader_num_workers,
            pin_memory=self.args.dataloader_pin_memory,
        )

        encoded = []
        lookup_indices = []

        for (batch_ids, batch) in tqdm(dataloader, disable=self.args.local_process_index > 0):
            lookup_indices.extend(batch_ids)
            device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
            batch = move_to_device(batch, device)

            with amp_autocast() if self.args.fp16 else nullcontext():
                with torch.no_grad():
                    model_output: DenseOutput = self.model(passage=batch)
                    encoded.append(model_output.p_reps.cpu().detach().numpy())

        logger.info('Inference Over!')
        encoded = np.concatenate(encoded)
        logger.info('Concate Over!')

        # 确保输出目录存在
        os.makedirs(self.args.output_dir, exist_ok=True)
        output_file = os.path.join(
            self.args.output_dir,
            f"{self.args.retrieve_domain}.embeddings.corpus.rank.{self.args.process_index}"
        )
        with open(output_file, 'wb') as f:
            pickle.dump((encoded, lookup_indices), f, protocol=4)

        del encoded
        del lookup_indices

        if self.args.world_size > 1:
            torch.distributed.barrier()

    def init_index_and_add(self, partition: str = None):
        """初始化索引并添加文档嵌入（仅主进程执行）"""
        if self.args.process_index != 0:
            logger.warning("Only process 0 can initialize index, skip")
            return

        # 加载所有分片的文档嵌入
        partitions = [partition] if partition else glob.glob(
            os.path.join(self.args.output_dir, f"{self.args.retrieve_domain}.embeddings.corpus.rank.*")
        )
        print(partitions)
        if not partitions:
            raise ValueError("No corpus embedding files found!")

        for i, part in enumerate(partitions):
            with open(part, 'rb') as f:
                encoded, lookup_indices = pickle.load(f)

            # 初始化索引（仅第一次循环）
            if i == 0:
                dim = encoded.shape[1]
                self._initialize_faiss_index(dim)

            # 添加嵌入到索引
            self.index.add(encoded)
            self.doc_lookup.extend(lookup_indices)

        logger.info(f"Finish adding {len(self.doc_lookup)} documents to index")

        # 移到GPU（如果启用）
        if self.args.use_gpu:
            self._move_index_to_gpu()

    @classmethod
    def build_all(cls, model, corpus_dataset, args):
        retriever = cls(model, corpus_dataset, args)
        retriever.doc_embedding_inference()
        if args.process_index == 0:
            retriever.init_index_and_add()
        if args.world_size > 1:
            torch.distributed.barrier()
        return retriever

    @classmethod
    def build_embeddings(cls, model, corpus_dataset, args):
        retriever = cls(model, corpus_dataset, args)
        retriever.doc_embedding_inference()
        return retriever

    @classmethod
    def from_embeddings(cls, model, args):
        retriever = cls(model, None, args)
        if args.process_index == 0:
            retriever.init_index_and_add()
        if args.world_size > 1:
            torch.distributed.barrier()
        return retriever

    def reset_index(self):
        """重置索引"""
        if self.index:
            self.index.reset()
        self.doc_lookup = []
        self.query_lookup = []

    def query_embedding_inference(self, query_dataset):
        """查询嵌入推理"""
        if self.args.world_size > 1:
            query_dataset = IterableDatasetShard(
                query_dataset,
                batch_size=self.args.per_device_eval_batch_size,
                drop_last=False,
                num_processes=self.args.world_size,
                process_index=self.args.process_index
            )

        device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        dataloader = DataLoader(
            query_dataset,
            batch_size=self.args.eval_batch_size,
            collate_fn=EncodeCollator(),
            num_workers=self.args.dataloader_num_workers,
            pin_memory=self.args.dataloader_pin_memory,
        )

        encoded = []
        lookup_indices = []

        for (batch_ids, batch) in tqdm(dataloader, disable=self.args.local_process_index > 0):
            lookup_indices.extend(batch_ids)
            with amp_autocast() if self.args.fp16 else nullcontext():
                with torch.no_grad():
                    batch = move_to_device(batch, device)
                    model_output: DenseOutput = self.model(query=batch)
                    encoded.append(model_output.q_reps.cpu().detach().numpy())

        encoded = np.concatenate(encoded)

        # 保存查询嵌入
        output_file_path = os.path.join(
            self.args.output_dir,
            f"embeddings.query.rank.{self.args.process_index}"
        )
        os.makedirs(os.path.dirname(output_file_path), exist_ok=True)
        with open(output_file_path, 'wb') as f:
            pickle.dump((encoded, lookup_indices), f, protocol=4)

        if self.args.world_size > 1:
            torch.distributed.barrier()

    def search(self, topk: int = 10):
        """搜索（仅主进程执行，增加严格的初始化检查）"""
        logger.info("Searching")

        # 关键修复2：严格检查index初始化状态
        if self.index is None:
            if self.args.process_index == 0:
                raise ValueError("Index is not initialized! Please call init_index_and_add() first.")
            else:
                # 非主进程直接返回空结果
                logger.warning("Non-main process (process_index != 0) has no index, return empty results")
                return {}

        # 加载所有查询嵌入分片
        encoded = []
        self.query_lookup = []  # 重置避免重复
        for i in range(self.args.world_size):
            query_file = os.path.join(self.args.output_dir, f"embeddings.query.rank.{i}")
            if not os.path.exists(query_file):
                logger.warning(f"Query embedding file {query_file} not found, skip")
                continue
            with open(query_file, 'rb') as f:
                data = pickle.load(f)
            encoded.append(data[0])
            self.query_lookup.extend(data[1])

        if not encoded:
            raise ValueError("No query embeddings found!")

        encoded = np.concatenate(encoded)

        # 执行搜索
        D, I = self.index.search(encoded, topk)

        # 构建结果字典
        return_dict = {}
        original_indices = np.array(self.doc_lookup)[I]

        for q, (scores_per_q, doc_indices_per_q) in enumerate(zip(D, original_indices)):
            if q >= len(self.query_lookup):
                break
            qid = str(self.query_lookup[q])
            return_dict[qid] = {}
            for doc_index, score in zip(doc_indices_per_q, scores_per_q):
                return_dict[qid][str(doc_index)] = float(score)

        return return_dict

    def retrieve(self, query_dataset, topk: int = 10):
        """主检索函数"""
        self.query_embedding_inference(query_dataset)
        results = {}

        # 仅主进程执行搜索
        if self.args.process_index == 0:
            results = self.search(topk)

        if self.args.world_size > 1:
            torch.distributed.barrier()

        return results


def merge_retrieval_results_by_score(results: List[Dict[str, Dict[str, float]]], topk: int = 100):
    """
    Merge retrieval results from multiple partitions of document embeddings and keep topk.
    """
    merged_results = {}
    for result in results:
        for qid in result:
            if qid not in merged_results:
                merged_results[qid] = {}
            for doc_id in result[qid]:
                if doc_id not in merged_results[qid]:
                    merged_results[qid][doc_id] = result[qid][doc_id]
    for qid in merged_results:
        merged_results[qid] = {k: v for k, v in sorted(merged_results[qid].items(), key=lambda x: x[1], reverse=True)[:topk]}
    return merged_results


class SuccessiveRetriever(Retriever):

    def __init__(self, model: DenseModelForInference, corpus_dataset: IterableDataset, args: EncodingArguments):
        super().__init__(model, corpus_dataset, args)

    @classmethod
    def from_embeddings(cls, model: DenseModelForInference, args: EncodingArguments):
        retriever = cls(model, None, args)
        return retriever

    def retrieve(self, query_dataset: IterableDataset, topk: int = 100):
        self.query_embedding_inference(query_dataset)
        del self.model
        torch.cuda.empty_cache()
        final_result = {}
        if self.args.process_index == 0:
            all_partitions = glob.glob(os.path.join(self.args.output_dir, "embeddings.corpus.rank.*"))
            for partition in all_partitions:
                logger.info("Loading partition {}".format(partition))
                self.init_index_and_add(partition)
                cur_result = self.search(topk)
                self.reset_index()
                final_result = merge_retrieval_results_by_score([final_result, cur_result], topk)
        if self.args.world_size > 1:
            torch.distributed.barrier()
        return final_result
