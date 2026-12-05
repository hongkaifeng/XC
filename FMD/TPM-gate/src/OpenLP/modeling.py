import json
import os
import copy
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch import Tensor
import torch.distributed as dist

from transformers import AutoModel, BatchEncoding, PreTrainedModel, AutoModelForMaskedLM, AutoConfig, PretrainedConfig
from transformers.modeling_outputs import ModelOutput
from transformers.models.bert.modeling_bert import BertOnlyMLMHead

from typing import Optional, Dict, List

from .arguments import ModelArguments, DataArguments, \
    DenseTrainingArguments as TrainingArguments
import logging

#from OpenLB.models import AutoModels
from OpenLP.models import AutoModels

from IPython import embed

logger = logging.getLogger(__name__)


@dataclass
class DenseOutput(ModelOutput):
    q_reps: Tensor = None
    p_reps: Tensor = None
    loss: Tensor = None
    scores: Tensor = None
    target: Tensor = None


class LinearClassifier(nn.Module):
    def __init__(
            self,
            input_dim: int = 768,
            output_dim: int = 768
    ):
        super(LinearClassifier, self).__init__()
        self.linear = nn.Linear(input_dim, output_dim)

        self._config = {'input_dim': input_dim, 'output_dim': output_dim}

    def forward(self, h: Tensor = None):
        if h is not None:
            return self.linear(h)
        else:
            raise ValueError

    def load(self, ckpt_dir: str):
        if ckpt_dir is not None:
            _classifier_path = os.path.join(ckpt_dir, 'classifier.pt')
            if os.path.exists(_classifier_path):
                logger.info(f'Loading Classifier from {ckpt_dir}')
                state_dict = torch.load(os.path.join(ckpt_dir, 'classifier.pt'), map_location='cpu')
                self.load_state_dict(state_dict)
                return
        logger.info("Training Classifier from scratch")
        return

    def save_classifier(self, save_path):
        torch.save(self.state_dict(), os.path.join(save_path, 'classifier.pt'))
        with open(os.path.join(save_path, 'classifier_config.json'), 'w') as f:
            json.dump(self._config, f)


class LinearPooler(nn.Module):
    def __init__(
            self,
            input_dim: int = 768,
            output_dim: int = 768,
            tied=True
    ):
        super(LinearPooler, self).__init__()
        self.linear = nn.Sequential(
            nn.Linear(input_dim, output_dim),
            nn.ReLU(),
            nn.Linear(input_dim, output_dim)
        )
        self._config = {'input_dim': input_dim, 'output_dim': output_dim}

    def forward(self, p: Tensor = None):
        if p is not None:
            return self.linear(p)
        else:
            raise ValueError

    def load(self, ckpt_dir: str):
        if ckpt_dir is not None:
            _pooler_path = os.path.join(ckpt_dir, 'pooler.pt')
            if os.path.exists(_pooler_path):
                logger.info(f'Loading Pooler from {ckpt_dir}')
                state_dict = torch.load(os.path.join(ckpt_dir, 'pooler.pt'), map_location='cpu')
                self.load_state_dict(state_dict)
                return
        logger.info("Training Pooler from scratch")
        return

    def save_pooler(self, save_path):
        torch.save(self.state_dict(), os.path.join(save_path, 'pooler.pt'))
        with open(os.path.join(save_path, 'pooler_config.json'), 'w') as f:
            json.dump(self._config, f)


class DenseModel(nn.Module):
    def __init__(
            self,
            lm: PreTrainedModel,
            pooler: nn.Module = None,
            model_args: ModelArguments = None,
            data_args: DataArguments = None,
            train_args: TrainingArguments = None,
    ):
        super().__init__()

        self.lm = lm
        self.pooler = pooler

        self.cross_entropy = nn.CrossEntropyLoss(reduction='mean')

        self.model_args = model_args
        self.train_args = train_args
        self.data_args = data_args

        if train_args.negatives_x_device:
            if not dist.is_initialized():
                raise ValueError('Distributed training has not been initialized for representation all gather.')
            self.process_rank = dist.get_rank()
            self.world_size = dist.get_world_size()

    def forward(
            self,
            G1,
            G2,
    ):


        G1_hidden, G1_reps = self.encode(G1["G1"])

        G2_hidden, G2_reps = self.encode(G2["G2"])


        mainnodeQ = []
        #import error
        mainnodeK = []

        bias = 0


        if G1_reps is None:  # or G2_reps is None:
            return DenseOutput(
                q_reps=G1_reps.contiguous(),
                # p_reps=G2_reps.contiguous()
            )

        if self.train_args.negatives_x_device:
            G1_reps = self.dist_gather_tensor(G1_reps)
            G2_reps = self.dist_gather_tensor(G2_reps)

        scores = torch.matmul(G1_reps, G2_reps.transpose(0, 1))

        target = torch.arange(
            scores.size(0),
            device=scores.device,
            dtype=torch.long
        )

        if scores.shape[0] != scores.shape[1]:
            # otherwise in batch neg only
            target = target * (1 + self.data_args.hn_num)
        # print(scores)
        # print(target)
        loss = self.cross_entropy(scores, target)
        #print("loss1", loss)



        return DenseOutput(
            loss=loss,
            scores=scores,
            target=target,
            q_reps=G1_reps.contiguous(),
            p_reps=G2_reps.contiguous()
        )

    def encode(self, psg):
        if psg is None:
            return None, None
        # psg = BatchEncoding(psg)
        # print("psg")
        # print(psg)
        # return error
        psg = {"G": psg}
        # print(psg['center_input']['input_ids'].shape)
        #print(psg)
        #import error
        psg_out = self.lm(**psg)
        # print('psg_out')
        # print(psg_out.last_hidden_state.shape)

        if 1:
            # BERT, Graphformers
            # print("BERT, Graphformers")
            p_hidden = psg_out.last_hidden_state
            if self.pooler is not None:
                p_reps = self.pooler(p=p_hidden[:, 0])  # D * d
            else:
                p_reps = p_hidden[:, 0]
        else:
            # BERT+SAGE
            # print("BERT+SAGE")
            p_reps = psg_out
            p_hidden = None

        return p_hidden, p_reps

    @staticmethod
    def build_pooler(model_args):
        pooler = LinearPooler(
            model_args.projection_in_dim,
            model_args.projection_out_dim
        )
        pooler.load(model_args.model_name_or_path)
        return pooler

    @classmethod
    def build(
            cls,
            model_args: ModelArguments,
            data_args: DataArguments,
            train_args: TrainingArguments,
            **hf_kwargs,
    ):
        # load model
        # lm = AutoModel.from_pretrained(model_args.model_name_or_path, **hf_kwargs)
        # print(9999999999999999999999999999999999999)
        # print(model_args.model_name_or_path)
        hf_kwargs.update({"attn_implementation": "eager"})
        lm = AutoModels[model_args.model_type].from_pretrained(model_args.model_name_or_path, **hf_kwargs)

        # add neighbor_mask_ratio
        if model_args.model_type in ['graphformer', 'SGformer', 'GCLSformer']:
            lm.bert.neighbor_mask_ratio = model_args.neighbor_mask_ratio

        if model_args.add_pooler:
            pooler = cls.build_pooler(model_args)
        else:
            pooler = None

        model = cls(
            lm=lm,
            pooler=pooler,
            model_args=model_args,
            data_args=data_args,
            train_args=train_args,
        )
        return model

    def save(self, output_dir: str):
        self.lm.save_pretrained(output_dir)

        if self.model_args.add_pooler:
            self.pooler.save_pooler(output_dir)

    def dist_gather_tensor(self, t: Optional[torch.Tensor]):
        if t is None:
            return None
        t = t.contiguous()

        all_tensors = [torch.empty_like(t) for _ in range(self.world_size)]
        dist.all_gather(all_tensors, t)

        all_tensors[self.process_rank] = t
        all_tensors = torch.cat(all_tensors, dim=0)

        return all_tensors


class DenseModelForInference(DenseModel):
    POOLER_CLS = LinearPooler

    def __init__(
            self,
            lm: PreTrainedModel,
            pooler: nn.Module = None,
            model_args: ModelArguments = None,
            **kwargs,
    ):
        nn.Module.__init__(self)
        self.lm = lm
        self.pooler = pooler
        self.model_args = model_args

    @torch.no_grad()
    def encode(self, psg):
        #print(type(psg))
        #print(len(psg))
        #print(psg)
        #return error
        #psg={'input_ids':psg['center_input']['input_ids'],'attention_mask':psg['center_input']['attention_mask'],'edge':torch.tensor([[],[]]).long()}

        #for i in psg:
            #print(i)
        return super(DenseModelForInference, self).encode(psg['G'])
    
    def forward(
            self,
            query: Dict[str, Tensor] = None,
            passage: Dict[str, Tensor] = None,
    ):
        print(query)
        print(passage)
        if query ==None:
            q_reps=None
        else:
            q_hidden, q_reps = self.encode(query)
        if passage ==None:
            p_reps=None
        else:
            p_hidden, p_reps = self.encode(passage)
        return DenseOutput(q_reps=q_reps, p_reps=p_reps)

    @classmethod
    def build(
            cls,
            model_name_or_path: str = None,
            model_args: ModelArguments = None,
            data_args: DataArguments = None,
            train_args: TrainingArguments = None,
            **hf_kwargs,
    ):
        assert model_name_or_path is not None or model_args is not None
        if model_name_or_path is None:
            model_name_or_path = model_args.model_name_or_path
        hf_kwargs.update({"attn_implementation": "eager"})
        # load local
        logger.info(f'try loading tied weight')
        logger.info(f'loading model weight from {model_name_or_path}')
        # lm = AutoModel.from_pretrained(model_name_or_path, **hf_kwargs)
        lm = AutoModels[model_args.model_type].from_pretrained(model_args.model_name_or_path, **hf_kwargs)

        # add neighbor_mask_ratio
        if model_args.model_type in ['graphformer', 'SGformer', 'GCLSformer']:
            lm.bert.neighbor_mask_ratio = 0

        pooler_weights = os.path.join(model_name_or_path, 'pooler.pt')
        pooler_config = os.path.join(model_name_or_path, 'pooler_config.json')
        if not model_args.add_pooler:
            pooler = None
        elif os.path.exists(pooler_weights) and os.path.exists(pooler_config):
            logger.info(f'found pooler weight and configuration')
            with open(pooler_config) as f:
                pooler_config_dict = json.load(f)
            pooler = cls.POOLER_CLS(**pooler_config_dict)
            pooler.load(model_name_or_path)
        else:
            pooler = None

        model = cls(
            lm=lm,
            pooler=pooler,
            model_args=model_args
        )
        return model


class DenseRerankModel(DenseModel):
    '''
    This class is only for reranking test phase.
    '''
    def __init__(
            self,
            lm: PreTrainedModel,
            pooler: nn.Module = None,
            model_args: ModelArguments = None,
            data_args: DataArguments = None,
            train_args: TrainingArguments = None,
    ):
        super().__init__(lm, pooler, model_args, data_args, train_args)

    def forward(
            self,
            query: Dict[str, Tensor] = None,
            keys: Dict[str, Tensor] = None,
    ):
        #if keys["eval"] == 1:
        if 1:
            # print("===========================")
            # print(query)
            # print("============================")
            # print(keys)
            # G1_hidden, G1_reps = self.encode(G1["G1"])
            # G2_hidden, G2_reps = self.encode(G2["G2"])
            q_hidden, q_reps = self.encode(query["G1"])
            p_hidden, p_reps = self.encode(keys["G2"])

            if q_reps is None or p_reps is None:
                return DenseOutput(
                    q_reps=q_reps,
                    p_reps=p_reps
                )

            if self.train_args.negatives_x_device:
                q_reps = self.dist_gather_tensor(q_reps)
                p_reps = self.dist_gather_tensor(p_reps)
            bias = 0
            mainnodeQ = []
            for i in query["G1"]:
                # print(i["edge"])
                mainnodeQ.append(bias)
                bias += len(i['input_ids'])
            bias = 0
            # print(q_reps.size())
            # print((p_reps.size()))
            q_reps = q_reps
            # scores = torch.matmul(q_reps, p_reps.transpose(0, 1))
            scores = torch.matmul(q_reps.unsqueeze(1),
                                  p_reps.view(q_reps.shape[0], -1, q_reps.shape[1]).transpose(1, 2)).squeeze(1)

            target = torch.arange(
                scores.size(0),
                device=scores.device,
                dtype=torch.long
            )
            if scores.shape[0] != scores.shape[1]:
                # otherwise in batch neg only
                target = target * (1 + self.data_args.hn_num)
            #print(target)
            #print(scores)
            #loss = self.cross_entropy(scores, target)
            # print("target")
            # print(keys)

            #print("验证moding")
            target = keys['label_mask']
            loss = torch.FloatTensor([0])

            # print(keys['label_mask'])
            return DenseOutput(
                loss=loss,
                scores=scores,
                target=target,
                q_reps=q_reps,
                p_reps=p_reps
            )
        else:
            G1_hidden, G1_reps = self.encode(query["G1"])
            G2_hidden, G2_reps = self.encode(keys["G2"])

            edges = []
            mainnodeQ = []
            mainnodeK = []
            num_edge = 0
            num_nodes = 0
            bias = 0
            for i in query["G1"]:
                # print(i["edge"])
                mainnodeQ.append(bias)
                bias += len(i['input_ids'])
            bias = 0
            # import error
            for i in keys["G2"]:
                mainnodeK.append(bias)
                bias += len(i['input_ids'])
            # G1_mainreps = G1_reps[mainnodeQ]
            # G2_mainreps = G2_reps[mainnodeK]
            G1_mainreps = G1_reps
            G2_mainreps = G2_reps
            # print(len(G1_mainreps),len(G2_mainreps))
            if G1_reps is None:  # or G2_reps is None:
                return DenseOutput(
                    q_reps=G1_reps.contiguous(),
                    # p_reps=G2_reps.contiguous()
                )
            # print("neg size")
            # print(G1_mainreps.size())
            # print(G2_mainreps.size())
            if self.train_args.negatives_x_device:
                G1_reps = self.dist_gather_tensor(G1_reps)
                G2_reps = self.dist_gather_tensor(G2_reps)
            scores = torch.matmul(G1_mainreps, G2_mainreps.transpose(0, 1))
            #print(scores)
            target = torch.arange(
                scores.size(0),
                device=scores.device,
                dtype=torch.long
            )
            # print(G1_mainreps)
            # print(G1_mainreps.shape)
            # print("scores in moding")
            # print(scores)
            # print("target")
            # print(target.device)
            # print(target.shape)
            # print(scores.shape[0], scores.shape[1])
            # raise ValueError('stop')

            if scores.shape[0] != scores.shape[1]:
                # otherwise in batch neg only
                target = target * (1 + self.data_args.hn_num)

            loss = self.cross_entropy(scores, target)
            if self.training and self.train_args.negatives_x_device:
                loss = loss * self.world_size  # counter average weight reduction
            # print("densemodel output")
            print("loss", loss)
            # print(DenseOutput(loss=loss,scores=scores,target=target,q_reps=q_reps.contiguous(),p_reps=p_reps.contiguous()))
            # return 0
            return DenseOutput(
                loss=loss,
                scores=scores,
                target=target,
                q_reps=G1_reps.contiguous(),
                p_reps=G2_reps.contiguous()
            )



    def forwarda(
            self,
            query: Dict[str, Tensor] = None,
            keys: Dict[str, Tensor] = None,
    ):
        #print("===========================")
        #print(query)
        #print("============================")
        #print(keys)
        #G1_hidden, G1_reps = self.encode(G1["G1"])
        #G2_hidden, G2_reps = self.encode(G2["G2"])
        q_hidden, q_reps = self.encode(query["G1"])
        p_hidden, p_reps = self.encode(keys["G2"])

        if q_reps is None or p_reps is None:
            return DenseOutput(
                q_reps=q_reps,
                p_reps=p_reps
            )

        if self.train_args.negatives_x_device:
            q_reps = self.dist_gather_tensor(q_reps)
            p_reps = self.dist_gather_tensor(p_reps)
        bias = 0
        mainnodeQ=[]
        for i in query["G1"]:
            #print(i["edge"])
            mainnodeQ.append(bias)
            bias += len(i['input_ids'])
        bias = 0
        #print(q_reps.size())
        #print((p_reps.size()))
        q_reps = q_reps
        # scores = torch.matmul(q_reps, p_reps.transpose(0, 1))
        scores = torch.matmul(q_reps.unsqueeze(1), p_reps.view(q_reps.shape[0], -1, q_reps.shape[1]).transpose(1, 2)).squeeze(1)


        target = torch.arange(
            scores.size(0),
            device=scores.device,
            dtype=torch.long
        )
        if scores.shape[0] != scores.shape[1]:
            # otherwise in batch neg only
            target = target * (1 + self.data_args.hn_num)
        print(target)
        print(scores)
        loss = self.cross_entropy(scores, target)
        #print("target")
        #print(keys)
        if keys["eval"] == 1:
            print("验证moding")
            target=keys['label_mask']
            loss=torch.FloatTensor([0])

        #print(keys['label_mask'])
        return DenseOutput(
            loss=loss,
            scores=scores,
            target=target,
            q_reps=q_reps,
            p_reps=p_reps
        )


# 替换 loss = self.cross_entropy(scores, target)
def contrastive_loss(scores, margin=0.5):
    # scores: [B, B] 余弦相似度，范围[-1,1]
    B = scores.size(0)
    # 创建标签：对角线为1，其余为0
    labels = torch.eye(B, device=scores.device)
    # 将相似度映射到[0,1]区间（若使用余弦相似度则可直接作为logit？但需要sigmoid）
    # 这里将相似度作为logit，计算BCEWithLogitsLoss
    loss_fn = torch.nn.BCEWithLogitsLoss()
    # 注意：相似度值可能在[-1,1]，但logit需要任意实数，直接使用即可
    loss = loss_fn(scores, labels)
    return loss


def npair_loss_with_square_dist(scores, temperature=0.07):
    B = scores.size(0)
    distance = 2 - 2 * scores
    logits = -distance / temperature
    target = torch.arange(B, device=scores.device)
    return torch.nn.functional.cross_entropy(logits, target)


class DenseLMModel(DenseModel):
    def __init__(
            self,
            lm: PreTrainedModel,
            mlm_head: nn.Module,
            lm_config: PretrainedConfig,
            pooler: nn.Module = None,
            model_args: ModelArguments = None,
            data_args: DataArguments = None,
            train_args: TrainingArguments = None,
    ):
        super().__init__(lm, pooler, model_args, data_args, train_args)
        self.mlm_head = mlm_head
        self.lm_config = lm_config
        self.reg_loss = torch.nn.MSELoss()

    def forward(
            self,
            G1,
            G2,
    ):
        #import error
        #print(G1["G1"])
        #print(len(G1["G1"][0]['emb']))
        #import error
        G1_hidden,G1_reps=self.encode(G1["G1"])
        #print(G1_reps.shape)
        #import error
        G2_hidden, G2_reps = self.encode(G2["G2"])

        if G1_reps is None: #or G2_reps is None:
            return DenseOutput(
                q_reps=G1_reps.contiguous(),
                p_reps=G2_reps.contiguous()
            )

        if self.train_args.negatives_x_device:
            G1_reps = self.dist_gather_tensor(G1_reps)
            G2_reps = self.dist_gather_tensor(G2_reps)

        scores = torch.matmul(G1_reps, G2_reps.transpose(0, 1))

        target = torch.arange(
            scores.size(0),
            device=scores.device,
            dtype=torch.long
        )

        if scores.shape[0] != scores.shape[1]:
            # otherwise in batch neg only
            target = target * (1 + self.data_args.hn_num)

        loss = self.cross_entropy(scores, target)

        #loss = contrastive_loss(scores)
        #import error
        print("loss1",loss)
        #print("end")
        return DenseOutput(
            loss=loss,
            scores=scores,
            target=target,
            q_reps=G1_reps.contiguous(),
            p_reps=G2_reps.contiguous()
        )
        label1 = []
        label2 = []
        device = G1_hidden.device
        for i in range(len(G1["G1"])):
            label1 = label1 + [G1["G1"][i]['labels']]
            label2 = label2 + [G2["G2"][i]['labels']]

        #import error
        # mlm loss
        # 拼接标签并设备对齐
        label1 = torch.cat(label1, dim=0)
        label2 = torch.cat(label2, dim=0)
        #print("掩码label1形状：", label1.shape)  # torch.Size([64, 768])
        #print("模型输出G1_hidden形状：", G1_hidden.shape)


        if self.train_args.mlm_loss:
            # 1. 直接使用模型输出张量，无需MLM Head
            model_output_G1 = G1_hidden
            model_output_G2 = G2_hidden

            # 2. 重塑张量：展平为二维（样本数 × 768），与标签形状对齐
            model_output_G1_flat = model_output_G1.reshape(-1, model_output_G1.shape[-1])
            model_output_G2_flat = model_output_G2.reshape(-1, model_output_G2.shape[-1])
            label1_flat = label1.reshape(-1, label1.shape[-1])
            label2_flat = label2.reshape(-1, label2.shape[-1])
            # ========== 核心步骤：过滤-100无效位置，仅保留有效张量 ==========
            # 方法：生成有效位置掩码（判断是否全为-100，或元素非-100；此处选择「行内存在非-100元素」作为有效行）
            # 掩码形状：[min_sample_num]（True=有效行，False=无效行（全-100））
            valid_mask1 = (label1_flat != -100).any(dim=1)  # 行内任意元素非-100，即为有效行
            valid_mask2 = (label2_flat != -100).any(dim=1)

            # 可选：若需「所有元素都非-100」才视为有效行，使用：
            # valid_mask1 = (label1_flat != -100).all(dim=1)

            #print("label1有效行数量：", valid_mask1.sum().item())
            #print("label2有效行数量：", valid_mask2.sum().item())

            # 4. 过滤无效位置：仅保留有效行的模型输出和标签
            model_output_G1_valid = model_output_G1_flat[valid_mask1]
            label1_valid = label1_flat[valid_mask1]
            model_output_G2_valid = model_output_G2_flat[valid_mask2]
            label2_valid = label2_flat[valid_mask2]

            # 5. 计算有效位置的损失（避免-100干扰）
            reg_loss = torch.nn.MSELoss()
            # 转为float类型，避免类型不匹配
            if model_output_G1_valid.numel() > 0 and label1_valid.numel() > 0:
                q_mlm_loss = self.reg_loss(model_output_G1_valid.float(), label1_valid.float())
            else:
                q_mlm_loss = torch.tensor(0.0, device=device)  # 无有效位置时，损失为0

            if model_output_G2_valid.numel() > 0 and label2_valid.numel() > 0:
                k_mlm_loss = self.reg_loss(model_output_G2_valid.float(), label2_valid.float())
            else:
                k_mlm_loss = torch.tensor(0.0, device=device)

            # 保留你的原有损失权重逻辑
            #print(self.train_args.mlm_weight)
            self.train_args.mlm_weight=0.5
            #import error

            loss = loss + self.train_args.mlm_weight * (q_mlm_loss + k_mlm_loss)
            #loss = self.train_args.mlm_weight * (q_mlm_loss + k_mlm_loss)
            print("过滤-100后，MLM损失：", loss)
            print("q_mlm_loss：", q_mlm_loss)
            print("k_mlm_loss：", k_mlm_loss)
        #===========================================================================
        input_tensor1 = []  # G1的输入张量（提取emb[0]）
        input_tensor2 = []  # G2的输入张量（提取emb[0]）
        device = G1_hidden.device

        # 提取G1输入张量：遍历G1['G1']，取每个元素的emb[0]
        for i in G1['G1']:
            input_tensor1.append(i['emb'][0])
        # 提取G2输入张量：遍历G2['G2']，取每个元素的emb[0]
        for i in G2['G2']:
            input_tensor2.append(i['emb'][0])

        lambda_reg = getattr(self.train_args, 'lambda_reg', 0.001)  # 正则化强度（对应公式中的λ）
        geo_weight = getattr(self.train_args, 'geo_weight', 0.1)  # 正则化损失权重，平衡总损失占比

        # 2. 拼接输入张量（input_tensor1/input_tensor2）并设备对齐，明确输出张量
        # 输入张量：拼接你的input_tensor1/input_tensor2，转为torch张量并移至对应设备
        phi_s1 = torch.cat(input_tensor1, dim=0).to(device)  # G1输入张量（emb[0]拼接后，phi(s_1)）
        phi_s2 = torch.cat(input_tensor2, dim=0).to(device)  # G2输入张量（emb[0]拼接后，phi(s_2)）
        # 输出张量：模型编码输出（c_i，需约束的输出tensor）
        c1 = G1_hidden  # G1模型输出概念嵌入
        c2 = G2_hidden  # G2模型输出概念嵌入

        # 3. 张量形状对齐（展平为二维 [总样本数, 嵌入维度]，确保可计算L2范数）
        # 输出张量展平
        c1_flat = c1.reshape(-1, c1.shape[-1]).float()
        c2_flat = c2.reshape(-1, c2.shape[-1]).float()
        # 输入张量展平（与输出张量形状匹配）
        phi_s1_flat = phi_s1.reshape(-1, phi_s1.shape[-1]).float()
        phi_s2_flat = phi_s2.reshape(-1, phi_s2.shape[-1]).float()

        if valid_mask1 is not None:
            c1_valid = c1_flat[valid_mask1]
            phi_s1_valid = phi_s1_flat[valid_mask1]
        else:
            c1_valid = c1_flat
            phi_s1_valid = phi_s1_flat
            # 处理G2
        if valid_mask2 is not None:
            c2_valid = c2_flat[valid_mask2]
            phi_s2_valid = phi_s2_flat[valid_mask2]
        else:
            c2_valid = c2_flat
            phi_s2_valid = phi_s2_flat

            # 5. 严格按照公式计算几何正则化损失（输入emb[0] vs 模型输出）
        geo_reg_loss = torch.tensor(0.0, device=device)
        g1_geo_loss = torch.tensor(0.0, device=device)
        g2_geo_loss = torch.tensor(0.0, device=device)

        # 计算G1：输出c1_valid 与 输入emb[0] phi_s1_valid 的正则化损失
        #==================================我和ai写的
        #if c1_valid.numel() > 0 and phi_s1_valid.numel() > 0:
            # ||c_i - phi(s_i)||²：L2范数的平方（欧氏距离平方）
        #    g1_geo_loss = torch.sum(torch.norm(c1_valid - phi_s1_valid, p=2, dim=1) ** 2)
        # 计算G2：输出c2_valid 与 输入emb[0] phi_s2_valid 的正则化损失
        #if c2_valid.numel() > 0 and phi_s2_valid.numel() > 0:
        #    g2_geo_loss = torch.sum(torch.norm(c2_valid - phi_s2_valid, p=2, dim=1) ** 2)
        #===================================

        #===================================原论文
        if c1_valid.numel() > 0 and phi_s1_valid.numel() > 0:
            # 原论文：dim=-1（嵌入维度）计算L2范数，再取均值
            g1_geo_loss = torch.mean(torch.norm(c1_valid - phi_s1_valid, dim=-1))

            # 计算G2的几何正则化损失
        if c2_valid.numel() > 0 and phi_s2_valid.numel() > 0:
            g2_geo_loss = torch.mean(torch.norm(c2_valid - phi_s2_valid, dim=-1))
        #===================================

        # 总几何正则化损失（合并G1+G2，乘以强度系数λ）
        geo_reg_loss = lambda_reg * (g1_geo_loss + g2_geo_loss)
        print("总几何正则化损失：", geo_weight * geo_reg_loss)
        # 6. 将几何正则化损失加入总损失（输入emb[0] vs 模型输出的约束生效）
        loss = loss + geo_weight * geo_reg_loss


        #import error


        return DenseOutput(
            loss=loss,
            scores=scores,
            target=target,
            q_reps=G1_reps.contiguous(),
            p_reps=G2_reps.contiguous()
        )

    def save(self, output_dir: str):
        self.lm.save_pretrained(output_dir)

        if self.model_args.add_pooler:
            self.pooler.save_pooler(output_dir)

        if self.train_args.mlm_loss:
            torch.save(self.mlm_head.state_dict(), os.path.join(output_dir, 'mlm_head.pt'))

    @classmethod
    def build(
            cls,
            model_args: ModelArguments,
            data_args: DataArguments,
            train_args: TrainingArguments,
            config,
            **hf_kwargs,
    ):
        # load model
        #config = AutoConfig.from_pretrained(model_args.model_name_or_path)

        # 2. 用配置初始化模型（随机权重）
        #lm = AutoModels[model_args.model_type]._from_config(config, **hf_kwargs)
        clean_kwargs = {k: v for k, v in hf_kwargs.items() if k not in ["config", "state_dict", "weights",'cache_dir']}

        # 步骤3：使用私有 _from_config 创建模型架构（仅架构，无权重）
        # 关键：_from_config 的参数格式是 (cls, config, **kwargs)
        lm = AutoModels[model_args.model_type]._from_config(config)

        #mlm_head = AutoModelForMaskedLM.from_pretrained(model_args.model_name_or_path, **hf_kwargs).cls
        # mlm_head = BertOnlyMLMHead(lm_config)
        # mlm_head.load_state_dict(torch.load(f'{model_args.model_name_or_path}/mlm_head.pt'))
        from transformers.models.distilbert.modeling_distilbert import DistilBertForMaskedLM

        # 加载 DistilBertForMaskedLM 模型
        #mlm_model = AutoModelForMaskedLM.from_pretrained(model_args.model_name_or_path, **hf_kwargs)
        mlm_model = AutoModelForMaskedLM.from_config(config)

        # 检查是否为 DistilBertForMaskedLM，适配其 Masked LM 头结构
        if isinstance(mlm_model, DistilBertForMaskedLM):
            # 自定义类封装 DistilBERT 的 Masked LM 头（与 BERT 的 cls 功能对齐）
            class DistilBertMLMHead(nn.Module):
                def __init__(self, mlm_model):
                    super().__init__()
                    self.vocab_transform = mlm_model.vocab_transform
                    self.vocab_layer_norm = mlm_model.vocab_layer_norm
                    self.vocab_projector = mlm_model.vocab_projector
                    self.activation = mlm_model.activation  # 保留原模型的激活函数

                def forward(self, hidden_states):
                    # 复现 DistilBERT Masked LM 头的前向逻辑
                    hidden_states = self.vocab_transform(hidden_states)
                    hidden_states = self.activation(hidden_states)
                    hidden_states = self.vocab_layer_norm(hidden_states)
                    hidden_states = self.vocab_projector(hidden_states)
                    return hidden_states

            # 初始化封装后的 Masked LM 头
            mlm_head = DistilBertMLMHead(mlm_model)
        else:
            # 若为其他模型（如 BERT），仍使用原 cls 字段
            mlm_head = mlm_model.cls

        if model_args.add_pooler:
            pooler = cls.build_pooler(model_args)
        else:
            pooler = None

        model = cls(
            lm=lm,
            mlm_head=mlm_head,
            lm_config=config,
            pooler=pooler,
            model_args=model_args,
            data_args=data_args,
            train_args=train_args,
        )
        return model


class DenseModelforNCC(nn.Module):
    def __init__(
            self,
            lm: PreTrainedModel,
            pooler: nn.Module = None,
            classifier: nn.Module = None,
            model_args: ModelArguments = None,
            data_args: DataArguments = None,
            train_args: TrainingArguments = None,
    ):
        super().__init__()

        self.lm = lm
        self.pooler = pooler
        self.classifier = classifier

        self.cross_entropy = nn.CrossEntropyLoss(reduction='mean')

        self.model_args = model_args
        self.train_args = train_args
        self.data_args = data_args

        if train_args.negatives_x_device:
            if not dist.is_initialized():
                raise ValueError('Distributed training has not been initialized for representation all gather.')
            self.process_rank = dist.get_rank()
            self.world_size = dist.get_world_size()

    def forward(
            self,
            G1: Dict[str, Tensor] = None,
            G2: Tensor = None,
    ):
        # print("q")
        # print(query)
        #print(G1["G1"])
        #print()
        q_hidden, q_reps = self.encode(G1["G1"])
        #print(q_reps)
        #print(q_reps.shape)
        #import error
        labels = torch.tensor(G2).to(q_reps.device)

        if q_reps is None:
            return DenseOutput(
                q_reps=q_reps,
            )

        if self.train_args.negatives_x_device:
            q_reps = self.dist_gather_tensor(q_reps)
        # print(q_reps)
        # print(keys)

        # mainnodeQ = []
        # bias = 0
        # for i in G1["G1"]:
        #    # print(i["edge"])
        #    mainnodeQ.append(bias)
        #    bias += len(i['input_ids'])
        # q_reps = q_reps[mainnodeQ]

        scores = self.classifier(q_reps)
        # print("scores")
        # print(scores)
        loss = self.cross_entropy(scores, labels)
        #print(loss)
        if self.training and self.train_args.negatives_x_device:
            loss = loss * self.world_size  # counter average weight reduction

        return DenseOutput(
            loss=loss,
            scores=scores,
            target=labels,
            q_reps=q_reps,
        )

    def encode(self, psg):
        if psg is None:
            return None, None
        # psg = BatchEncoding(psg)
        psg = {"G": psg}
        psg_out = self.lm(**psg)

        try:
            p_hidden = psg_out.last_hidden_state
            if self.pooler is not None:
                p_reps = self.pooler(p=p_hidden)  # D * d
            else:
                p_reps = p_hidden[:, 0]
        except Exception:
            p_reps = psg_out
            p_hidden = None

        return p_hidden, p_reps

    @staticmethod
    def build_pooler(model_args):
        pooler = LinearPooler(
            model_args.projection_in_dim,
            model_args.projection_out_dim,
            tied=not model_args.untie_encoder
        )
        pooler.load(model_args.model_name_or_path)
        return pooler

    @staticmethod
    def build_classifier(data_args, model_args):
        #print(data_args.class_num)
        #print(data_args)
        #import error
        classifier = LinearClassifier(
            model_args.projection_in_dim,
            data_args.class_num
        )
        classifier.load(model_args.model_name_or_path)
        return classifier

    @classmethod
    def build(
            cls,
            model_args: ModelArguments,
            data_args: DataArguments,
            train_args: TrainingArguments,
            **hf_kwargs,
    ):
        # load model
        # lm = AutoModel.from_pretrained(model_args.model_name_or_path, **hf_kwargs)
        hf_kwargs.update({"attn_implementation": "eager"})
        lm = AutoModels[model_args.model_type].from_pretrained(model_args.model_name_or_path, **hf_kwargs)

        # init classifier
        classifier = cls.build_classifier(data_args, model_args)

        if model_args.add_pooler:
            pooler = cls.build_pooler(model_args)
        else:
            pooler = None

        model = cls(
            lm=lm,
            pooler=pooler,
            classifier=classifier,
            model_args=model_args,
            data_args=data_args,
            train_args=train_args,
        )
        return model

    def save(self, output_dir: str):
        self.lm.save_pretrained(output_dir)
        self.classifier.save_classifier(output_dir)

        if self.model_args.add_pooler:
            self.pooler.save_pooler(output_dir)

    def dist_gather_tensor(self, t: Optional[torch.Tensor]):
        if t is None:
            return None
        t = t.contiguous()

        all_tensors = [torch.empty_like(t) for _ in range(self.world_size)]
        dist.all_gather(all_tensors, t)

        all_tensors[self.process_rank] = t
        all_tensors = torch.cat(all_tensors, dim=0)

        return all_tensors


class DenseModelforGen(nn.Module):
    def __init__(
            self,
            lm: PreTrainedModel,
            pooler: nn.Module = None,
            classifier: nn.Module = None,
            model_args: ModelArguments = None,
            data_args: DataArguments = None,
            train_args: TrainingArguments = None,
    ):
        super().__init__()

        self.lm = lm
        self.pooler = pooler
        self.classifier = classifier

        self.cross_entropy = nn.CrossEntropyLoss(reduction='mean')

        self.model_args = model_args
        self.train_args = train_args
        self.data_args = data_args

        if train_args.negatives_x_device:
            if not dist.is_initialized():
                raise ValueError('Distributed training has not been initialized for representation all gather.')
            self.process_rank = dist.get_rank()
            self.world_size = dist.get_world_size()

    def forward(
            self,
            G1: Dict[str, Tensor] = None,
            G2: Tensor = None,
    ):
        # print("q")
        # print(query)
        #print(G1["G1"])
        #print()

        q_hidden, q_reps = self.encode(G1["G1"])
        #print(q_hidden)
        #print(q_reps)
        #print(q_reps.shape)
        #import error
        labels = torch.tensor(G2).to(q_reps.device)

        if q_reps is None:
            return DenseOutput(
                q_reps=q_reps,
            )

        if self.train_args.negatives_x_device:
            q_reps = self.dist_gather_tensor(q_reps)
        # print(q_reps)
        # print(keys)

        # mainnodeQ = []
        # bias = 0
        # for i in G1["G1"]:
        #    # print(i["edge"])
        #    mainnodeQ.append(bias)
        #    bias += len(i['input_ids'])
        # q_reps = q_reps[mainnodeQ]

        #scores = self.classifier(q_reps)
        # print("scores")
        # print(scores)
        #loss = self.cross_entropy(scores, labels)
        #print(loss)

        #print(q_reps)
        #print(labels)
        #print(q_reps.shape)
        #print(q_hidden.shape)
        #import error

        return DenseOutput(
            target=labels,
            q_reps=q_hidden,
        )

    def encode(self, psg):
        if psg is None:
            return None, None
        # psg = BatchEncoding(psg)
        psg = {"G": psg}
        psg_out = self.lm(**psg)

        try:
            p_hidden = psg_out.last_hidden_state
            if self.pooler is not None:
                p_reps = self.pooler(p=p_hidden)  # D * d
            else:
                p_reps = p_hidden[:, 0]
        except Exception:
            p_reps = psg_out
            p_hidden = None

        return p_hidden, p_reps

    @staticmethod
    def build_pooler(model_args):
        pooler = LinearPooler(
            model_args.projection_in_dim,
            model_args.projection_out_dim,
            tied=not model_args.untie_encoder
        )
        pooler.load(model_args.model_name_or_path)
        return pooler

    @staticmethod
    def build_classifier(data_args, model_args):
        classifier = LinearClassifier(
            model_args.projection_in_dim,
            data_args.class_num
        )
        classifier.load(model_args.model_name_or_path)
        return classifier

    @classmethod
    def build(
            cls,
            model_args: ModelArguments,
            data_args: DataArguments,
            train_args: TrainingArguments,
            **hf_kwargs,
    ):
        # load model
        # lm = AutoModel.from_pretrained(model_args.model_name_or_path, **hf_kwargs)
        hf_kwargs.update({"attn_implementation": "eager"})
        lm = AutoModels[model_args.model_type].from_pretrained(model_args.model_name_or_path, **hf_kwargs)

        # init classifier
        classifier = cls.build_classifier(data_args, model_args)

        if model_args.add_pooler:
            pooler = cls.build_pooler(model_args)
        else:
            pooler = None

        model = cls(
            lm=lm,
            pooler=pooler,
            classifier=classifier,
            model_args=model_args,
            data_args=data_args,
            train_args=train_args,
        )
        return model

    def save(self, output_dir: str):
        self.lm.save_pretrained(output_dir)
        self.classifier.save_classifier(output_dir)

        if self.model_args.add_pooler:
            self.pooler.save_pooler(output_dir)

    def dist_gather_tensor(self, t: Optional[torch.Tensor]):
        if t is None:
            return None
        t = t.contiguous()

        all_tensors = [torch.empty_like(t) for _ in range(self.world_size)]
        dist.all_gather(all_tensors, t)

        all_tensors[self.process_rank] = t
        all_tensors = torch.cat(all_tensors, dim=0)

        return all_tensors

