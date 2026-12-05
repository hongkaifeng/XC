from dataclasses import dataclass

import torch
from transformers import DataCollatorWithPadding, DefaultDataCollator, PreTrainedTokenizer, DataCollatorForLanguageModeling

from IPython import embed




import time
import torch
from torch.utils.data import DataLoader
from transformers import DataCollatorForLanguageModeling
from torch_geometric.data import Data

import time
import torch
import torch.nn.functional as F
from transformers import DataCollatorForLanguageModeling

import time
import torch
from transformers import DataCollatorForLanguageModeling


class TrainLMCollator(DataCollatorForLanguageModeling):
    """
    适配图数据集的LM掩码Collator
    核心特性：
    1. 数据已预处理填充，无需额外Padding
    2. 仅注意力掩码(x1_attn/x2_attn)为1的位置可被掩码
    3. 强制[CLS]位置（序列第一个元素）永不掩码
    4. 适配3维嵌入张量 [num_nodes, max_len, emb_dim]
    """

    def __init__(self, tokenizer, mlm=True, mlm_probability=0.15, max_len=8):
        super().__init__(tokenizer=tokenizer, mlm=mlm, mlm_probability=mlm_probability)
        self.max_len = 8  # 仅用于维度校验，不参与Padding
        self.tokenizer = tokenizer

    def torch_mask_tokens(self, inputs: torch.Tensor, attn_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        重写掩码逻辑（结合注意力掩码过滤）：
        - inputs: [1, num_nodes, max_len, emb_dim]（嵌入序列，batch维度=1）
        - attn_mask: [num_nodes, max_len]（注意力掩码，1=有效位置，0=填充位置）
        - 返回：masked_inputs + labels（未掩码/填充位置为-100.0）
        """
        if not self.mlm:
            labels = torch.full_like(inputs, -100.0, dtype=torch.float32)
            return inputs, labels

        # 维度校验
        assert inputs.dim() == 4, f"嵌入输入必须是4维张量，当前维度：{inputs.dim()}"
        batch_size, num_nodes, max_len, emb_dim = inputs.shape
        assert attn_mask.shape == (num_nodes, max_len), \
            f"注意力掩码形状{attn_mask.shape}需匹配(num_nodes, max_len)=({num_nodes}, {max_len})"

        # 步骤1：生成基础掩码概率矩阵 [batch_size, num_nodes, max_len]
        probability_matrix = torch.full((batch_size, num_nodes, max_len), self.mlm_probability)

        # 步骤2：强制[CLS]位置（第一个元素）不掩码 → 概率置0
        cls_mask = torch.zeros((batch_size, num_nodes, 1), dtype=torch.float32)
        probability_matrix = torch.cat([cls_mask, probability_matrix[:, :, 1:]], dim=-1)

        # 步骤3：基于注意力掩码过滤 → 填充位置（attn_mask=0）强制不掩码
        # 将attn_mask扩展为[1, num_nodes, max_len]，与probability_matrix维度对齐
        attn_mask_expanded = attn_mask.unsqueeze(0)  # [1, num_nodes, max_len]
        probability_matrix = probability_matrix * attn_mask_expanded  # 填充位置概率置0

        # 步骤4：生成bool型掩码矩阵（True=需要掩码）
        mask = torch.bernoulli(probability_matrix).bool()

        # 步骤5：扩展掩码到emb_dim维度（保持嵌入维度不变）
        mask = mask.unsqueeze(-1).expand(inputs.shape)  # [1, num_nodes, max_len, emb_dim]

        # 步骤6：构建标签张量 → 仅掩码位置保留原值，其余（含[CLS]/填充）为-100
        labels = inputs.clone()
        labels[~mask] = -100.0

        # 步骤7：对输入进行掩码（替换为0）
        masked_inputs = inputs.clone()
        masked_inputs[mask] = 0.0

        return masked_inputs, labels

    def __call__(self, features):
        """处理批次数据，返回包含掩码嵌入、注意力掩码、边索引的批次字典"""
        start = time.perf_counter()

        # 提取批次数据
        x1_emb_list = [f["x1_emb"] for f in features]
        x1_attn_list = [f["x1_attn"] for f in features]
        edge1_list = [f["edge1"] for f in features]

        x2_emb_list = [f["x2_emb"] for f in features]
        x2_attn_list = [f["x2_attn"] for f in features]
        edge2_list = [f["edge2"] for f in features]

        HL1_list = [f["HL1"] for f in features]
        HL2_list = [f["HL2"] for f in features]

        GBATT_list=[f["GBATT"] for f in features]

        # 处理X1（Q子图）数据
        xxx1 = []
        for i in range(len(x1_emb_list)):
            x1_emb = x1_emb_list[i]  # [num_nodes, max_len, emb_dim]（已填充）
            x1_attn = x1_attn_list[i]  # [num_nodes, max_len]（已填充）

            # 维度校验（确保数据预处理正确）
            assert x1_emb.shape[1] == self.max_len, f"X1嵌入序列长度{x1_emb.shape[1]}需等于{self.max_len}"
            assert x1_attn.shape[1] == self.max_len, f"X1注意力掩码长度{x1_attn.shape[1]}需等于{self.max_len}"

            # 增加batch维度（适配掩码函数）
            x1_emb_input = x1_emb.unsqueeze(0)  # [1, num_nodes, max_len, emb_dim]

            # 核心：掩码（结合注意力掩码+[CLS]保护）
            masked_x1_emb, x1_labels = self.torch_mask_tokens(x1_emb_input, x1_attn)
            #print(x1_labels.shape,"labelcollecter")
            # 构建子图批次项（移除batch维度）
            xxx1.append({
                "emb": masked_x1_emb.squeeze(0),  # [num_nodes, max_len, emb_dim]
                "attn": x1_attn,  # [num_nodes, max_len]（原始注意力掩码）
                "labels": x1_labels.squeeze(0)[0],  # [num_nodes, max_len, emb_dim]
                "edge_index": edge1_list[i],  # [2, num_edges]
                "HL":HL1_list[i],
                "GBATT":GBATT_list[i]
            })

        # 处理X2（K子图）数据
        xxx2 = []
        for i in range(len(x2_emb_list)):
            x2_emb = x2_emb_list[i]
            x2_attn = x2_attn_list[i]

            # 维度校验
            assert x2_emb.shape[1] == self.max_len, f"X2嵌入序列长度{x2_emb.shape[1]}需等于{self.max_len}"
            assert x2_attn.shape[1] == self.max_len, f"X2注意力掩码长度{x2_attn.shape[1]}需等于{self.max_len}"

            x2_emb_input = x2_emb.unsqueeze(0)
            masked_x2_emb, x2_labels = self.torch_mask_tokens(x2_emb_input, x2_attn)

            xxx2.append({
                "emb": masked_x2_emb.squeeze(0),
                "attn": x2_attn,
                "labels": x2_labels.squeeze(0)[0],
                "edge_index": edge2_list[i],
                "HL": HL2_list[i],
                "GBATT": GBATT_list[i]
            })

        # 返回批次数据
        #batch = {
        #    "G1": xxx1,
        #    "G2": xxx2
        #}
        #print(xxx1)
        #import error
        end = time.perf_counter()
        #print({"G1": xxx1, "HL": HL_list[0]})
        #import error
        return {"G1": xxx1}, \
            {"G2": xxx2}

        return batch



@dataclass
class TrainHnCollator(DataCollatorWithPadding):
    """
    适配图模型张量格式的 Collator
    处理：x1_emb/x1_attn/edge1（查询侧） + x2_emb/x2_attn/edge2（标签正负样本侧）
    """
    max_len: int = 32  # 若不需要文本padding可忽略，保留兼容

    def __call__(self, features):
        """
        features: 列表，每个元素是 process_fn 返回的字典
        格式：[{"x1_emb": ..., "x1_attn": ..., "edge1": ..., "x2_emb": ..., "x2_attn": ..., "edge2": ...}, ...]
        """
        # ======================
        # 1. 提取并整理查询侧数据 (x1)
        # ======================
        xxx1 = []


        for f in features:
            # 提取单样本的x1数据
            x1_emb = f["x1_emb"]  # [num_nodes, 8, 768]
            x1_attn = f["x1_attn"]  # [num_nodes, 8]
            edge1 = f["edge1"]  # [2, num_edges]
            HL1=f["HL1"]
            GBATT=f["GBATT"]



            # 构造x1字典（保持与原代码兼容的结构）
            x1_collect = {
                "emb": x1_emb,  # 对应原tokenizer的input_ids
                "attn": x1_attn,  # 对应原tokenizer的attention_mask
                "edge_index": edge1,  # 图边信息
                "HL":HL1,
                "GBATT":GBATT
            }
            xxx1.append(x1_collect)

        # ======================
        # 2. 提取并整理标签侧数据 (x2：1正+N负)
        # ======================
        xxx2 = []
        for f in features:
            # 遍历单样本的所有x2（正+负）
            x2_emb_list = f["x2_emb"]  # [1+neg_num, 1, 8, 768]
            x2_attn_list = f["x2_attn"]  # [1+neg_num, 1, 8]
            edge2_list = f["edge2"]  # [1+neg_num, 2, 0]（空边）
            HL2 = f["HL2"]
            GBATT = f["GBATT"]

            for idx in range(len(x2_emb_list)):
                # 构造单个x2（正/负样本）的字典
                x2_collect = {
                    "emb": x2_emb_list[idx],
                    "attn": x2_attn_list[idx],
                    "edge_index": edge2_list[idx],  # 空边/自定义边
                    "HL": HL2,
                    "GBATT":GBATT
                }
                xxx2.append(x2_collect)

        # ======================
        # 3. 兼容原返回格式
        # ======================
        return {
            "G1": xxx1
        }, {
            "G2": xxx2,
            "eval": 0
        }


@dataclass
class TrainRerankCollator(DataCollatorWithPadding):
    """
    Wrapper that does conversion from List[Tuple[encode_qry, encode_psg]] to List[qry], List[psg]
    and pass batch separately to the actual collator.
    Abstract out data detail for the model.
    """
    max_len: int = 32

    def __call__(self, features):
        #print(features)
        # for i in features:
        #    print(i)
        #    print(114514)
        label_mask = [f["label"] for f in features]
        xx1 = [f["x1"] for f in features]
        xx2 = [f["x2"] for f in features]
        edgee1 = [f["edge1"] for f in features]
        edgee2 = [f["edge2"] for f in features]
        # print(1145141919)
        # print(xx1)
        # print(xx2)
        # print(edgee1)
        # print(edgee2)
        xxx1 = []
        ii = 0
        for i in range(len(xx1)):
            xx_collect1 = self.tokenizer.pad(
                xx1[i],
                padding='max_length',
                max_length=self.max_len,
                return_tensors="pt",
            )
            # print(xx_collect1)
            # return error
            # xx_collect1["edge"] = edgee1[ii]
            xx_collect1["edge"] = torch.tensor(edgee1[ii], dtype=torch.long)
            ii += 1
            xxx1.append(xx_collect1)
        # print(888888888888888888888888888888)
        # print(xxx1)
        xxx2 = []
        ii = 0
        #print(len(xx2))
        #print(xx2)
        for i in range(len(xx2)):
            for j in range(len(xx2[i])):
                xx_collect2 = self.tokenizer.pad(
                    xx2[i][j],
                    padding='max_length',
                    max_length=self.max_len,
                    return_tensors="pt",
                )
                xx_collect2['input_ids']=xx_collect2['input_ids'].unsqueeze(0)
                xx_collect2['attention_mask'] = xx_collect2['attention_mask'].unsqueeze(0)
                #return error
                xx_collect2["edge"] = torch.tensor([[], []], dtype=torch.long)
                ii += 1
                xxx2.append(xx_collect2)
        label_mask = torch.LongTensor(label_mask)
        #print(label_mask,"这里是evaldatacoll label")
        print(xxx1)
        return {"G1": xxx1}, \
            {"G2": xxx2,'label_mask':label_mask,"eval":1}
        #================================================================
        print(features)


        qq = [f["query"] for f in features]
        kk = [f["key"] for f in features]
        q_n = [f["query_n"] for f in features]
        k_n = [f["key_n"] for f in features]
        q_mask = [f["query_n_mask"] for f in features]
        k_mask = [f["key_n_mask"] for f in features]
        label_mask = [f["label_mask"] for f in features]

        if isinstance(qq[0], list):
            qq = sum(qq, [])
        if isinstance(kk[0], list):
            kk = sum(kk, [])
        if isinstance(q_n[0], list):
            q_n = sum(q_n, [])
        if isinstance(k_n[0], list):
            k_n = sum(k_n, [])
        if isinstance(k_n[0], list):
            k_n = sum(k_n, [])
        if isinstance(k_mask[0], list):
            k_mask = sum(k_mask, [])

        q_collated = self.tokenizer.pad(
            qq,
            padding='max_length',
            max_length=self.max_len,
            return_tensors="pt",
        )
        k_collated = self.tokenizer.pad(
            kk,
            padding='max_length',
            max_length=self.max_len,
            return_tensors="pt",
        )
        qn_collated = self.tokenizer.pad(
            q_n,
            padding='max_length',
            max_length=self.max_len,
            return_tensors="pt",
        )
        kn_collated = self.tokenizer.pad(
            k_n,
            padding='max_length',
            max_length=self.max_len,
            return_tensors="pt",
        )
        q_mask = torch.LongTensor(q_mask)
        k_mask = torch.LongTensor(k_mask)
        label_mask = torch.LongTensor(label_mask)

        return {'center_input': q_collated, 'neighbor_input': qn_collated, 'mask': q_mask}, \
                 {'center_input': k_collated, 'neighbor_input': kn_collated, 'mask': k_mask, 'label_mask':label_mask}


@dataclass
class TrainCollator(DataCollatorWithPadding):
    """
    Wrapper that does conversion from List[Tuple[encode_qry, encode_psg]] to List[qry], List[psg]
    and pass batch separately to the actual collator.
    Abstract out data detail for the model.
    """
    max_len: int = 32

    def __call__(self, features):
        #xx1 = [f["x1"] for f in features]
        #edge1 = [f["edge1"] for f in features]
        #xx2 = [f["x2"] for f in features]
        #edge2 = [f["edge2"] for f in features]
        x1_emb_list = [f["x1_emb"] for f in features]
        x1_attn_list = [f["x1_attn"] for f in features]
        edge1_list = [f["edge1"] for f in features]

        x2_emb_list = [f["x2_emb"] for f in features]
        x2_attn_list = [f["x2_attn"] for f in features]
        edge2_list = [f["edge2"] for f in features]

        HL1_list = [f["HL1"] for f in features]
        HL2_list = [f["HL2"] for f in features]
        GBATT_list = [f["GBATT"] for f in features]

        #print("collecter")
        #print(features)
        xxx1 = []
        xxx2 = []
        ii = 0

        for i in range(len(x1_emb_list)):
            x1_emb = x1_emb_list[i]  # [num_nodes, max_len, emb_dim]（已填充）
            x1_attn = x1_attn_list[i]
            xxx1.append({
                "emb": x1_emb,  # [num_nodes, max_len, emb_dim]
                "attn": x1_attn,  # [num_nodes, max_len]（原始注意力掩码）
                "edge_index": edge1_list[i],  # [2, num_edges]
                "HL":HL1_list[i],
                "GBATT": GBATT_list[i]
            })
            x2_emb = x2_emb_list[i]  # [num_nodes, max_len, emb_dim]（已填充）
            x2_attn = x2_attn_list[i]
            xxx2.append({
                "emb": x2_emb,  # [num_nodes, max_len, emb_dim]
                "attn": x2_attn,  # [num_nodes, max_len]（原始注意力掩码）
                "edge_index": edge2_list[i],  # [2, num_edges]
                "HL": HL2_list[i],
                "GBATT": GBATT_list[i]
            })

        #print(xxx1)
        return {"G1": xxx1}, \
            {"G2": xxx2}



@dataclass

@dataclass
class TrainNCCCollator(DataCollatorWithPadding):
    """
    Wrapper that does conversion from List[Tuple[encode_qry, encode_psg]] to List[qry], List[psg]
    and pass batch separately to the actual collator.
    Abstract out data detail for the model.
    """
    max_len: int = 32

    def __call__(self, features):
        #xx1 = [f["x1"] for f in features]
        #edge1 = [f["edge1"] for f in features]
        x1_emb_list = [f["x1_emb"] for f in features]
        x1_attn_list = [f["x1_attn"] for f in features]
        edge1_list = [f["edge1"] for f in features]
        labels = [f["label"] for f in features]
        HL_list = [f["HL"] for f in features]
        GBATT_list = [f["GBATT"] for f in features]

        # print("collecter")
        # print(features)
        xxx1 = []
        xxx2 = []
        ii = 0

        for i in range(len(x1_emb_list)):
            x1_emb = x1_emb_list[i]  # [num_nodes, max_len, emb_dim]（已填充）
            x1_attn = x1_attn_list[i]
            xxx1.append({
                "emb": x1_emb,  # [num_nodes, max_len, emb_dim]
                "attn": x1_attn,  # [num_nodes, max_len]（原始注意力掩码）
                "edge_index": edge1_list[i],  # [2, num_edges]
                "HL":HL_list[i],
                "GBATT": GBATT_list[i]
            })
        #print(22222222222222222222222222222222)
        #print(len(xxx1))
        #print(labels)
        #import error
        return {"G1": xxx1}, labels




@dataclass
class EncodeCollator(DefaultDataCollator):
    def __call__(self, features):
        # 1. 提取text_ids（兼容所有格式）
        text_ids = [x["text_id"] for x in features]

        #print(features)
        #print(len(features))
        #import error
        #return 1
        # 2. 区分两种输入格式：emb/attn（新格式） 和 x1（旧格式）
        #if "emb" in features[0] and "attn" in features[0]:
        return text_ids, {'G':features}
        if 0:
            # 适配新格式：提取emb和attn并整理成批次
            embs = [x["emb"] for x in features]
            attns = [x["attn"] for x in features]
            edges = [x["edge_index"] for x in features]

            # 将列表中的张量堆叠为批次张量（保持维度：[batch_size, 8, 768] 和 [batch_size, 8]）
            batch_embs = torch.stack(embs)
            batch_attns = torch.stack(attns)

            return text_ids, {'emb': batch_embs, 'attn': batch_attns, 'edges':edges}

        else:
            # 异常处理：无有效输入字段
            raise ValueError("输入features缺少有效字段，需包含 'emb/attn' 或 'x1'")
