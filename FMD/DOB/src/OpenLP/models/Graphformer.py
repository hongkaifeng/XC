import os
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers.models.bert.modeling_bert import BertSelfAttention, BertEmbeddings, BertPreTrainedModel, BertAttention, BertIntermediate, BertOutput#, BertLayer
from transformers.modeling_outputs import BaseModelOutputWithPoolingAndCrossAttentions
from transformers.pytorch_utils import apply_chunking_to_forward, find_pruneable_heads_and_indices, prune_linear_layer

from IPython import embed
from torch_geometric.data import Data
from torch_geometric.nn import GraphSAGE
from torch_geometric.nn import SAGEConv


from torch_geometric.nn import MessagePassing
from torch_geometric.utils import add_self_loops


class SingleLayerGraphSAGE(torch.nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = SAGEConv(in_channels, out_channels)  # 单层聚合
        #self.conv = SAGEConv(in_channels, out_channels, aggr='max')

    def forward(self, hidden_states, graph,aggl):
        for param in self.conv.parameters():
            nowdevice=param.device
            break
        if aggl == 10000000000000:
            print("============================================")
            for name, param in self.conv.named_parameters():
                print(f"参数名称: {name}")
                print(f"参数形状: {param.shape}")
                print(f"参数设备: {param.device}")
                print(f"是否需要梯度: {param.requires_grad}")
                print(f"参数值:")
                print(param.data)
        #import torch
        #print(torch.cuda.is_available())  # 应返回 True（若有 CUDA 环境）
        #print(torch.version.cuda)
        limx = hidden_states.clone()
        #nowdevice = graph.device
        #print(nowdevice)
        limx=limx.to(nowdevice)
        graph=graph.long().to(nowdevice)
        x = self.conv(limx, graph)  # 直接聚合邻居特征
        #x = self.conv(limx, graph.long())  # 直接聚合邻居特征

        #return F.log_softmax(x, dim=1)  # 接分类器
        return x





class BertSelfAttention(nn.Module):
    def __init__(self, config, position_embedding_type=None):
        print("BertSelfAttention")
        super().__init__()
        if config.hidden_size % config.num_attention_heads != 0 and not hasattr(config, "embedding_size"):
            raise ValueError(
                f"The hidden size ({config.hidden_size}) is not a multiple of the number of attention "
                f"heads ({config.num_attention_heads})"
            )

        self.num_attention_heads = config.num_attention_heads
        self.attention_head_size = int(config.hidden_size / config.num_attention_heads)
        self.all_head_size = self.num_attention_heads * self.attention_head_size

        self.query = nn.Linear(config.hidden_size, self.all_head_size)
        self.key = nn.Linear(config.hidden_size, self.all_head_size)
        self.value = nn.Linear(config.hidden_size, self.all_head_size)

        self.dropout = nn.Dropout(config.attention_probs_dropout_prob)
        self.position_embedding_type = position_embedding_type or getattr(
            config, "position_embedding_type", "absolute"
        )
        if self.position_embedding_type == "relative_key" or self.position_embedding_type == "relative_key_query":
            self.max_position_embeddings = config.max_position_embeddings
            self.distance_embedding = nn.Embedding(2 * config.max_position_embeddings - 1, self.attention_head_size)

        self.is_decoder = config.is_decoder

    def transpose_for_scores(self, x: torch.Tensor) -> torch.Tensor:
        new_x_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        x = x.view(new_x_shape)
        return x.permute(0, 2, 1, 3)

    def forward(
        self,
        hidden_states,
        attention_mask = None,
        head_mask = None,
        encoder_hidden_states = None,
        encoder_attention_mask = None,
        past_key_value = None,
        output_attentions = False,
    ):
        #print("BertSelfAttention forward")
        mixed_query_layer = self.query(hidden_states)
        #print(215)
        #print(mixed_query_layer)
        # If this is instantiated as a cross-attention module, the keys
        # and values come from an encoder; the attention mask needs to be
        # such that the encoder's padding tokens are not attended to.
        is_cross_attention = encoder_hidden_states is not None

        if is_cross_attention and past_key_value is not None:
            # reuse k,v, cross_attentions
            key_layer = past_key_value[0]
            value_layer = past_key_value[1]
            attention_mask = encoder_attention_mask
        elif is_cross_attention:
            key_layer = self.transpose_for_scores(self.key(encoder_hidden_states))
            value_layer = self.transpose_for_scores(self.value(encoder_hidden_states))
            attention_mask = encoder_attention_mask
        elif past_key_value is not None:
            key_layer = self.transpose_for_scores(self.key(hidden_states))
            value_layer = self.transpose_for_scores(self.value(hidden_states))
            key_layer = torch.cat([past_key_value[0], key_layer], dim=2)
            value_layer = torch.cat([past_key_value[1], value_layer], dim=2)
        else:
            key_layer = self.transpose_for_scores(self.key(hidden_states))
            value_layer = self.transpose_for_scores(self.value(hidden_states))

        query_layer = self.transpose_for_scores(mixed_query_layer)

        if self.is_decoder:
            # if cross_attention save Tuple(torch.Tensor, torch.Tensor) of all cross attention key/value_states.
            # Further calls to cross_attention layer can then reuse all cross-attention
            # key/value_states (first "if" case)
            # if uni-directional self-attention (decoder) save Tuple(torch.Tensor, torch.Tensor) of
            # all previous decoder key/value_states. Further calls to uni-directional self-attention
            # can concat previous decoder key/value_states to current projected key/value_states (third "elif" case)
            # if encoder bi-directional self-attention `past_key_value` is always `None`
            past_key_value = (key_layer, value_layer)

        # Take the dot product between "query" and "key" to get the raw attention scores.
        attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2))

        if self.position_embedding_type == "relative_key" or self.position_embedding_type == "relative_key_query":
            seq_length = hidden_states.size()[1]
            position_ids_l = torch.arange(seq_length, dtype=torch.long, device=hidden_states.device).view(-1, 1)
            position_ids_r = torch.arange(seq_length, dtype=torch.long, device=hidden_states.device).view(1, -1)
            distance = position_ids_l - position_ids_r
            positional_embedding = self.distance_embedding(distance + self.max_position_embeddings - 1)
            positional_embedding = positional_embedding.to(dtype=query_layer.dtype)  # fp16 compatibility

            if self.position_embedding_type == "relative_key":
                relative_position_scores = torch.einsum("bhld,lrd->bhlr", query_layer, positional_embedding)
                attention_scores = attention_scores + relative_position_scores
            elif self.position_embedding_type == "relative_key_query":
                relative_position_scores_query = torch.einsum("bhld,lrd->bhlr", query_layer, positional_embedding)
                relative_position_scores_key = torch.einsum("bhrd,lrd->bhlr", key_layer, positional_embedding)
                attention_scores = attention_scores + relative_position_scores_query + relative_position_scores_key

        attention_scores = attention_scores / math.sqrt(self.attention_head_size)
        if attention_mask is not None:
            # Apply the attention mask is (precomputed for all layers in BertModel forward() function)
            attention_scores = attention_scores + attention_mask

        # Normalize the attention scores to probabilities.
        attention_probs = nn.functional.softmax(attention_scores, dim=-1)

        # embed()
        ##### attention_probs[0][:,2,:].sum(0) ##### for attention map study
        # raise ValueError('here!')

        # This is actually dropping out entire tokens to attend to, which might
        # seem a bit unusual, but is taken from the original Transformer paper.
        attention_probs = self.dropout(attention_probs)

        # Mask heads if we want to
        if head_mask is not None:
            attention_probs = attention_probs * head_mask

        context_layer = torch.matmul(attention_probs, value_layer)

        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)
        context_layer = context_layer.view(new_context_layer_shape)

        outputs = (context_layer, attention_probs) if output_attentions else (context_layer,)
        #print(298)
        #print(outputs)
        if self.is_decoder:
            outputs = outputs + (past_key_value,)
        return outputs


class BertSelfOutput(nn.Module):
    def __init__(self, config):
        print("BertSelfOutput")
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.LayerNorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

    def forward(self, hidden_states: torch.Tensor, input_tensor: torch.Tensor) -> torch.Tensor:
        #print("BertSelfOutput forward")
        hidden_states = self.dense(hidden_states)
        hidden_states = self.dropout(hidden_states)
        hidden_states = self.LayerNorm(hidden_states + input_tensor)
        return hidden_states


class BertAttention(nn.Module):
    def __init__(self, config, position_embedding_type=None):
        #print("BertAttention")
        super().__init__()
        self.self = BertSelfAttention(config, position_embedding_type=position_embedding_type)
        self.output = BertSelfOutput(config)
        self.pruned_heads = set()

    def prune_heads(self, heads):
        if len(heads) == 0:
            return
        heads, index = find_pruneable_heads_and_indices(
            heads, self.self.num_attention_heads, self.self.attention_head_size, self.pruned_heads
        )

        # Prune linear layers
        self.self.query = prune_linear_layer(self.self.query, index)
        self.self.key = prune_linear_layer(self.self.key, index)
        self.self.value = prune_linear_layer(self.self.value, index)
        self.output.dense = prune_linear_layer(self.output.dense, index, dim=1)

        # Update hyper params and store pruned heads
        self.self.num_attention_heads = self.self.num_attention_heads - len(heads)
        self.self.all_head_size = self.self.attention_head_size * self.self.num_attention_heads
        self.pruned_heads = self.pruned_heads.union(heads)

    def forward(
        self,
        hidden_states,
        attention_mask = None,
        head_mask = None,
        encoder_hidden_states = None,
        encoder_attention_mask = None,
        past_key_value = None,
        output_attentions = False,
    ):
        #print("BertAttention forward")
        self_outputs = self.self(
            hidden_states,
            attention_mask,
            head_mask,
            encoder_hidden_states,
            encoder_attention_mask,
            past_key_value,
            output_attentions,
        )
        attention_output = self.output(self_outputs[0], hidden_states)
        outputs = (attention_output,) + self_outputs[1:]  # add attentions if we output them
        return outputs


# class BertIntermediate(nn.Module):
#     def __init__(self, config):
#         super().__init__()
#         self.dense = nn.Linear(config.hidden_size, config.intermediate_size)
#         if isinstance(config.hidden_act, str):
#             self.intermediate_act_fn = ACT2FN[config.hidden_act]
#         else:
#             self.intermediate_act_fn = config.hidden_act

#     def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
#         hidden_states = self.dense(hidden_states)
#         hidden_states = self.intermediate_act_fn(hidden_states)
#         return hidden_states


class BertOutput(nn.Module):
    def __init__(self, config):
        print("BertOutput")
        super().__init__()
        self.dense = nn.Linear(config.intermediate_size, config.hidden_size)
        self.LayerNorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

    def forward(self, hidden_states: torch.Tensor, input_tensor: torch.Tensor) -> torch.Tensor:
        #print("BertOutput forward")
        hidden_states = self.dense(hidden_states)
        hidden_states = self.dropout(hidden_states)
        hidden_states = self.LayerNorm(hidden_states + input_tensor)
        return hidden_states


class BertLayer(nn.Module):
    def __init__(self, config):
        print("BertLayer")
        super().__init__()
        self.chunk_size_feed_forward = config.chunk_size_feed_forward
        self.seq_len_dim = 1
        self.attention = BertAttention(config)
        self.is_decoder = config.is_decoder
        self.add_cross_attention = config.add_cross_attention
        if self.add_cross_attention:
            if not self.is_decoder:
                raise ValueError(f"{self} should be used as a decoder model if cross attention is added")
            self.crossattention = BertAttention(config, position_embedding_type="absolute")
        self.intermediate = BertIntermediate(config)
        self.output = BertOutput(config)

    def forward(self, hidden_states, 
        attention_mask= None, head_mask= None, 
        encoder_hidden_states= None, encoder_attention_mask= None, past_key_value= None, output_attentions= False):
        #print("BertLayer forward")
        # decoder uni-directional self-attention cached key/values tuple is at positions 1,2
        self_attn_past_key_value = past_key_value[:2] if past_key_value is not None else None

        self_attention_outputs = self.attention(
            hidden_states,
            attention_mask,
            head_mask,
            output_attentions=output_attentions,
            past_key_value=self_attn_past_key_value,
        )

        attention_output = self_attention_outputs[0]


        # if decoder, the last output is tuple of self-attn cache
        if self.is_decoder:
            outputs = self_attention_outputs[1:-1]
            present_key_value = self_attention_outputs[-1]
        else:
            outputs = self_attention_outputs[1:]  # add self attentions if we output attention weights

        cross_attn_present_key_value = None
        if self.is_decoder and encoder_hidden_states is not None:
            if not hasattr(self, "crossattention"):
                raise ValueError(
                    f"If `encoder_hidden_states` are passed, {self} has to be instantiated with cross-attention layers"
                    " by setting `config.add_cross_attention=True`"
                )

            # cross_attn cached key/values tuple is at positions 3,4 of past_key_value tuple
            cross_attn_past_key_value = past_key_value[-2:] if past_key_value is not None else None
            cross_attention_outputs = self.crossattention(
                attention_output,
                attention_mask,
                head_mask,
                encoder_hidden_states,
                encoder_attention_mask,
                cross_attn_past_key_value,
                output_attentions,
            )
            attention_output = cross_attention_outputs[0]
            outputs = outputs + cross_attention_outputs[1:-1]  # add cross attentions if we output attention weights

            # add cross-attn cache to positions 3,4 of present_key_value tuple
            cross_attn_present_key_value = cross_attention_outputs[-1]
            present_key_value = present_key_value + cross_attn_present_key_value

        layer_output = apply_chunking_to_forward(
            self.feed_forward_chunk, self.chunk_size_feed_forward, self.seq_len_dim, attention_output
        )
        outputs = (layer_output,) + outputs

        # if decoder, return the attn key/values as the last output
        if self.is_decoder:
            outputs = outputs + (present_key_value,)

        return outputs

    def feed_forward_chunk(self, attention_output):
        intermediate_output = self.intermediate(attention_output)
        layer_output = self.output(intermediate_output, attention_output)
        return layer_output

def remove_nodes(data, edge_index, removal_mask,current_label,attention_mask):
    """
    从图中删除指定标签的节点及其相关边，并更新删除表

    参数:
    data (torch.Tensor): 节点特征数据，形状为[节点数量, 特征维度]
    edge_index (torch.Tensor): 边索引，形状为[2, 边数量]
    removal_mask (torch.Tensor): 删除表，形状为[节点数量]，包含不同删除标签(0表示保留)
    current_label (int): 当前要删除的标签值，默认为1

    返回:
    tuple: (新的节点特征数据, 新的边索引, 新的删除表, 节点映射表)
    """
    # 确定需要保留的节点（删除表中值不为current_label的节点）
    keep_mask = removal_mask < current_label
    keep_indices = torch.where(keep_mask)[0]
    #print("keepmask")
    #print(keep_mask)
    #print(len(keep_mask))
    # 检查是否有节点被保留
    if keep_indices.numel() == 0:
        print("警告：所有节点都被标记为删除，返回空图")
        return torch.empty(0, data.size(1)), torch.empty(2, 0, dtype=torch.long), torch.empty(0, dtype=torch.long), {}

    # 构建旧节点索引到新节点索引的映射
    old_to_new = {old_idx.item(): new_idx for new_idx, old_idx in enumerate(keep_indices)}

    # 过滤边：仅保留两端节点都被保留的边
    #print("边q")
    #print(edge_index)
    edge_index = edge_index.to(torch.long)
    src, dst = edge_index
    #print("src", src)
    #print("dst", dst)
    edge_mask = keep_mask[src] & keep_mask[dst]
    filtered_edges = edge_index[:, edge_mask]

    # 重新映射边索引到新的节点编号
    if filtered_edges.numel() > 0:
        new_src = torch.tensor([old_to_new[idx.item()] for idx in filtered_edges[0]], dtype=torch.long)
        new_dst = torch.tensor([old_to_new[idx.item()] for idx in filtered_edges[1]], dtype=torch.long)
        new_edge_index = torch.stack([new_src, new_dst], dim=0)
    else:
        new_edge_index = torch.empty(2, 0, dtype=torch.long)

    # 过滤节点特征和删除表
    filtered_data = data[keep_indices]
    filtered_removal_mask = removal_mask[keep_indices]
    filtered_attention_mask = attention_mask[keep_indices]
    #print("返回值们",filtered_data, new_edge_index, filtered_removal_mask, old_to_new,filtered_attention_mask)
    return filtered_data, new_edge_index, filtered_removal_mask, old_to_new,filtered_attention_mask


def mean_pooling(hidden_states, attention_mask):
    """
    修正版：直接接收hidden_states和attention_mask，计算均值池化后存入CLS位置
    完全兼容你后续提取[:, 0, :]作为句子嵌入的代码逻辑
    Args:
        hidden_states: 模型输出的token级隐藏状态，形状: [num_nodes, seq_len, hidden_dim]
        attention_mask: 输入的attention mask，形状: [num_nodes, seq_len]
    Returns:
        hidden_states: 修改后的隐藏状态，CLS位置已被替换为均值池化向量，形状与输入一致
    """
    # 1. 计算带mask的均值池化（排除padding token）
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(hidden_states.size()).float()
    # 对每个节点的所有有效token求和：[num_nodes, seq_len, hidden_dim] → [num_nodes, hidden_dim]
    sum_embeddings = torch.sum(hidden_states * input_mask_expanded, dim=1)
    # 计算每个节点的有效token数量：[num_nodes, seq_len, 1] → [num_nodes, 1]
    sum_mask = torch.clamp(input_mask_expanded.sum(dim=1), min=1e-9)
    # 得到均值池化后的句子嵌入：[num_nodes, hidden_dim]
    sentence_embeddings = sum_embeddings / sum_mask

    # 2. 将均值向量存入每个节点的CLS位置（第0个token）
    # 这一步完全保留你原来的设计，后续代码无需任何修改
    # 3. 返回修改后的hidden_states，与你原来的返回格式完全一致
    return sentence_embeddings


import torch
import torch.nn as nn
import math


def mean_pooling(token_embeddings, attention_mask):
    """带掩码的均值池化，正确处理padding token"""
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    return torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(input_mask_expanded.sum(1), min=1e-9)


import torch
import torch.nn as nn
import math


def mean_pooling(token_embeddings, attention_mask):
    """带掩码的均值池化，正确处理padding token"""
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    return torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(input_mask_expanded.sum(1), min=1e-9)


import torch
import torch.nn as nn
import math

def mean_pooling(token_embeddings, attention_mask):
    """均值池化工具函数，和你原有实现保持一致"""
    input_mask = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    return torch.sum(token_embeddings * input_mask, 1) / torch.clamp(input_mask.sum(1), min=1e-9)


class GraphBertEncoder(nn.Module):
    def __init__(self, config):
        print("全局簇+Top-m双分支门控融合版（支持全局GBATT + 批次化Top-m HL输入）")
        super(GraphBertEncoder, self).__init__()

        # 基础配置
        self.output_attentions = config.output_attentions
        self.output_hidden_states = config.output_hidden_states
        self.hidden_size = config.hidden_size

        # 多头注意力配置
        if self.hidden_size == 1024:
            self.num_attention_heads = 16
        else:
            self.num_attention_heads = 4

        self.attention_head_size = int(self.hidden_size / self.num_attention_heads)
        self.all_head_size = self.num_attention_heads * self.attention_head_size

        # 池化模式校验
        self.poolmode = config.poolmode
        valid_poolmodes = ['DC', 'ATT', 'ME', 'Test', 'SeBe']
        if self.poolmode not in valid_poolmodes:
            raise ValueError(f"无效的poolmode: {self.poolmode}，必须是{valid_poolmodes}中的一个")

        # 多头注意力参数矩阵（双分支共享，保证特征空间一致）
        self.WQ = nn.Linear(self.hidden_size, self.all_head_size)
        self.WK = nn.Linear(self.hidden_size, self.all_head_size)
        self.WV = nn.Linear(self.hidden_size, self.all_head_size)
        self.WO = nn.Linear(self.all_head_size, self.hidden_size)

        # 正则化与归一化
        self.LayerNorm = nn.LayerNorm(self.hidden_size)
        self.attn_dropout = nn.Dropout(getattr(config, 'attention_probs_dropout_prob', 0.1))
        self.hidden_dropout = nn.Dropout(getattr(config, 'hidden_dropout_prob', 0.1))

        # HL/GBATT特征归一化（统一特征分布，避免幅值干扰门控）
        self.hl_norm = nn.LayerNorm(self.hidden_size)

        # 注意力池化参数
        if self.poolmode == 'ATT':
            self.pool_attn = nn.Linear(self.hidden_size, 1)

        # ========== 修改：双层自适应门控网络 ==========
        # 输入：原始节点特征 + 全局簇输出 + Top-m邻居输出（3倍隐藏维度）
        # 输出：2个门控值
        #   - 第0位：原始特征门控（和原逻辑一致，初始偏向原始特征）
        #   - 第1位：全局簇比例门控（控制外部特征中全局簇的占比，初始0.5均衡）
        #self.gate_network = nn.Sequential(
        #    nn.Linear(self.hidden_size * 3, self.hidden_size),
        #    nn.GELU(),
        #    nn.Linear(self.hidden_size, 2)
        #)
        self.gate_network = nn.Sequential(
            nn.Linear(self.hidden_size * 3, self.hidden_size * 2),
            nn.GELU(),
            nn.LayerNorm(self.hidden_size * 2),
            nn.Linear(self.hidden_size * 2, self.hidden_size),
            nn.GELU(),
            nn.Linear(self.hidden_size, 2)
        )
        # 偏置初始化保持不变，或者全部设为0

        # 初始化门控偏置
        # 第一个门控偏置=2.0 → sigmoid(2)≈0.88，初始更依赖原始特征（和你原逻辑完全一致）
        # 第二个门控偏置=0.0 → sigmoid(0)=0.5，初始全局簇与邻居信息各占一半
        nn.init.constant_(self.gate_network[-1].bias[0], 0.0)
        nn.init.constant_(self.gate_network[-1].bias[1], 0.0)

        # 门控值打印开关
        self.print_gate_every = 100
        self.batch_counter = 0

        # 残留变量（兼容原接口）
        self.aggnum = 3

    def transpose_for_scores(self, x):
        """
        支持批次维度的多头 reshape
        输入: [batch_size, seq_len, all_head_size]
        输出: [batch_size, num_heads, seq_len, attention_head_size]
        """
        new_x_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        x = x.view(*new_x_shape)
        return x.permute(0, 2, 1, 3)

    def forward(self,
                hidden_states,
                attention_mask,
                HL,         # [batch_size, m, 768] 每个样本独立的Top-m邻居
                GBATT,      # [K, 768] 全局共享的概念簇
                graph=None,
                all_delet_belt=None,
                ):
        # ========== 1. 快捷分支（完全兼容原有逻辑） ==========
        if self.poolmode == 'Test':
            return (hidden_states,)

        if self.poolmode == 'SeBe':
            sentence_embeddings = mean_pooling(hidden_states[:, 1:, :], attention_mask[:, 1:])
            hidden_states[:, 0, :] = sentence_embeddings
            return (hidden_states,)

        # 兼容HL二维输入的降级分支
        if HL.dim() == 2:
            sentence_embeddings = mean_pooling(hidden_states[:, 1:, :], attention_mask[:, 1:])
            hidden_states[:, 0, :] = sentence_embeddings
            return (hidden_states,)

        N, T, d = hidden_states.shape

        # ========== 2. 共享：池化得到原始节点表示 ==========
        if self.poolmode == 'ME':
            original_node = mean_pooling(hidden_states, attention_mask)  # [N, d]
        elif self.poolmode == 'DC':
            original_node = hidden_states[:, 0, :]  # [N, d]
        elif self.poolmode == 'ATT':
            attn_weights = torch.softmax(self.pool_attn(hidden_states), dim=1)
            original_node = torch.sum(hidden_states * attn_weights, dim=1)  # [N, d]

        # 共享Q投影：两个注意力分支共用同一个查询向量，减少计算量
        Q = self.WQ(original_node)          # [N, all_head_size]
        Q = Q.unsqueeze(1)                  # [N, 1, all_head_size] 增加序列维度
        Q = self.transpose_for_scores(Q)    # [N, num_heads, 1, head_size]

        # ========== 3. 分支一：全局簇 GBATT 交叉注意力 ==========
        # 特征归一化 + 设备对齐
        gbatt_norm = self.hl_norm(GBATT.to(self.WK.weight.device))  # [K, d]
        gbatt_norm = gbatt_norm.unsqueeze(0)                        # [1, K, d] 增加batch维度用于广播

        K_g = self.WK(gbatt_norm)   # [1, K, all_head_size]
        V_g = self.WV(gbatt_norm)   # [1, K, all_head_size]
        K_g = self.transpose_for_scores(K_g)  # [1, num_heads, K, head_size]
        V_g = self.transpose_for_scores(V_g)  # [1, num_heads, K, head_size]

        # 计算注意力（batch维度自动广播）
        attn_score_g = torch.matmul(Q, K_g.transpose(-1, -2)) / math.sqrt(self.attention_head_size)
        attn_weight_g = torch.softmax(attn_score_g, dim=-1)  # [N, num_heads, 1, K]
        attn_weight_g = self.attn_dropout(attn_weight_g)

        # 加权聚合全局簇特征
        global_feat = torch.matmul(attn_weight_g, V_g)  # [N, num_heads, 1, head_size]
        global_feat = global_feat.permute(0, 2, 1, 3).contiguous()  # [N, 1, num_heads, head_size]
        global_feat = global_feat.view(N, self.all_head_size)       # [N, all_head_size]

        # 输出投影 + dropout
        global_feat_proj = self.WO(global_feat)
        global_feat_proj = self.hidden_dropout(global_feat_proj)  # [N, d]

        # ========== 4. 分支二：Top-m邻居 HL 交叉注意力 ==========
        # 特征归一化 + 设备对齐
        hl_norm = self.hl_norm(HL.to(self.WK.weight.device))  # [N, m, d]

        K_n = self.WK(hl_norm)   # [N, m, all_head_size]
        V_n = self.WV(hl_norm)   # [N, m, all_head_size]
        K_n = self.transpose_for_scores(K_n)  # [N, num_heads, m, head_size]
        V_n = self.transpose_for_scores(V_n)  # [N, num_heads, m, head_size]

        # 计算注意力
        attn_score_n = torch.matmul(Q, K_n.transpose(-1, -2)) / math.sqrt(self.attention_head_size)
        attn_weight_n = torch.softmax(attn_score_n, dim=-1)  # [N, num_heads, 1, m]
        attn_weight_n = self.attn_dropout(attn_weight_n)

        # 加权聚合邻居特征
        neighbor_feat = torch.matmul(attn_weight_n, V_n)  # [N, num_heads, 1, head_size]
        neighbor_feat = neighbor_feat.permute(0, 2, 1, 3).contiguous()  # [N, 1, num_heads, head_size]
        neighbor_feat = neighbor_feat.view(N, self.all_head_size)       # [N, all_head_size]

        # 输出投影 + dropout
        neighbor_feat_proj = self.WO(neighbor_feat)
        neighbor_feat_proj = self.hidden_dropout(neighbor_feat_proj)  # [N, d]

        # ========== 5. 双层门控融合 ==========
        # 拼接三门控输入：原始特征 + 全局簇输出 + 邻居输出
        gate_input = torch.cat([original_node, global_feat_proj, neighbor_feat_proj], dim=-1)  # [N, 3d]
        gates = self.gate_network(gate_input)  # [N, 2]

        # 拆分两个门控
        gate_original = torch.sigmoid(gates[:, 0:1])       # [N, 1] 原始特征权重
        gate_global_ratio = torch.sigmoid(gates[:, 1:2])   # [N, 1] 外部特征中全局簇的占比

        # 第一步：融合外部信息（全局簇 + 邻居）
        external_feat = gate_global_ratio * global_feat_proj + (1 - gate_global_ratio) * neighbor_feat_proj
        # 第二步：融合原始特征与外部信息（和你原门控逻辑完全一致）
        fused_node = gate_original * original_node + (1 - gate_original) * external_feat
        #fused_node = gate_original + external_feat

        # 层归一化
        updated_node_embeddings = self.LayerNorm(fused_node)

        # 门控统计打印（训练时调试用）
        self.batch_counter += 1
        if self.training and self.batch_counter % 100 == 0:
            avg_gate_ori = gate_original.mean().item()
            avg_gate_global = gate_global_ratio.mean().item()
            max_attn_g = attn_weight_g.max(dim=-1)[0].mean().item()
            max_attn_n = attn_weight_n.max(dim=-1)[0].mean().item()

            print(f"\n=== 双分支门控统计 (Batch {self.batch_counter}) ===")
            print(f"原始特征平均权重: {avg_gate_ori:.4f} (越接近1越依赖原始特征)")
            print(f"全局簇平均占比: {avg_gate_global:.4f} (外部特征中全局簇的比例)")
            print(f"top-m平均占比: {(1 - avg_gate_global):.4f}")
            print(f"全局簇平均最大注意力权重: {max_attn_g:.4f}")
            print(f"邻居平均最大注意力权重: {max_attn_n:.4f}")
            print("=========================================\n")

        # ========== 6. 写回  token 位置，构建输出 ==========
        output_embeddings = hidden_states.clone()
        output_embeddings[:, 0, :] = updated_node_embeddings

        outputs = (output_embeddings,)

        # 返回注意力权重
        if self.output_attentions:
            # 全局簇注意力: [N, num_heads, K]
            attn_g_out = attn_weight_g.squeeze(2)
            # 邻居注意力: [N, num_heads, m]
            attn_n_out = attn_weight_n.squeeze(2)
            outputs = outputs + (attn_g_out, attn_n_out)

        # 返回中间隐藏状态
        if self.output_hidden_states:
            outputs = outputs + (
                original_node,
                global_feat_proj,
                neighbor_feat_proj,
                updated_node_embeddings,
                gate_original,
                gate_global_ratio
            )
        #import error

        return outputs


class GraphFormers(BertPreTrainedModel):
    def __init__(self, config):
        super(GraphFormers, self).__init__(config=config)
        self.config = config
        #self.embeddings = BertEmbeddings(config=config)
        self.encoder = GraphBertEncoder(config=config)
        # print(self.base_model_prefix)
        self.neighbor_mask_ratio = 0
        print("GraphFormers")

    def forward(self,
                input_ids,
                attention_mask,
                graph,
                mainnode,
                all_delet_belt,
                HL,
                GBATT,
                neighbor_mask=None
                ):
        #print("Graphformer模块接收到all_delet",all_delet_belt)

        all_nodes_num, seq_length,dim = input_ids.shape
        #print(all_nodes_num, seq_length,dim)

        #embedding_output = self.embeddings(input_ids=input_ids) #token embedding
        embedding_output = input_ids  # token embedding

        #station_mask = torch.ones((all_nodes_num, 1), dtype=attention_mask.dtype, device=attention_mask.device)

        #attention_mask = torch.cat([station_mask, attention_mask], dim=-1)  # N 1+L

        #extended_attention_mask = (1.0 - attention_mask[:, None, None, :]) * -10000.0

        #station_placeholder = torch.zeros(all_nodes_num, 1, embedding_output.size(-1)).type(
        #    embedding_output.dtype).to(embedding_output.device)
        #embedding_output = torch.cat([station_placeholder, embedding_output], dim=1)  # N 1+L D
        # stop point 1
        # embed()
        #print(embedding_output.shape)
        #import error
        encoder_outputs = self.encoder(
            embedding_output,
            HL = HL,
            attention_mask=attention_mask,
            graph = graph,
            all_delet_belt=all_delet_belt,
            GBATT=GBATT
        )

        return encoder_outputs


import torch
import networkx as nx
from torch_geometric.data import Data
def get_all_distances_from_center(edge,numnode, center_node,max):
    """获取所有节点到中心节点的距离列表（索引对应节点编号）"""
    G = nx.Graph()
    edges = edge.t().tolist()
    G.add_edges_from(edges)
    if isinstance(edge, torch.Tensor) and edge.shape == (2, 0):
        return [0]
    # 初始化距离列表（默认-1表示不可达）
    num_nodes = numnode  # 获取总节点数（此处为10）
    distance_list = [max] * num_nodes
    #print("边", edges)

        # 计算中心节点到所有可达节点的距离
    reachable_nodes = nx.single_source_shortest_path_length(G, center_node)
    for node, dist in reachable_nodes.items():
        distance_list[node] = min(dist,max)  # 按节点编号填充距离


    return distance_list


class GraphFormersForLinkPredict(BertPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.bert = GraphFormers(config)
        self.init_weights()
        print("GraphFormersForLinkPredict")

    #def forward(self, center_input, neighbor_input=None, mask=None, **kwargs):
    def forward(self,G, mask=None, **kwargs):
        '''
        B: batch size, N: 1 + neighbour_num, L: max_token_len, D: hidden dimmension
        '''
        B=len(G)
        #rint("graphformer样本数",B)
        #print("=================")
        #print(G)
        #print(HL)
        #import error
        #print("================================")
        L=len(G[0]['emb'][0])
        #print(L)
        N=[len(i['emb']) for i in G]
        #print(N)
        #print(G)
        #import error

        input_ids_tensors = [d['emb'] for d in G]
        input_HLs_tensors = [d['HL'] for d in G]
        input_GBATT_tensors = [d['GBATT'] for d in G]
        #print(input_GBATT_tensors)
        GBATT=input_GBATT_tensors[0]
        #print(input_GBATT_tensors[0])
        #import error
        #print("原始输入形状")

        all_input_ids = torch.cat(input_ids_tensors, dim=0)
        all_HLs_ids = torch.stack(input_HLs_tensors, dim=0)

        #'attention_mask'
        #print(all_input_ids)
        #print(all_input_ids.shape)

        attention_mask_tensors = [d['attn'] for d in G]
        all_attn_mask = torch.cat(attention_mask_tensors, dim=0)
        #print(all_attn_ids)
        #print(all_attn_mask.shape)
        edge_tensor = [d['edge_index'] for d in G]
        graph = []
        for i in range(len(N)):
            graph.append({"nodenum":N[i],"edge":edge_tensor[i]})
        #=========================================
        all_edges = []
        offset = 0  # 用于调整边索引的偏移量
        mainnode=[]
        bias=0
        #print(G)
        for i in G:
            mainnode.append(bias)
            bias += len(i['emb'])
        # 遍历每个图的数据并合并边
        all_delet_belt=[]
        for data in graph:
            num_nodes = data['nodenum']
            edges = data['edge'].cpu()  # 为了简化，我们将数据移动到CPU。如果需要在GPU上处理，请保留.cuda()调用。
            # 调整边的索引以反映大图中的新节点编号
            #print("第i个图",edges)
            #print("节点数量",num_nodes)
            center_node=0
            delet_belt=get_all_distances_from_center(edges,num_nodes, center_node,3)
            #print("删除顺序表",delet_belt)
            all_delet_belt=all_delet_belt+delet_belt
            adjusted_edges = torch.stack([edges[0] + offset, edges[1] + offset], dim=0)
            all_edges.append(adjusted_edges)
            # 更新偏移量以包含当前图的节点数
            offset += num_nodes
        graph = torch.cat(all_edges, dim=1).contiguous()
        #print("全图",graph)
        #print("中心点位置",mainnode)
        #print("最终删除数据表",all_delet_belt)
        #import error
        #print(all_delet_belt)
        #print(all_input_ids.shape)
        #print(all_input_ids)
        #print(all_HLs_ids.shape)
        #import error
        D = self.config.hidden_size
        hidden_states = self.bert(all_input_ids, all_attn_mask,graph,mainnode,all_delet_belt,all_HLs_ids,GBATT)

        #print("graphformer输出",hidden_states.size())

        last_hidden_states = hidden_states[0]

        node_embeddings = last_hidden_states[:, 0:]
        #print(node_embeddings.shape)
        #print("调试模式结束")
        #import error
        return BaseModelOutputWithPoolingAndCrossAttentions(
            last_hidden_state=node_embeddings
        )
