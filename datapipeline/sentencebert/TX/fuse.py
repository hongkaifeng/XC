import torch

# ===================== 1. 加载你的数据 =====================
file_path = r"cora_raw.pt"
data = torch.load(file_path, map_location="cpu")
print("原始数据加载完成：")
print(data)

# ===================== 核心参数 =====================
num_nodes = len(data.text)
device = data.edge_index.device
offset = num_nodes       # 摘要层节点偏移
total_nodes = num_nodes * 2

# ==============================================================================
# 步骤1：拼接 text + abtext 构成双层图文本
# ==============================================================================
combined_text = data.text + data.abtext

# ==============================================================================
# 步骤2：摘要层内部边（和原始图结构一致）
# ==============================================================================
original_edge = data.train_pos_edge_index
ab_inner_edge = original_edge + offset
layer_train_edges = torch.cat([original_edge, ab_inner_edge], dim=1)
print(ab_inner_edge)
print(ab_inner_edge.shape)
# ==============================================================================
# 步骤3：跨层边（对应节点双向连接）
# ==============================================================================
src = torch.arange(num_nodes, device=device)
tgt = src + offset
# 无向图：只保留单向边，不要双向！
inter_edges = torch.stack([src, tgt], dim=0)  # 这行是关键修改
print(inter_edges)
#import error
# 最终完整边
#new_edge_index = torch.cat([layer_intra_edges, inter_edges], dim=1)

# ==============================================================================
# 步骤4：训练/验证/测试边同步扩展到摘要层
# ==============================================================================
def expand_edge(edge):
    return torch.cat([edge, edge + offset], dim=1)

# 正负边扩展
#train_pos = expand_edge(data.train_pos_edge_index)
train_pos  = data.train_pos_edge_index
#val_pos   = expand_edge(data.val_pos_edge_index)
val_pos  = data.val_pos_edge_index
test_pos  = data.test_pos_edge_index

train_neg = expand_edge(data.train_neg_edge_index)
val_neg   = expand_edge(data.val_neg_edge_index)
test_neg  = expand_edge(data.test_neg_edge_index)

# ==============================================================================
# 步骤5：跨层边全部加入训练正边
# ==============================================================================
train_pos = torch.cat([train_pos, inter_edges], dim=1)

# ==============================================================================
# 构建双层图（关键：cemb、cembatt 不修改、不翻倍！）
# ==============================================================================
data_bilayer = data.clone()
#import error
# 图结构更新
data_bilayer.ex_train_edge_index = layer_train_edges
data_bilayer.inter_edges=inter_edges
data_bilayer.exnum_nodes = total_nodes
data_bilayer.extext = combined_text
#data_bilayer.splittext = combined_text

# 标签翻倍
#data_bilayer.y = data.y+data.y
#data_bilayer.label = data.label
#data_bilayer.labels = data.labels
#import error
# 边集更新
#data_bilayer.train_pos_edge_index = train_pos
#data_bilayer.val_pos_edge_index = val_pos
data_bilayer.test_pos_edge_index = inter_edges
data_bilayer.num_nodes=data_bilayer.exnum_nodes
#data_bilayer.train_neg_edge_index = train_neg
#data_bilayer.val_neg_edge_index = val_neg
#data_bilayer.test_neg_edge_index = test_neg

# ===================== 输出验证 =====================
print("\n" + "="*80)
print("✅ 双层文本图构建完成（cemb / cembatt 保持不变）")
print(f"原始节点数: {num_nodes} | 双层图节点数: {data_bilayer.num_nodes}")
print(f"训练正边总数: {data_bilayer.train_pos_edge_index.shape[1]}")
print(f"cemb 形状保持不变: {data.cemb.shape}")
print(f"cembatt 形状保持不变: {data.cembatt.shape}")
print(data_bilayer)

torch.save(data_bilayer, "cora_tx.pt")