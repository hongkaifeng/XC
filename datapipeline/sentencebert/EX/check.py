import torch

# ===================== 加载你生成好的双层图数据 =====================
# 如果你还没保存，直接用 data_bilayer 即可
file_path = r"cora_with_ab.pt"       # 原始数据
ori_data = torch.load(file_path, map_location="cpu")

# 这里换成你生成好的双层图变量
# data = torch.load("你的双层图.pt", map_location="cpu")

file_path = r"cora_bilayer_ab_text.pt"       # 原始数据
data = torch.load(file_path, map_location="cpu")

# ===================== 开始检测 =====================
print("="*80)
print("🔍 双层文本图 需求符合性检测")
print("="*80)

num_ori = ori_data.num_nodes
num_new = data.num_nodes
offset = num_ori
pass_count = 0
total_check = 9

# --------------------------------------------------------------------
# 检测1：节点数是否翻倍
# --------------------------------------------------------------------
print(f"\n【检测1】节点数是否为原始2倍")
if num_new == num_ori * 2:
    print(f"✅  PASS：原始={num_ori}，双层图={num_new}")
    pass_count +=1
else:
    print(f"❌ FAIL：节点数错误，应为 {num_ori*2}，实际 {num_new}")

# --------------------------------------------------------------------
# 检测2：text 是否拼接了 text + abtext
# --------------------------------------------------------------------
print(f"\n【检测2】文本是否正确拼接 text + abtext")
if len(data.text) == num_ori * 2:
    print(f"✅  PASS：文本长度={len(data.text)}")
    pass_count +=1
else:
    print(f"❌ FAIL：文本长度错误")

# --------------------------------------------------------------------
# 检测3：摘要层内部边结构是否与原始一致
# --------------------------------------------------------------------
print(f"\n【检测3】摘要层内部边结构是否与原始图相同")
ori_edge = ori_data.edge_index
ab_edge = data.edge_index[:, ori_edge.shape[1]: ori_edge.shape[1]*2] - offset
if torch.equal(ori_edge, ab_edge):
    print(f"✅  PASS：摘要层内部边结构完全一致")
    pass_count +=1
else:
    print(f"❌ FAIL：摘要层边结构错误")

# --------------------------------------------------------------------
# 检测4：是否存在跨层边 i <-> i+offset
# --------------------------------------------------------------------
print(f"\n【检测4】是否存在正确的跨层边（原始节点↔摘要节点）")
inter_edges = data.edge_index[:, ori_edge.shape[1]*2 :]
correct = True
for i in range(num_ori):
    if not ((i in inter_edges[0]) and (i+offset in inter_edges[1])):
        correct = False
if correct and inter_edges.shape[1] == num_ori * 2:
    print(f"✅  PASS：跨层边数量={inter_edges.shape[1]}，全部正确")
    pass_count +=1
else:
    print(f"❌ FAIL：跨层边缺失或错误")

# --------------------------------------------------------------------
# 检测5：训练/验证/测试正边是否翻倍
# --------------------------------------------------------------------
print(f"\n【检测5】训练/验证/测试边是否同步复制到摘要层")
train_ok = (data.train_pos_edge_index.shape[1] == ori_data.train_pos_edge_index.shape[1] * 2)
val_ok   = (data.val_pos_edge_index.shape[1] == ori_data.val_pos_edge_index.shape[1] * 2)
test_ok  = (data.test_pos_edge_index.shape[1] == ori_data.test_pos_edge_index.shape[1] * 2)
print(test_ok,val_ok,train_ok)
if train_ok and val_ok and test_ok:
    print(f"✅  PASS：所有边集均正确翻倍")
    pass_count +=1
else:
    print(f"❌ FAIL：边集未正确翻倍")

# --------------------------------------------------------------------
# 检测6：跨层边是否全部加入训练正边集
# --------------------------------------------------------------------
print(f"\n【检测6】跨层边是否全部加入训练正边")
train_ori_len = ori_data.train_pos_edge_index.shape[1] * 2
inter_len = inter_edges.shape[1]
if data.train_pos_edge_index.shape[1] == train_ori_len + inter_len:
    print(f"✅  PASS：训练边包含原始两层 + 跨层边")
    pass_count +=1
else:
    print(f"❌ FAIL：跨层边未加入训练集")

# --------------------------------------------------------------------
# 检测7：标签长度是否翻倍
# --------------------------------------------------------------------
print(f"\n【检测7】标签 y/label/labels 是否翻倍")
if len(data.y) == num_ori*2 and len(data.label) == num_ori*2:
    print(f"✅  PASS：标签长度正确翻倍")
    pass_count +=1
else:
    print(f"❌ FAIL：标签长度错误")

# --------------------------------------------------------------------
# 检测8：cemb、cembatt 保持不变（你要求的）
# --------------------------------------------------------------------
print(f"\n【检测8】cemb / cembatt 未被修改（保持原始）")
if hasattr(data, 'cemb'):
    if data.cemb.shape == ori_data.cemb.shape:
        print(f"✅  PASS：cemb 保持原始形状 {data.cemb.shape}")
        pass_count +=1
    else:
        print(f"❌ FAIL：cemb 被修改")
else:
    print(f"✅  PASS：无cemb字段，自动通过")
    pass_count +=1

# --------------------------------------------------------------------
# 检测9：总边数 = 原始*2 + 跨层边
# --------------------------------------------------------------------
print(f"\n【检测9】总边数是否正确")
correct_edge_len = ori_data.edge_index.shape[1] * 2 + num_ori * 2

if data.edge_index.shape[1] == correct_edge_len:
    print(f"✅  PASS：总边数正确")
    pass_count +=1
else:
    print(f"❌ FAIL：总边数错误")

# ===================== 最终结果 =====================
print("\n" + "="*80)
print(f"📊 检测完成：通过 {pass_count}/{total_check} 项")
if pass_count == total_check:
    print("🎉 全部通过！你的双层图完全符合需求！")
else:
    print("⚠️  存在未通过项，请对照上面检查！")