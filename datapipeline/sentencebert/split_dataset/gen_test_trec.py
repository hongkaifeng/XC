import json

# ====================== 请修改这里 ======================
TEST_DATA_PATH = "testwithid.jsonl"  # 你的测试集文件路径
OUTPUT_TREC_PATH = "test.truth.trec"  # 输出文件
# ======================================================

# 打开输出文件
with open(TEST_DATA_PATH, 'r', encoding='utf-8') as fin, \
        open(OUTPUT_TREC_PATH, 'w', encoding='utf-8') as fout:
    for line in fin:
        data = json.loads(line.strip())

        # 从你的数据中读取字段
        qid = data["id"]  # 查询ID（就是你数据里的id）
        labels = data["labels"]  # 正样本标签ID列表

        # 按照 TREC 格式写入：qid 0 docid 1
        for docid in labels:
            # 标准格式：查询ID  固定0  文档ID  固定1
            fout.write(f"{qid} 0 {docid} 1\n")

print(f"✅ 生成完成！文件保存至：{OUTPUT_TREC_PATH}")