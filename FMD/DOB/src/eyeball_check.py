import pytrec_eval
import argparse
import os

# 初始化存储字典
qrel = {}  # 存储标准答案 {query_id: {doc_id: relevance}}
run = {}  # 存储模型输出 {query_id: {doc_id: score}}

# 解析命令行参数
parser = argparse.ArgumentParser()
parser.add_argument("--truth_path", default=os.environ.get("XC_TRUTH_PATH", "D:/mymodel/8-5maindataset/obgn3000/retrieve/test.truth.trec"), type=str)
parser.add_argument("--run_path", default=os.environ.get("XC_RUN_PATH", "D:/mymodel/truedataset/final/retrieve/token/retrieve"), type=str)
parser.add_argument("--output_path", default="ending.txt", type=str)
args = parser.parse_args()

# ===================== 1. 读取标准答案文件（qrel） =====================
with open(args.truth_path, "r", encoding="utf-8") as f:
    for line in f:
        parts = line.strip().split()
        if not parts or len(parts) < 4:
            continue
        query_id = parts[0]  # 测试样本ID
        doc_id = parts[2]  # 文档ID
        relevance = int(parts[3])  # 相关性（1=相关，0=不相关）

        if query_id not in qrel:
            qrel[query_id] = {}
        qrel[query_id][doc_id] = relevance

# ===================== 2. 读取模型输出文件（run） =====================
with open(args.run_path, "r", encoding="utf-8") as f:
    for line in f:
        parts = line.strip().split()
        if not parts or len(parts) < 5:
            continue
        query_id = parts[0]  # 测试样本ID
        doc_id = parts[2]  # 文档ID
        score = float(parts[4])  # 模型打分

        if query_id not in run:
            run[query_id] = {}
        run[query_id][doc_id] = score

# ===================== 3. 核心：按要求格式逐样本对比输出 =====================
print("=" * 150)
print("📌 测试样本对比表（肉眼核对版）")
print("=" * 150)

# 只对比双方都存在的测试样本，按样本ID升序排列
common_query_ids = sorted(set(qrel.keys()) & set(run.keys()), key=lambda x: int(x))

# 逐样本打印（严格按你的格式）
for sample_idx, query_id in enumerate(common_query_ids, start=1):
    # ---- 整理正确答案 ----
    # 格式：文档ID(相关性)，只保留相关的（relevance=1），更聚焦核心答案
    correct_docs = [f"{doc}(相关)" for doc, rel in qrel[query_id].items() if rel == 1]
    # 如果没有相关文档，显示所有文档（含不相关）
    if not correct_docs:
        correct_docs = [f"{doc}(不相关)" for doc, rel in qrel[query_id].items()]
    correct_answer = "、".join(correct_docs) if correct_docs else "无"

    # ---- 整理模型输出答案范围 ----
    # 按模型打分降序排列，取前20条（可调整），只显示文档ID
    model_docs_sorted = sorted(run[query_id].items(), key=lambda x: -x[1])
    model_docs = [doc for doc, _ in model_docs_sorted[:20]]  # 前20条足够肉眼核对
    model_output = "、".join(model_docs) if model_docs else "无"

    # ---- 严格按你的格式打印（用制表符对齐，保证排版工整） ----
    print(f"第{sample_idx}个测试样本\t正确答案：{correct_answer}\t我模型输出的答案范围：{model_output}")

print("=" * 150)

# ===================== 4. 保留原有评估指标计算（可选） =====================
print("\n📊 自动评估指标（辅助参考）：")
print("-" * 60)
evaluator = pytrec_eval.RelevanceEvaluator(qrel, {"map", "ndcg", "recip_rank", "recall_10"})
results = evaluator.evaluate(run)

# 计算平均指标
metric_sums = {m: 0.0 for m in ["map", "ndcg", "recip_rank", "recall_10"]}
query_count = len(results)
if query_count > 0:
    for res in results.values():
        for k, v in res.items():
            if k in metric_sums:
                metric_sums[k] += v
    avg_metrics = {k: v / query_count for k, v in metric_sums.items()}
else:
    avg_metrics = {k: 0.0 for k in metric_sums}

# 打印指标
for metric, value in avg_metrics.items():
    print(f"{metric:<10} : {value:.4f}")

# 保存结果到文件
with open(args.output_path, "a", encoding="utf-8") as f:
    f.write(
        f"检索 | map:{avg_metrics['map']:.4f} | ndcg:{avg_metrics['ndcg']:.4f} | recall_10:{avg_metrics['recall_10']:.4f}\n")

print(f"\n✅ 对比完成！评估结果已追加至：{args.output_path}")