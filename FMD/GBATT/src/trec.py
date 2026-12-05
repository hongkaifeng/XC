import pytrec_eval
import argparse
import os

# 加载 qrel 和 run 文件
qrel = {}
run = {}

# 解析命令行参数
parser = argparse.ArgumentParser()
## Required parameters
parser.add_argument("--truth_path",default=os.environ.get("XC_TRUTH_PATH", "D:/ALLCOdin/data/Arxiv2023/COdin/NLKT/Sentencebert/split_dataset/test.truth.trec"), type=str)
#parser.add_argument("--truth_path",default="D:/mymodel/8-5maindataset/ARXIV2023/retrieve/bm25_all_trec", type=str)
parser.add_argument("--run_path", default=os.environ.get("XC_RUN_PATH2", "D:/ALLCOdin/retrievetoken2/retrieve"), type=str,
                    help="Path to the run file (default: D:/COdin/token/retrievetoken/retrieve)")
#parser.add_argument("--run_path", default="D:/mymodel/8-5maindataset/ARXIV2023/retrieve/token/retrieve", type=str,
#                    help="Path to the run file (default: D:/COdin/token/retrievetoken/retrieve)")
parser.add_argument("--output_path", default=os.environ.get("XC_EVAL_OUT", "D:/ALLCOdin/ending.txt"), type=str,
                    help="Path to save evaluation results (default: ending.txt)")
args = parser.parse_args()

# ===================== 修复1：兼容不同格式的truth文件 =====================
# 读取qrel（truth）文件，适配不同字段数量的格式
with open(args.truth_path, "r", encoding="utf-8") as f:
    for line_num, line in enumerate(f, 1):
        # 去除首尾空白，分割字段（兼容多个空格/制表符分隔）
        parts = line.strip().split()
        if not parts:  # 跳过空行
            continue
        print(parts)
        # 适配不同的trec格式：
        # 格式1（标准qrel）：query_id 0 doc_id relevance (4个字段)
        # 格式2（run格式）：query_id Q0 doc_id rank score system (6个字段)
        if len(parts) >= 4:
            # 核心字段：query_id, doc_id, relevance
            query_id = parts[0]
            doc_id = parts[2]
            # 取第4个字段作为相关性（兼容不同格式）
            rel = parts[3] if len(parts) >= 4 else "0"

            # 初始化qrel字典
            if query_id not in qrel:
                qrel[query_id] = {}
            qrel[query_id][doc_id] = int(rel)
        else:
            print(f"警告：第{line_num}行格式错误，字段数量不足：{parts}")

# ===================== 修复2：规范读取run文件 =====================
# 读取run文件（检索结果）
if os.path.exists(args.run_path):
    with open(args.run_path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            parts = line.strip().split()
            if not parts:
                continue
            #print(parts)

            # run文件标准格式：query_id Q0 doc_id rank score system (6个字段)
            if len(parts) >= 5:  # 至少需要5个字段（score在第5位）
                query_id = parts[0]
                doc_id = parts[2]
                score = parts[4]  # 分数在第5个位置（索引4）

                if query_id not in run:
                    run[query_id] = {}
                run[query_id][doc_id] = float(score)
            else:
                print(f"警告：Run文件第{line_num}行格式错误：{parts}")
else:
    raise FileNotFoundError(f"Run文件不存在：{args.run_path}")

# ===================== 评估指标计算 =====================
# 初始化评估器
evaluator = pytrec_eval.RelevanceEvaluator(
    qrel,
    {"map", "ndcg", "recip_rank", "recall_10"}  # 选择需要计算的指标
)

# 进行评估
results = evaluator.evaluate(run)

# 计算平均指标
metric_sums = {metric: 0.0 for metric in ["map", "ndcg", "recip_rank", "recall_10"]}

query_count = len(results) if results else 0

if query_count > 0:
    for query_id, metrics in results.items():
        for metric, value in metrics.items():
            if metric in metric_sums:
                metric_sums[metric] += value

    average_metrics = {metric: total / query_count for metric, total in metric_sums.items()}
else:
    average_metrics = {metric: 0.0 for metric in metric_sums}
    print("警告：没有有效的评估结果！")

# ===================== 结果保存 =====================
# 构造结果字符串
strr = ""
print("Average Metrics:")
for metric, avg_value in average_metrics.items():
    print(f"  {metric}: {avg_value:.4f}")
    strr += f"  {metric}: {avg_value:.4f}"

# 写入结果文件（追加模式）
write_content = "检索" + strr + "\n"
with open(args.output_path, 'a', encoding='utf-8') as f:
    f.write(write_content)

print(f"\n评估完成！结果已追加到：{args.output_path}")