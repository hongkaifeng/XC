import json
import random
from pathlib import Path


def sample_train_data(
        train_file_path: str,
        sample_size: int = 16,
        random_seed: int = 42,  # 固定种子保证抽样结果可复现
        output_path: str = "sample_train_16.jsonl"
):
    """
    从训练集中随机抽取指定数量的样本并保存

    参数:
    train_file_path: 训练集文件路径（如train.jsonl）
    sample_size: 抽样数量（默认16）
    random_seed: 随机种子，保证每次抽样结果一致
    output_path: 抽样结果保存路径
    """
    # 1. 读取训练集数据
    print(f"正在读取训练集：{train_file_path}")
    train_data = []
    with open(train_file_path, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f):
            try:
                data = json.loads(line.strip())
                train_data.append(data)
            except json.JSONDecodeError as e:
                print(f"警告：第{line_num + 1}行JSON解析失败，跳过该条数据: {e}")

    total_train = len(train_data)
    if total_train < sample_size:
        raise ValueError(f"训练集样本数({total_train})小于抽样数量({sample_size})，无法完成抽样")

    print(f"成功读取{total_train}条训练数据，开始随机抽取{sample_size}条...")

    # 2. 固定随机种子并抽样
    random.seed(random_seed)
    sampled_data = random.sample(train_data, sample_size)

    # 3. 保存抽样结果
    output_dir = Path(output_path).parent
    output_dir.mkdir(exist_ok=True)  # 确保输出目录存在

    with open(output_path, 'w', encoding='utf-8') as f:
        for item in sampled_data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')

    print(f"\n抽样完成！")
    print(f"抽样数量：{len(sampled_data)}条")
    print(f"抽样结果保存至：{Path(output_path).absolute()}")

    # 可选：打印前3条抽样结果预览
    print("\n抽样结果预览（前3条）：")
    for i, item in enumerate(sampled_data[:3]):
        print(f"样本{i + 1} - 中心节点编号: {item['x1'][0]}, 标签: {item['labels'][0]}")


if __name__ == "__main__":
    # 替换为你的训练集文件路径（默认使用之前划分的train.jsonl）
    TRAIN_FILE = "train.jsonl"

    # 执行抽样（抽取16个样本，固定种子保证可复现）
    sample_train_data(
        train_file_path=TRAIN_FILE,
        sample_size=16,
        random_seed=42,  # 可修改种子改变抽样结果
        output_path="train_16.jsonl"
    )