import json
import random
from pathlib import Path


def split_jsonl_dataset(
        input_path: str,
        train_ratio: float = 0.8,
        val_ratio: float = 0.1,
        test_ratio: float = 0.1,
        random_seed: int = 42  # 固定种子保证可复现
):
    """
    按比例拆分JSONL格式的数据集为训练集、验证集、测试集

    参数:
    input_path: 原始数据集文件路径（如Node_classification.jsonl）
    train_ratio/val_ratio/test_ratio: 划分比例（总和需为1）
    random_seed: 随机种子，保证每次划分结果一致
    """
    # 校验比例总和
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, "比例总和必须为1"

    # 1. 读取所有数据行
    print(f"正在读取数据集：{input_path}")
    all_data = []
    with open(input_path, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f):
            try:
                # 解析JSON行并清理label names中的tensor格式
                data = json.loads(line.strip())
                # 修复label names中"tensor(30)"这类格式，提取纯数字文本
                if data.get("label names") and isinstance(data["label names"][0], str):
                    label_name = data["label names"][0]
                    if "tensor(" in label_name:
                        # 提取括号内的数字
                        clean_label = label_name.replace("tensor(", "").replace(")", "")
                        data["label names"] = [clean_label]
                all_data.append(data)
            except json.JSONDecodeError as e:
                print(f"警告：第{line_num + 1}行JSON解析失败，跳过该条数据: {e}")

    total_num = len(all_data)
    print(f"成功读取{total_num}条有效数据")

    # 2. 打乱数据（固定种子保证可复现）
    random.seed(random_seed)
    random.shuffle(all_data)

    # 3. 计算划分边界
    train_end = int(total_num * train_ratio)
    val_end = train_end + int(total_num * val_ratio)

    # 4. 拆分数据
    train_data = all_data[:train_end]
    val_data = all_data[train_end:val_end]
    test_data = all_data[val_end:]

    # 5. 保存拆分后的文件
    output_dir = Path("split_dataset")
    output_dir.mkdir(exist_ok=True)  # 创建输出目录

    # 定义保存函数
    def save_data(data, save_path):
        with open(save_path, 'w', encoding='utf-8') as f:
            for item in data:
                f.write(json.dumps(item, ensure_ascii=False) + '\n')
        print(f"已保存{len(data)}条数据到：{save_path}")

    # 保存训练/验证/测试集
    save_data(train_data, output_dir / "train.jsonl")
    save_data(val_data, output_dir / "val.jsonl")
    save_data(test_data, output_dir / "test.jsonl")

    # 打印划分结果
    print("\n数据集划分完成：")
    print(f"训练集：{len(train_data)}条 ({train_ratio * 100}%)")
    print(f"验证集：{len(val_data)}条 ({val_ratio * 100}%)")
    print(f"测试集：{len(test_data)}条 ({test_ratio * 100}%)")
    print(f"所有文件保存至：{output_dir.absolute()}")


if __name__ == "__main__":
    # 替换为你的原始数据集路径
    INPUT_FILE = "Node_classification.jsonl"

    # 执行8:1:1划分
    split_jsonl_dataset(
        input_path=INPUT_FILE,
        train_ratio=0.8,
        val_ratio=0.1,
        test_ratio=0.1,
        random_seed=42  # 可修改种子改变划分结果
    )