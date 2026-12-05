import json


def add_id_to_jsonl(input_file, output_file):
    """
    为JSONL文件的每一行添加递增的id字段（从0开始）

    Args:
        input_file (str): 输入JSONL文件路径
        output_file (str): 输出JSONL文件路径
    """
    try:
        # 打开输入文件和输出文件
        with open(input_file, 'r', encoding='utf-8') as f_in, \
                open(output_file, 'w', encoding='utf-8') as f_out:

            # 初始化id计数器
            current_id = 0

            # 逐行读取并处理
            for line in f_in:
                # 去除行首尾的空白字符（如换行、空格）
                line = line.strip()
                if not line:  # 跳过空行
                    continue

                try:
                    # 解析JSON行
                    data = json.loads(line)

                    # 添加id字段（放在最前面）
                    data_with_id = {"id": current_id, **data}

                    # 将处理后的数据写入输出文件
                    f_out.write(json.dumps(data_with_id, ensure_ascii=False) + '\n')

                    # id递增
                    current_id += 1

                except json.JSONDecodeError as e:
                    print(f"警告：第 {current_id} 行JSON解析失败，跳过该行。错误信息：{e}")
                    continue

        print(f"处理完成！共处理 {current_id} 行数据")
        print(f"输出文件已保存至：{output_file}")

    except FileNotFoundError:
        print(f"错误：找不到文件 {input_file}")
    except Exception as e:
        print(f"处理过程中出错：{e}")


# 主程序入口
if __name__ == "__main__":
    # 请修改这里的输入/输出文件路径
    INPUT_FILE = "test.jsonl"  # 你的原始JSONL文件路径
    OUTPUT_FILE = "testwithid.jsonl"  # 处理后的输出文件路径

    add_id_to_jsonl(INPUT_FILE, OUTPUT_FILE)