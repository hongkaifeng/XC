import os
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer
import re
import typing as tp
from functools import lru_cache


# ===================== 1. 基础工具函数（分句+预处理） =====================
def remove_emojis(text: str) -> str:
    """移除文本中的emoji"""
    emoji_pattern = re.compile(
        "["
        "\U0001f600-\U0001f64f" "\U0001f300-\U0001f5ff" "\U0001f680-\U0001f6ff"
        "\U0001f1e0-\U0001f1ff" "\U00002702-\U000027b0" "\U000024c2-\U0001f251"
        "\U0001f900-\U0001f9ff" "\U0001f700-\U0001f77f" "\U0001f780-\U0001f7ff"
        "\U0001f800-\U0001f8ff" "\U0001fa00-\U0001fa6f" "\U0001fa70-\U0001faff"
        "\U0001f6c0-\U0001f6cf" "\U0001f6d0-\U0001f6d5" "\U0001f6f0-\U0001f6fa"
        "]+", flags=re.UNICODE
    )
    return emoji_pattern.sub(r"", text)


def resplit_by_worderror(text: str, max_sent_length: int = 50) -> tp.List[str]:
    """按单词拆分超长句子（不截断单词），适配BERT输入长度"""
    if len(text) <= max_sent_length:
        return [text.strip()]
    words = text.split()
    result, current_sent, current_len = [], [], 0
    for word in words:
        word_len = len(word) + 1 if current_sent else len(word)  # +1为空格
        if current_len + word_len <= max_sent_length:
            current_sent.append(word)
            current_len += word_len
        else:
            if current_sent:
                result.append(" ".join(current_sent).strip())
            current_sent, current_len = [word], len(word)
    if current_sent:
        result.append(" ".join(current_sent).strip())
    return [s for s in result if len(s) > 1 and any(c.isalnum() for c in s)]


def resplit_by_word(text: str, max_word_count: int = 20) -> tp.List[str]:
    """按单词数拆分超长句子（不截断单词），适配BERT输入长度
    Args:
        text: 输入句子
        max_word_count: 单片段最大单词数（而非字符数），建议设为20-30
    """
    words = text.split()
    # 若单词数≤阈值，直接返回原句
    if len(words) <= max_word_count:
        return [text.strip()]

    result, current_sent = [], []
    for word in words:
        current_sent.append(word)
        # 达到单词数阈值则拆分
        if len(current_sent) == max_word_count:
            result.append(" ".join(current_sent).strip())
            current_sent = []
    # 处理最后一批单词
    if current_sent:
        result.append(" ".join(current_sent).strip())

    # 过滤空字符串和无有效字符的片段
    return [s for s in result if len(s) > 1 and any(c.isalnum() for c in s)]




@lru_cache
def get_sent_splitter(lang: str = "en"):
    """多语言分句器（正则兜底）"""

    if 1:
        from nltk.tokenize import sent_tokenize
        import nltk
        nltk.download('punkt', quiet=True)
        print(111111111111111111111111)
        return lambda text: sent_tokenize(text)
    #else:
        # 正则兜底（优化版）
    #    def regex_splitter(text):
    #        print(11111111111111111)
            # 匹配句子边界，规避缩写/数字中的点
    #        sent_pattern = re.compile(r'(?<!\w\.\w.)(?<![A-Z][a-z]\.)(?<=\.|\?|\!)\s')
    #        sentences = sent_pattern.split(text)
    #        return [s.strip() for s in sentences if s.strip()]

    return regex_splitter


# ===================== 2. 核心类：分句+嵌入+填充/截断（新增CLS标记） =====================
class SentenceEmbeddingProcessor:
    def __init__(
            self,
            model_name: str = "sentence-transformers/all-mpnet-base-v2",
            max_sent_length: int = 500,  # 单句子拆分的最大长度
            max_emb_seq_length: int = 32,  # 嵌入序列的最终长度（填充/截断）
            emb_pad_value: float = 0.0,  # 嵌入填充值（BERT常用0）
            lang: str = "eng_Latn",
            device: str = None
    ):
        # 基础配置
        self.max_sent_length = max_sent_length
        self.max_emb_seq_length = max_emb_seq_length
        self.emb_pad_value = emb_pad_value
        self.lang = lang
        self.sent_splitter = get_sent_splitter(lang[:2])

        # 设备配置（自动适配GPU/CPU）
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")

        # 加载BERT模型和Tokenizer（Sentence-BERT兼容）
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.encoder = AutoModel.from_pretrained(model_name).to(self.device)
        self.encoder.eval()  # 推理模式

        # 获取嵌入维度（适配不同模型）
        self.emb_dim = self.encoder.config.hidden_size

        # 替换原有CLS初始化逻辑
        cls_token_id = self.tokenizer.cls_token_id  # 获取模型原生CLS token ID
        # 直接从词嵌入层获取CLS嵌入（叶子张量）
        self.cls_embedding = self.encoder.embeddings.word_embeddings(
            torch.tensor([cls_token_id], device=self.device)
        )
        # 先detach()转为独立张量，再设置requires_grad=False（兼容非叶子场景）
        self.cls_embedding = self.cls_embedding.detach()  # 切断计算图依赖
        self.cls_embedding.requires_grad = False  # 现在可以安全设置
        # 可选：保持L2归一化（对齐Sentence-BERT风格）
        self.cls_embedding = F.normalize(self.cls_embedding, p=2, dim=1)

        # ===================== 新增：初始化CLS嵌入（Concept序列专用） =====================
        # 固定初始化CLS嵌入（正态分布+L2归一化，对齐Sentence-BERT风格）
        #self.cls_embedding = torch.randn((1, self.emb_dim), device=self.device)
        #self.cls_embedding = F.normalize(self.cls_embedding, p=2, dim=1)  # L2归一化
        #self.cls_embedding.requires_grad = False  # 固定不更新

    def _pool_embeddings(self, embeddings: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """池化token嵌入为句子嵌入（对齐Sentence-BERT标准）"""
        # 掩码加权
        masked_embeddings = embeddings * attention_mask.unsqueeze(-1)
        summed = torch.sum(masked_embeddings, dim=1)

        # 计数（避免除0）
        counts = torch.clamp(torch.sum(attention_mask, dim=1, keepdim=True), min=1e-9)

        # 均值池化
        pooled = summed / counts

        # L2归一化（Sentence-BERT标准）
        pooled = F.normalize(pooled, p=2, dim=1)
        return pooled

    def generate_single_sent_emb(self, sentence: str) -> torch.Tensor:
        """生成单句的Sentence嵌入（tensor格式）"""
        # 文本编码（修复：max_length改为模型最大长度512，避免截断语义）
        encoded = self.tokenizer(
            sentence,
            padding="max_length",  # 单句内部先padding到模型最大长度
            truncation=True,
            max_length=512,  # 原16是错误的，改为512（模型最大支持长度）
            return_tensors="pt"
        ).to(self.device)

        # 推理（无梯度）
        with torch.no_grad():
            model_output = self.encoder(** encoded)

        # 池化得到句子嵌入（[1, emb_dim]）
        sent_emb = self._pool_embeddings(model_output[0], encoded["attention_mask"])
        return sent_emb.squeeze(0)  # 去掉batch维度 → [emb_dim]

    def process_single_text(self, text: str) -> tp.Dict[str, torch.Tensor]:
        """处理单条文本：分句→生成嵌入→添加CLS→填充/截断"""
        # Step 1: 预处理+分句
        text_clean = remove_emojis(text)
        #print(text)
        split_sents = self.sent_splitter(text_clean)
        print(split_sents)
        print(len(split_sents))
        #import error
        # 对超长分句进一步拆分
        final_sents = []
        for sent in split_sents:
            final_sents.extend(resplit_by_word(sent, self.max_sent_length))

        #print(final_sents)

        #import error

        # Step 2: 生成每个分句的嵌入
        sent_embs = []
        for sent in final_sents:
            emb = self.generate_single_sent_emb(sent)
            sent_embs.append(emb)

        # Step 3: 转为tensor序列 + 新增：拼接CLS标记（最前方）
        if len(sent_embs) == 0:
            # 空文本：仅保留CLS，其余填充
            emb_seq = torch.cat([
                self.cls_embedding,
                torch.full((self.max_emb_seq_length - 1, self.emb_dim), self.emb_pad_value, device=self.device)
            ], dim=0)
        else:
            # 拼接CLS（最前方）+ 分句嵌入
            cls_emb = self.cls_embedding  # [1, emb_dim]
            sent_emb_seq = torch.stack(sent_embs)  # [num_sents, emb_dim]
            emb_seq = torch.cat([cls_emb, sent_emb_seq], dim=0)  # [1+num_sents, emb_dim]

        # Step 4: 填充/截断到指定长度（适配BERT处理）
        # 截断（超过max_emb_seq_length则截断，保留CLS）
        if emb_seq.shape[0] > self.max_emb_seq_length:
            emb_seq = emb_seq[:self.max_emb_seq_length, :]  # 前max_emb_seq_length个，包含CLS
        # 填充（不足则补pad_value）
        if emb_seq.shape[0] < self.max_emb_seq_length:
            pad_len = self.max_emb_seq_length - emb_seq.shape[0]
            pad_tensor = torch.full((pad_len, self.emb_dim), self.emb_pad_value, device=self.device)
            emb_seq = torch.cat([emb_seq, pad_tensor], dim=0)

        # Step 5: 生成注意力掩码（CLS位置强制为1）
        attention_mask = (emb_seq.sum(dim=1) != self.emb_pad_value).long()
        # 强制CLS位置为1（即使全0也保留）
        attention_mask[0] = 1

        # 返回结构化结果
        return {
            "original_text": text,
            #"split_text":final_sents,
            "split_sentences": final_sents,
            "embedding_sequence": emb_seq,  # [max_emb_seq_length, emb_dim]（首位置是CLS）
            "attention_mask": attention_mask,  # CLS位置强制为1
            "cls_embedding": self.cls_embedding  # 暴露CLS嵌入（可选）
        }

    def process_sentence_list(self, sentence_list: tp.List[str]) -> tp.Dict[str, torch.Tensor]:
        """处理句子列表：批量分句→生成嵌入序列→统一填充/截断"""
        all_emb_sequences = []
        all_attention_masks = []
        all_split_sents = []
        all_split_text=[]
        ii = 0
        # 遍历列表中的每个句子
        for text in sentence_list:
            print(ii)
            ii += 1
            result = self.process_single_text(text)
            #all_split_text.append(result[])
            all_emb_sequences.append(result["embedding_sequence"])
            all_attention_masks.append(result["attention_mask"])
            all_split_sents.append(result["split_sentences"])

        # 转为批量tensor（[batch_size, max_emb_seq_length, emb_dim]）
        batch_emb_sequences = torch.stack(all_emb_sequences)
        batch_attention_masks = torch.stack(all_attention_masks)

        return {
            "batch_embeddings": batch_emb_sequences,  # 批量嵌入序列（首位置是CLS）
            "batch_attention_masks": batch_attention_masks,  # 批量注意力掩码（CLS位置为1）
            "all_split_sentences": all_split_sents,  # 所有拆分后的分句
            "embedding_dim": self.emb_dim,  # 嵌入维度
            "sequence_length": self.max_emb_seq_length,  # 序列长度
            "cls_embedding": self.cls_embedding  # 暴露CLS嵌入（可选）
        }
import time

# ===================== 3. 测试示例 =====================
if __name__ == "__main__":
    # 加载数据（修复路径转义）
    time1=time.time()
    #file_path = r"D:\mymodel\8-5maindataset\ARXIV2023\ARXIV2023.pt"  # 加r避免转义错误
    file_path = os.environ.get("XC_INPUT_PT", r"D:\mymodel\8-5maindataset\cora\cora.pt")
    #file_path = r"D:\mymodel\8-5maindataset\obgn3000\obgn3000.pt"
    data = torch.load(file_path, map_location="cpu")  # 先加载到CPU，避免GPU显存占用
    listt = data.text
    # 确保文本是字符串格式
    listt = [str(text) if not isinstance(text, str) else text for text in listt]

    # 初始化处理器
    processor = SentenceEmbeddingProcessor(
        model_name="sentence-transformers/all-mpnet-base-v2",
        max_sent_length=50,  # 单分句最大长度
        max_emb_seq_length=8,  # 嵌入序列最终长度（填充/截断到8）
        emb_pad_value=0.0,
        lang="eng_Latn"
    )

    # 处理句子列表
    result = processor.process_sentence_list(listt)
    time2 = time.time()
    print("time",time2-time1)
    # 输出关键信息
    print("===== 处理结果（含CLS标记） =====")
    print(f"批量嵌入形状: {result['batch_embeddings'].shape}")  # [N, 8, 768]（N个样本，8长度，768维）
    print(f"注意力掩码形状: {result['batch_attention_masks'].shape}")  # [N, 8]
    print(f"嵌入维度: {result['embedding_dim']}")
    print(f"所有拆分后的分句数量: {len(result['all_split_sentences'])}")

    # 验证CLS标记（首位置）
    print("\n第一个样本的CLS嵌入（前5维）:", result['batch_embeddings'][0][0][:5].tolist())
    print("第一个样本的注意力掩码（CLS位置为1）:", result['batch_attention_masks'][0].tolist())
    print("ALL样本的注意力掩码（首列全为1）:\n", result['batch_attention_masks'][:, 0])  # 所有样本CLS位置掩码为1

    # 保存结果
    data.cemb = result['batch_embeddings']
    data.cembatt = result['batch_attention_masks']
    data.cls_emb = result['cls_embedding']  # 保存CLS嵌入
    data.splittext=result['all_split_sentences']
    print(result)
    torch.save(data, 'obgn3000_COdin_with_CLS111.pt')
    print("\n结果已保存为 _COdin_with_CLS.pt")