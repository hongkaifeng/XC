import torch
#file_path = r"cora_COdin_with_CLS.pt"  # 加r避免转义错误
# file_path = r"D:\COdin\token\obgn3000_COdin_with_CLS_ytext_yemb.pt"
file_path = r"cora_tx_p.pt"
data = torch.load(file_path, map_location="cpu")  # 先加载到CPU，避免GPU显存占用
print(data)
#print(data.label_embeddings)
#print(data.cemb)
#print(data.splittext[981])
print(data.text[0])
print(data.abtext[0])
print(data.text[0+2708])