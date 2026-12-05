# Migration notes: filename changes and exclusions

The original research folder mixed Chinese filenames, spaces, duplicate (`*副本*`) and unfinished (`*未完成*`) files, bytecode, IDE metadata, and multi-GB data. This repository keeps the code only: it renames Chinese / space-containing filenames to ASCII (table below), and excludes large data (`*.pt`, `*.tsv`, `*.jsonl`, `*.trec`), bytecode (`__pycache__`, `*.pyc`), IDE files (`.idea`), duplicates, unfinished, and empty files.

No code imports modules by their Chinese filenames, so these renames do not affect imports.

## Renamed files

| Original | New |
|---|---|
| datapipeline\sentencebert\为数据集中的所有句子生成句子级嵌入 - 加入了cls.py | gen_sentence_embeddings_with_cls.py |
| datapipeline\sentencebert\为检索数据集划分训练测试验证集.py | split_train_val_test.py |
| datapipeline\sentencebert\将class任务中的标签使用conceptbert生成初始嵌入.py | gen_label_initial_embeddings.py |
| datapipeline\sentencebert\生成nodeclassion.py | gen_nodeclassion.py |
| datapipeline\sentencebert\EX\为数据集中的所有句子生成句子级嵌入 - 加入了cls.py | gen_sentence_embeddings_with_cls.py |
| datapipeline\sentencebert\EX\检测.py | check.py |
| datapipeline\sentencebert\EX\融合.py | fuse.py |
| datapipeline\sentencebert\split_dataset\为test增加id.py | add_test_ids.py |
| datapipeline\sentencebert\split_dataset\生成testtrec.py | gen_test_trec.py |
| datapipeline\sentencebert\split_dataset\选取16个样本.py | sample_16_fewshot.py |
| datapipeline\sentencebert\TX\将class任务中的标签使用conceptbert生成初始嵌入.py | gen_label_initial_embeddings.py |
| datapipeline\sentencebert\TX\融合.py | fuse.py |
| FMD\CODIN\src\OpenLP\driver\GEN-2-EMB-topm - B 降维.py | GEN-2-EMB-topm_B_dimreduct.py |
| FMD\CODIN\src\OpenLP\driver\GEN-2-EMB-topm - SAM.py | GEN-2-EMB-topm_SAM.py |
| FMD\CODIN\src\OpenLP\models\Graphformer COdinD.py | Graphformer_COdinD.py |
| FMD\CODIN\src\OpenLP\models\Graphformer lightME.py | Graphformer_lightME.py |
| FMD\CODIN\src\OpenLP\models\Graphformer lightPE.py | Graphformer_lightPE.py |
| FMD\CODIN\src\OpenLP\models\Graphformer lightPG.py | Graphformer_lightPG.py |
| FMD\CODIN\src\OpenLP\models\Graphformer lightVA.py | Graphformer_lightVA.py |
| FMD\CODIN\src\OpenLP\models\Graphformer PE.py | Graphformer_PE.py |
| FMD\CODIN\src\OpenLP\models\Graphformer PG.py | Graphformer_PG.py |
| FMD\CODIN\src\OpenLP\models\Graphformer TGALL.py | Graphformer_TGALL.py |
| FMD\CODIN\src\OpenLP\models\Graphformer TSALL.py | Graphformer_TSALL.py |
| FMD\DOB\src\肉眼检测.py | eyeball_check.py |
| FMD\DOB\src\OpenLP\modeling 无HL.py | modeling_no_HL.py |
| FMD\DOB\src\OpenLP\dataset\data_collator 无HL.py | data_collator_no_HL.py |
| FMD\DOB\src\OpenLP\dataset\graphdataset 无HL.py | graphdataset_no_HL.py |
| FMD\DOB\src\OpenLP\driver\trainclasseval 无HL.py | trainclasseval_no_HL.py |
| FMD\DOB\src\OpenLP\models\Graphformer COdinD.py | Graphformer_COdinD.py |
| FMD\DOB\src\OpenLP\models\Graphformer lightME.py | Graphformer_lightME.py |
| FMD\DOB\src\OpenLP\models\Graphformer lightPE.py | Graphformer_lightPE.py |
| FMD\DOB\src\OpenLP\models\Graphformer lightPG.py | Graphformer_lightPG.py |
| FMD\DOB\src\OpenLP\models\Graphformer lightVA.py | Graphformer_lightVA.py |
| FMD\DOB\src\OpenLP\models\Graphformer PE.py | Graphformer_PE.py |
| FMD\DOB\src\OpenLP\models\Graphformer PG.py | Graphformer_PG.py |
| FMD\DOB\src\OpenLP\models\Graphformer TGALL.py | Graphformer_TGALL.py |
| FMD\DOB\src\OpenLP\models\Graphformer TSALL.py | Graphformer_TSALL.py |
| FMD\DOB\src\OpenLP\models\Graphformer 仅开头全局注意力.py | Graphformer_head_global_attention.py |
| FMD\DOB\src\OpenLP\models\Graphformer 无TF，仅全局注意力.py | Graphformer_global_attention_only.py |
| FMD\DOB\src\OpenLP\models\Graphformer 无全局注意力.py | Graphformer_no_global_attention.py |
| FMD\GBATT\src\肉眼检测.py | eyeball_check.py |
| FMD\GBATT\src\OpenLP\modeling 无HL.py | modeling_no_HL.py |
| FMD\GBATT\src\OpenLP\dataset\data_collator 无HL.py | data_collator_no_HL.py |
| FMD\GBATT\src\OpenLP\dataset\graphdataset 无HL.py | graphdataset_no_HL.py |
| FMD\GBATT\src\OpenLP\driver\trainclasseval 无HL.py | trainclasseval_no_HL.py |
| FMD\GBATT\src\OpenLP\models\Graphformer COdinD.py | Graphformer_COdinD.py |
| FMD\GBATT\src\OpenLP\models\Graphformer lightME.py | Graphformer_lightME.py |
| FMD\GBATT\src\OpenLP\models\Graphformer lightPE.py | Graphformer_lightPE.py |
| FMD\GBATT\src\OpenLP\models\Graphformer lightPG.py | Graphformer_lightPG.py |
| FMD\GBATT\src\OpenLP\models\Graphformer lightVA.py | Graphformer_lightVA.py |
| FMD\GBATT\src\OpenLP\models\Graphformer PE.py | Graphformer_PE.py |
| FMD\GBATT\src\OpenLP\models\Graphformer PG.py | Graphformer_PG.py |
| FMD\GBATT\src\OpenLP\models\Graphformer TGALL.py | Graphformer_TGALL.py |
| FMD\GBATT\src\OpenLP\models\Graphformer TSALL.py | Graphformer_TSALL.py |
| FMD\GBATT\src\OpenLP\models\Graphformer 仅开头全局注意力.py | Graphformer_head_global_attention.py |
| FMD\GBATT\src\OpenLP\models\Graphformer 无TF，仅全局注意力.py | Graphformer_global_attention_only.py |
| FMD\GBATT\src\OpenLP\models\Graphformer 无全局注意力.py | Graphformer_no_global_attention.py |
| FMD\TPM-gate\src\肉眼检测.py | eyeball_check.py |
| FMD\TPM-gate\src\OpenLP\modeling 无HL.py | modeling_no_HL.py |
| FMD\TPM-gate\src\OpenLP\dataset\data_collator 无HL.py | data_collator_no_HL.py |
| FMD\TPM-gate\src\OpenLP\dataset\graphdataset 无HL.py | graphdataset_no_HL.py |
| FMD\TPM-gate\src\OpenLP\driver\trainclasseval 无HL.py | trainclasseval_no_HL.py |
| FMD\TPM-gate\src\OpenLP\models\Graphformer COdinD.py | Graphformer_COdinD.py |
| FMD\TPM-gate\src\OpenLP\models\Graphformer lightME.py | Graphformer_lightME.py |
| FMD\TPM-gate\src\OpenLP\models\Graphformer lightPE.py | Graphformer_lightPE.py |
| FMD\TPM-gate\src\OpenLP\models\Graphformer lightPG.py | Graphformer_lightPG.py |
| FMD\TPM-gate\src\OpenLP\models\Graphformer lightVA.py | Graphformer_lightVA.py |
| FMD\TPM-gate\src\OpenLP\models\Graphformer PE.py | Graphformer_PE.py |
| FMD\TPM-gate\src\OpenLP\models\Graphformer PG.py | Graphformer_PG.py |
| FMD\TPM-gate\src\OpenLP\models\Graphformer TGALL.py | Graphformer_TGALL.py |
| FMD\TPM-gate\src\OpenLP\models\Graphformer TSALL.py | Graphformer_TSALL.py |
| FMD\TPM-gate\src\OpenLP\models\Graphformer 仅开头全局注意力.py | Graphformer_head_global_attention.py |
| FMD\TPM-gate\src\OpenLP\models\Graphformer 无TF，仅全局注意力.py | Graphformer_global_attention_only.py |
| FMD\TPM-gate\src\OpenLP\models\Graphformer 无全局注意力.py | Graphformer_no_global_attention.py |
