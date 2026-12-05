# Code structure

## Data pipeline — `datapipeline/`
Scripts that turn raw text-attributed graphs into the tensors consumed by the model.
Key scripts (under `datapipeline/sentencebert/`, with dataset-specific copies in `EX/` and `TX/`):

| Script | Role |
|---|---|
| `gen_sentence_embeddings_with_cls.py` | Sentence → concept embeddings (frozen Sentence-BERT) with a CLS slot |
| `gen_label_initial_embeddings.py` | Initial label/concept embeddings |
| `split_train_val_test.py` | Train/val/test split |
| `add_test_ids.py`, `gen_test_trec.py` | Test IDs and TREC qrels |
| `BM25.py` | BM25 hard negatives + global clusters (HDBSCAN / Leiden) |

## Model package — `FMD/<variant>/src/OpenLP/`
A HuggingFace-style package (`OpenLP`) reusing `transformers` `TrainingArguments`:

| Path | Role |
|---|---|
| `arguments.py` | `ModelArguments`, `DataArguments`, `DenseTrainingArguments` (HfArgumentParser) |
| `modeling.py` | `DenseModel` / `DenseModelforGen` builders |
| `models/Graphformer*.py` | Model core and ablation variants |
| `dataset/graphdataset.py` | Graph/concept datasets (`GenGraphDataset`, `TrainNCCGraphDataset`, `TestGraphDataset`, …) |
| `dataset/data_collator.py` | Collators (`TrainNCCCollator`, `TrainCollator`, …) |
| `dataset/train_dataset.py`, `dataset/inference_dataset.py` | Dataset wrappers |
| `trainer/dense_trainer.py` | Training loop |
| `retriever/dense_retriever.py` | Dense retrieval / rerank utilities |
| `bm25/` | BM25 helper + `trec_eval` |
| `loss.py` | Loss helpers |
| `driver/*.py` | Entry scripts (train / eval / embed) |

## Variants — `FMD/{CODIN,DOB,GBATT,TPM-gate}/`
The four folders share the same `OpenLP` skeleton but differ in the model/core implementation.
They correspond to the model and ablation variants used in the paper.

## Paper → code (approximate; please verify)
- **Concept compression** — `gen_sentence_embeddings_with_cls.py`, `driver/GEN-2-EMB*.py`.
- **Semantic context (global clusters / Top-m / DGF)** — `driver/GEN-2-EMB-topm*.py`,
  `GEN-2-EMB-mcan.py`, `GEN-2-EMB-SAM.py`, and the `models/Graphformer*.py` variants.
  Retrieval strategies: exact / RAP-Top-m / CAP-Top-m.
- **Relational concept encoding** — `models/Graphformer*.py`, `dataset/graphdataset.py`,
  `driver/traineval.py`.
- **Objectives (relevance prediction / masked concept prediction / geometric reg.)** —
  `loss.py`, `modeling.py`, `dataset/data_collator.py`.
