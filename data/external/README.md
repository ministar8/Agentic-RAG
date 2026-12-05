# external —— 原始数据（不进仓库）

存放外部下载的只读原始语料。除本说明外，目录内其余文件均被 `.gitignore` 忽略。

## 目录结构

```text
data/external/
└── bank-rag-benchmark/
    ├── documents/                          # 100 份原始制度 PDF（A01–A100）
    ├── bank-rag-benchmark-test-cases.xlsx  # 450 道官方评测用例
    ├── README.md                           # 数据集原始说明
    └── LICENSE                             # CC BY 4.0
```

## 来源与获取

| 项 | 说明 |
|---|---|
| 数据集 | Bank RAG Benchmark（上海交通大学苏州人工智能研究院 / 智维科技） |
| 仓库 | https://github.com/sjtu-suzhou-ai-zhiwei-tech/bank-rag-benchmark |
| 许可 | CC BY 4.0（可修改与再发布，须署名） |
| 体积 | 约 25 MB |

```bash
cd data/external
git clone --depth 1 https://github.com/sjtu-suzhou-ai-zhiwei-tech/bank-rag-benchmark.git
```

## 约定

1. **只读输入**：不要直接修改原始 PDF 或 xlsx；若需修正文本内容，应在派生的 `data/corpus/bank/documents/*.md` 中调整。
2. **完整性溯源**：每份 PDF 的 `sha256`、字节数、页数与字数记录在 `data/corpus/bank/source_manifest.jsonl`，可通过 `python -m src.ingestion.loaders` 重跑并执行 L1–L14 断言校验。
3. **不入库原因**：原始 PDF 为 25 MB 二进制文件且可随时重新拉取；项目长期维护的文本真源为 `data/corpus/bank/`。
