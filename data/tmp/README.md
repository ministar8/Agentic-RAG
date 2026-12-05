# tmp —— 临时抽查产物（不进仓库）

存放离线流水线生成的临时核验文件，**可随时清空**；需要长期保留的产物一律放入 `data/corpus/` 或 `data/eval/`。除本说明外，目录内其余文件均被 `.gitignore` 忽略。

## 目录结构

```text
data/tmp/
├── clean_diff/         # loaders.py 生成的逐文档清洗前后对照（A01.md–A100.md）
└── chunks_preview.md   # chunking.py 生成的前 20 块可读预览
```

## 产物说明

- **`clean_diff/<doc_id>.md`**：记录每份 PDF 被剔除的行及删除依据（页码正则、页脚占位、页眉横幅、页首独立编号、连续重复行），并附清洗前/后各前 600 字，供人工核查是否误删正文。
- **`chunks_preview.md`**：展示前 20 个块的字数、起始页码、主节/跨节路径与正文，供切分后快速抽检。

上述文件均为在线链路不读取的派生物，重跑 `src.ingestion.loaders` / `src.ingestion.chunking` 即可重新生成。
