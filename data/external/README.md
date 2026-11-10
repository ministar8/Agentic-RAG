# external —— 原始数据（不进仓库，只留这份说明）

本目录存放**外部下载的原始数据**。除了本文件，目录内所有内容都被 `.gitignore` 排除。

## 这里放什么

```
external/
└── bank-rag-benchmark/              # 数据集根目录
    ├── documents/                   #   100 份制度 PDF（A01–A100）
    ├── bank-rag-benchmark-test-cases.xlsx
    ├── README.md                    #   数据集自带的说明
    └── LICENSE                      #   CC BY 4.0
```

## 从哪来

| 项 | 内容 |
|---|---|
| 名称 | Bank RAG Benchmark |
| 发布方 | 上海交通大学苏州人工智能研究院 / 智维科技 |
| 地址 | https://github.com/sjtu-suzhou-ai-zhiwei-tech/bank-rag-benchmark |
| 镜像 | `https://ghproxy.net/https://github.com/sjtu-suzhou-ai-zhiwei-tech/bank-rag-benchmark/archive/refs/heads/main.zip` |
| 许可 | CC BY 4.0（可改、可再发布，须署名） |
| 体积 | 约 25 MB |

## 怎么重新获取

```bash
cd data/external
git clone --depth 1 https://github.com/sjtu-suzhou-ai-zhiwei-tech/bank-rag-benchmark.git
```

或下载 zip 后解压，得到 `bank-rag-benchmark-main/`，重命名为 `bank-rag-benchmark/`。

**注意**：不要用 `raw.githubusercontent.com` 的直链，境内常连不通。

## 下载后必须校验

仓库里的 `data/corpus/bank/source_manifest.jsonl` 记录了每份 PDF 的 `sha256`、字节数、页数与字数。下载完跑一次比对：

```
python scripts/check_source.py
```

全对才继续建库。**不校验就建库，等于不知道自己在哪批文件上做实验。**

## 为什么这里大多数东西不进仓库

- 25 MB 二进制，`git diff` 无意义
- 可随时从 GitHub 重新下载
- 真正需要长期保存的是**派生结果**：`data/corpus/bank/documents/*.md`（100 个 Markdown）

**换句话说：即使外网断了、仓库没了，只要有 `data/corpus/`，语料和实验数字都还在。**

## 这一层能改吗

**不能。** 这是只读输入。发现 PDF 内容有问题，改的办法是在 `documents/*.md` 里修正（那是唯一可手改的层），不要动原始文件。
