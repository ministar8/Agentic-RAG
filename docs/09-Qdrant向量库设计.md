# Qdrant 向量库设计

> 编码与度量结论见 `08-向量化与索引设计.md`；本文是 Qdrant 集合、payload 索引与检索路径的正式设计。
> 决策依据：`DECISIONS` D24。三选一的对比过程见对话记录，结论是 Qdrant（Milvus 的 Lite 版不支持 Windows，pgvector 的中文分词要编译扩展）。

---

## 1. 为什么要换，换了什么不变

**换的**：检索层从「numpy 矩阵乘」变成「Qdrant collection 查询」。

**不换的**：

| 项 | 状态 |
|---|---|
| 向量存储 | **只在 Qdrant 一份**，不落本地矩阵文件（两份必然漂移） |
| `chunks.jsonl` | 仍是块级唯一真源 |
| embedding 模型与 query 前缀 | 不变（bge-m3 + 指令前缀） |
| 450 题评测集与指标口径 | 不变（`doc_recall@5` 等） |
| **0.7480 基线** | **不作废**——`exact=True` 可复现 |

关键点：Qdrant 支持 `SearchParams(exact=True)` 强制暴力扫描，结果与 numpy 逐题一致。所以这次是**换后端不换语义**，向量化阶段的全部结论继续有效。

---

## 2. Collection 设计

### 2.1 基本配置

```python
VectorParams(size=1024, distance=Distance.COSINE)
```

| 项 | 取值 | 理由 |
|---|---|---|
| 名称 | `bank_chunks_v1` | 带版本号，结构变更时可并存；实际用全量重建 |
| 维度 | 1024 | 与 bge-m3 一致 |
| 距离 | **COSINE** | 与已有设计一致；向量已 L2 归一化，分数即余弦 |
| `on_disk` | `False` | 491×1024×4 = 2 MB，全内存 |
| `on_disk_payload` | `False` | payload 约 300 KB（含正文） |
| 量化 | **不做** | scalar quantization 引入误差，与"归因要干净"的原则冲突 |

### 2.2 点 ID 策略

**用 `uint64` 序号（0…490），对应 `chunks.jsonl` 的行序（去掉首行 meta）。**

不用 UUID 的理由：序号与 `chunks.jsonl` 的行序一一对应，读回向量时能按 ID 直接还原成有序矩阵，便于做"Qdrant 检索 vs 矩阵乘"的交叉校验。全量重建时 ID 重新分配，没有增量更新的需求。

`payload.chunk_id` 保留原始 `A01#003`，它才是业务标识。**ID 只用于存储定位，不参与任何判断。**

### 2.3 Payload schema

```json
{
  "chunk_id": "A01#003",
  "doc_id": "A01",
  "doc_title": "全国工程款专用账户操作规程",
  "status": "现行有效",
  "version": "V3.0",
  "effective_date": "2025-01-01",
  "family": "工程款专用账户",
  "section": "五、标准办理流程",
  "section_span": ["五、标准办理流程", "六、支付启用与限额参数"],
  "dup_group": "D02",
  "is_template": true,
  "char_len": 467,
  "page_start": 2,
  "line_start": 26,
  "line_end": 34,
  "text": "## 五、标准办理流程\n……"
}
```

**为什么把 `text` 也存进去**：避免「Qdrant 返回 ID → 回查 chunks.jsonl」的双源结构。两处存同一份正文，就有漂移的可能；只在一处存，漂移不可能发生。250 KB 的代价换掉一类 bug，划算。

代价是需要一致性校验（见 §5 的 Q4）。

`effective_date` 用 keyword 而不是 datetime，因为存在「长期有效」「未生效」这类非日期值。

---

## 3. Payload 索引

```python
create_payload_index(field="status",         schema=KEYWORD)
create_payload_index(field="doc_id",         schema=KEYWORD)
create_payload_index(field="family",         schema=KEYWORD)
create_payload_index(field="dup_group",      schema=KEYWORD)
create_payload_index(field="is_template",    schema=BOOL)
create_payload_index(field="effective_date", schema=KEYWORD)
```

**诚实说明**：491 个点下 payload 索引的收益接近于零（暴力扫一遍也只要 0.09 ms）。建立它们不是为了让当前快，而是：

1. 过滤是本项目的核心手段（同族文档分数分不开，只能靠元数据），索引是配套的正确做法；
2. 规模扩大时不需要改设计；
3. 论文里"为过滤字段建立 payload 索引"是可写的工程细节。

---

## 4. HNSW 参数

### 4.1 两个阈值必须下调（这里踩过一次坑）

Qdrant 有两个与"要不要建/要不要用索引"相关的阈值，**单位都是 KB，默认都是 10000（即 10 MB）**：

| 参数 | 归属 | 含义 | 默认 | 本项目 |
|---|---|---|---|---|
| `indexing_threshold` | `optimizers_config` | 集合小于此值 → **优化器不建 HNSW 索引** | 10000 KB | **100 KB** |
| `full_scan_threshold` | `hnsw_config` | 集合小于此值 → **查询直接全扫描，索引不参与** | 10000 KB | **100 KB** |
| `m` | `hnsw_config` | 每节点连边数 | 16 | 16 |
| `ef_construct` | `hnsw_config` | 建图候选数 | 100 | 100 |
| `hnsw_ef`（查询时） | `SearchParams` | 搜索候选数 | 128 | 128 |

**我们的集合只有 2 MB，用默认值时两个条件都不满足**：索引不建（实测 `indexed_vectors_count = 0`），查询也全扫描。结果是 `exact=True` 与 `exact=False` **走的是同一条路径**——对照实验测出来的"ANN 召回损失 = 0"是假象，不是结论。

这个错误在文档里存在过一版（写成"10 KB 阈值，2 MB 高于它所以走 HNSW"），是把 KB 误读成了字节量级。**教训：涉及阈值的判断必须回读实际配置，不能凭对默认值的印象。**

下调到 100 KB 后：`indexed_vectors_count = 491`，索引真正建立。

### 4.2 索引生效的证明：`hnsw_ef` 曲线

只看到 `indexed_vectors_count = 491` 还不够——要证明查询真的在走图。方法是扫 `hnsw_ef`：

| `hnsw_ef` | recall@5 | p50 |
|---|---|---|
| 4 | 0.6816 | 1.35 ms |
| 8 | 0.7061 | 1.43 ms |
| 16 | 0.7310 | 1.46 ms |
| 32 | 0.7440 | 1.40 ms |
| 64 | 0.7484 | 1.43 ms |
| **128（默认）** | **0.7495** | 1.42 ms |
| exact（全扫描） | **0.7495** | — |

**单调上升的召回曲线证明 `exact=False` 确实在走 HNSW**——如果退化成全扫描，`ef` 不会产生任何影响。

两个衍生结论：

1. **ef=128 已经饱和**：与精确检索完全持平。所以在默认参数下"ANN 损失 = 0"是真的，但它成立的前提是 **ef 足够大**，不能推广成"HNSW 无损"。
2. **延迟几乎不随 ef 变化**（1.35–1.46 ms）：瓶颈在网络往返与序列化，不在索引计算。ef 从 4 提到 128（32 倍计算量）只多了 0.07 ms。

### 4.3 为什么还要保留 HNSW

491 个点上 HNSW 既没有召回优势（ef=128 与全扫描持平），也没有速度优势。保留它有两个理由：

- **对照实验需要**：能测出"近似检索的代价随 ef 变化"这条曲线，本身就是可写的结论；
- **可迁移性**：换到万级以上语料时不用重新设计，只需恢复默认阈值。

**但要如实说明**：在当前规模下，HNSW 的价值是"能研究"，不是"更快"。

---

## 5. 检索设计

### 5.1 两条路径，一个参数

| 路径 | 参数 | 用途 |
|---|---|---|
| **精确** | `SearchParams(exact=True)` | 评测基准；与 numpy 逐题对齐，保证历史指标可比 |
| **近似** | `SearchParams(exact=False, hnsw_ef=128)` | 产品路径；走 HNSW，语料扩大后自动受益 |

### 5.1.1 实际约定：不给默认值

`search()` 的 `exact` 是**必填的关键字参数**，没有默认值。理由不是洁癖，是两种误用的代价不对称：

| 误用 | 后果 |
|---|---|
| 评测忘传 `exact=True` | 指标混入 ANN 误差（0–0.4pp），**而且看不出来**——ANN 结果完全正常，不报错 |
| 产品忘传 `exact=False` | 只少了零点几毫秒，无实质损失 |

前者会静默污染实验结论，后者只是性能。所以强制每次声明。

| 场景 | 取值 |
|---|---|
| 评测 / 实验 / 消融 | `exact=True` |
| 产品 / 演示 | `exact=False`（ef=128，已饱和，指标与 exact 持平） |

**这是引入 Qdrant 的主要收益**：ANN 的代价第一次变成可测量的量，而不是"说不清"。

### 5.2 查询流程

```
query 文本
  → 加指令前缀（config.QUERY_PREFIX_MODE）
  → embedding（1024，已归一化）
  → query_points(
        collection_name="bank_chunks_v1",
        query=vec,
        limit=RECALL_K,          # 20，给融合/重排留候选
        search_params=SearchParams(exact=...),
        query_filter=可选,
        with_payload=["chunk_id","doc_id","section","section_span",
                      "dup_group","is_template","text"],
     )
  → 映射为 Evidence（保留 score / rank / payload）
```

**召回取 20 而不是 5**：后续检索阶段要做多路融合与重排，需要候选池。`limit=5` 只用于最终出包。

### 5.3 过滤的时机

| 场景 | 过滤条件 |
|---|---|
| 基线（向量化 / 检索对照） | 无 |
| 版本过滤实验（V4） | `status == "现行有效"` |
| 按文档定位 | `doc_id in [...]` |
| 排除模板段 | `is_template == false`（或改为降权，见 §6） |

**注意**：过滤会缩小候选池，可能降低召回率。这正是实验要测的——不是"加了过滤一定更好"。

### 5.4 不做什么

| 不做 | 原因 |
|---|---|
| 不做 group_by（Qdrant 的分组查询） | 切分阶段已实测：组内硬去重使 recall 从 0.7079 降到 0.6827，会误删正确文档的块 |
| 不做多向量（dense + sparse 同时查） | 第二阶段（BM25 路）再引入，一次只改一个变量 |
| 不做量化 | 引入不可归因的误差 |
| 不做 collection 别名 | 全量重建，491 点重建只要几秒，别名是过度设计 |

---

## 6. 一致性断言

建库后必须全部通过：

| # | 断言 | 方法 |
|---|---|---|
| Q1 | 点数 = 491 | `count()` |
| Q2 | **exact 模式 top-5 与 numpy 逐题一致** | 450 题，比 chunk_id 序列 |
| Q3 | 分数与 numpy 的差 < 1e-4 | 逐题最大偏差 |
| Q4 | payload 的 `text` 与 chunks.jsonl 一致 | 抽查 20 块，比 sha256 |
| Q5 | 必填 payload 字段齐全 | 全量遍历 |
| Q6 | 距离度量 = COSINE、维度 = 1024 | collection info |

**Q2 最关键**：它证明"换后端没有改变检索语义"。如果 Q2 不过，后面所有指标都不可信，必须停下排查。

---

## 7. 失效与重建

```
data/index/qdrant/           # Qdrant 存储（Docker volume，不进仓库）
data/index/index_meta.json   # 索引元数据（随 index 一起忽略，可由 chunks 重建）
```

`index_meta.json` 由 `src/ingestion/indexer.py` 统一写，记录：

| 字段 | 用途 |
|---|---|
| `collection` | 集合名 |
| `count` / `dim` | 规模自检 |
| `model` | embedding 模型 |
| `query_prefix_mode` | 前缀方案 |
| `chunks_sha256` | **失效判定依据** |
| `vectors_sha256` | 向量文件指纹 |

加载前比对 `chunks_sha256`，不一致就拒绝并提示重建。**不用时间戳判断**——重跑一次时间就变，但内容可能没变（这条在切分阶段已经踩过一次）。

重建流程（幂等）：

```
drop_collection(name)  →  create_collection(...)  →  建 payload 索引
  →  upsert（batch=64，wait=True）  →  写 index_meta.json  →  跑 Q1–Q7
```

---

## 8. 容器与运行

```bash
docker run -d --name qdrant \
  -p 6333:6333 -p 6334:6334 \
  -v "<项目>/data/index/qdrant:/qdrant/storage" \
  qdrant/qdrant:latest
```

| 项 | 值 |
|---|---|
| REST | `http://localhost:6333` |
| gRPC | `localhost:6334` |
| 存储 | 挂到 `data/index/qdrant/`（进 `.gitignore`） |
| 健康检查 | `GET /healthz` 或 `GET /collections` |

**答辩前检查**：容器是否在跑。`docker ps | grep qdrant` 一条命令。若机器不能跑 Docker，本设计不可用——这是引入 Qdrant 的固有代价，必须在论文"部署要求"里写明。

---

## 9. 实测结果（已回填）

真实数据：491 块，450 题，`data/eval/qdrant_consistency.md`。

### 9.1 一致性：换后端没有改变语义

| 结果 | 断言 | 实测 |
|---|---|---|
| ✅ | Q2a 分数序列逐位一致 | **450/450** |
| ✅ | Q2b chunk_id 可完全解释 | 完全一致 389，并列换序 36，边界并列 25，**无法解释 0** |
| ✅ | Q3 分数最大偏差 | **1.44e-07** |

**这里有一个必须写进论文的细节**：60 题的 top-5 序列与 numpy 不同，但全部由**并列分数**解释。

根源是语料的近重复（§8 的 78 组 / 310 块）：这些块在向量空间里几乎重合，分数常常**完全相同**。例如 BF-038 的第 4、5 名同为 `0.555396`，谁排前面取决于 tie-break 规则。Qdrant 与 numpy 的规则不同，于是顺序不同——但取回的是同一批分数。

**后果**：`doc_recall@5` 会在不同实现间浮动约 **0.3pp**（numpy 0.7473 vs Qdrant 0.7491）。报告指标时必须说明 tie-break 规则，否则复现不出来。这条与 `DECISIONS` R10「小于 1pp 不作结论」是同一个噪声水平。

### 9.2 exact 与 ANN：没有损失，也没有更快

| 方式 | doc_recall@5 | strict@5 | MRR | 延迟 p50 |
|---|---|---|---|---|
| numpy 精确 | 0.7489 | 0.4867 | 0.8062 | **0.20 ms** |
| Qdrant exact | **0.7500** | 0.4933 | 0.8096 | 1.73 ms |
| Qdrant ANN (HNSW, ef=128) | **0.7500** | 0.4933 | 0.8096 | 1.72 ms |

**两个结论，都跟直觉相反：**

**① ANN 召回损失 = 0，但前提是 `ef=128` 已经饱和。** 这个"0"不能读成"HNSW 无损"——§4.2 的曲线显示，ef 降到 16 时召回掉到 0.7310（−1.9pp），降到 4 时掉到 0.6816（−6.8pp）。默认 ef=128 在 491 个点上已经覆盖充分，所以与全扫描持平。**报告时必须带上 ef 值，否则这条结论无法复现，也容易被误读成"近似检索不需要代价"。**

**② HNSW 并不更快**（1.72 vs 1.73 ms，在噪声内）。这不是缺陷，是规模决定的：491 个点的暴力扫描本来就是一次矩阵乘。

**延迟数字有一个重要前提：必须走 gRPC。** 初版用 REST（HTTP），同样的查询 p50 是 **14.5 ms**、p95 24.4 ms；换成 gRPC 后 p50 降到 **1.37 ms**。见 §9.5。

### 9.5 优化：REST → gRPC（唯一值得做的一处）

| 配置 | p50 | p95 |
|---|---|---|
| REST（HTTP 6333） | 5.05 ms | **24.40 ms** |
| **gRPC（6334，`prefer_grpc=True`）** | **1.27 ms** | **1.47 ms** |
| gRPC + 精简 payload（只回 chunk_id/doc_id） | 1.00 ms | 1.40 ms |

**gRPC 快 75%，而且消除长尾**（p95 从 24.4 ms 降到 1.5 ms）。长尾比均值更要紧——演示时偶发的 20ms 卡顿比稳定 5ms 更让人怀疑系统有问题。

**结果语义完全一致**：40 题对比，chunk_id 序列 40/40 相同，分数最大差 2.97e-08（float32 与 JSON 数字的精度差异）。所以这个优化**不影响任何指标**，纯粹是传输层。

**精简 payload 只省 21%**（1.27 → 1.00 ms），而且要去掉 `text` 字段，会让"返回即可用"的设计退化回双源结构。**不值得做**——0.27 ms 换一类潜在 bug，不划算。

已在 `config.py` 设为默认：`QDRANT_PREFER_GRPC = True`，`QDRANT_TIMEOUT = 5`（原 15 s 对一个本地毫秒级服务过于宽松）。

### 9.6 明确不做的优化（附理由）

| 项 | 为什么不做 |
|---|---|
| 标量量化 / 二值量化 | 引入不可归因的分数误差，与"归因要干净"冲突；2 MB 也不需要省 |
| 调 HNSW 的 m / ef_construct | 491 点远低于适用规模，参数影响在噪声内 |
| 调大 `full_scan_threshold` | 会让 Qdrant 退化成暴力扫描，**exact/ANN 对照直接失效** |
| 精简 payload 去 text | 只省 21%，却要退回"返回 id → 回查 jsonl"的双源结构 |
| 批量查询（batch） | 单次 1.37 ms，450 题全量只要 0.6 s，批量化收益接近零 |
| snapshot 备份 | 491 点从 `chunks.jsonl` 重建只要十几秒，备份是过度设计 |
| collection 别名 / 蓝绿切换 | 全量重建耗时可忽略，别名无意义 |

### 9.3 版本过滤：分层看才对，否则会得出错误结论

| 子集 | n | 不过滤 | 过滤 `现行有效` | 差值 |
|---|---|---|---|---|
| 全部版本更新题 | 100 | 0.6690 | 0.6370 | **−3.2pp** |
| 应命中全为现行有效 | 68 | 0.6493 | **0.6934** | **+4.4pp** |
| 应命中含已废止/未生效 | 32 | 0.7109 | 0.5172 | **−19.4pp** |

**只看整体会得出「版本过滤有害」——这个结论是错的。**

真相是：100 道「版本更新」题里，**32 道的答案本身就是旧版本**。题目问的是"当时的规定"：

> 帮我还原一下 2025年1月15日成都工程款专户**当时的**材料和额度。
> → 应命中 `A05（已废止）` + `A28（现行有效）`

对这些题施加「只检索现行有效」的过滤，等于**先把答案删掉再去搜**，所以掉 19.4 个百分点。而对其余 68 道题，过滤确实是净收益（+4.4pp）。

**结论：版本过滤必须条件化——由查询是否含时间线索决定，不能对所有问题统一施加。**

这条修正了 §5.3 里"过滤是核心手段"的乐观预期。同时也说明：**单一总指标会掩盖方向相反的两类效应**，必须按子集拆开看。这个分析方法本身就值得写进论文。

### 9.4 汇总：哪些预期被推翻

| 项 | 原预期 | 实测 | 判断 |
|---|---|---|---|
| Q2 一致性 | 100% 逐题一致 | 分数 100% 一致，但 60 题顺序不同（并列） | **预期过严**，判据要按分数而非顺序 |
| Q7 ANN 召回损失 | 可能为 0 | ef=128 时 0；ef=16 时 −1.9pp；ef=4 时 −6.8pp | **依赖 ef，必须带参数报告** |
| Q8 ANN 更快 | 可能更慢 | 确实不更快（1.72 vs 1.73 ms） | 符合，差距在噪声内 |
| — | 索引是否真的生效 | 曾因阈值默认值导致 `indexed_vectors_count=0`，对照失效 | **已加 Q7 断言 + ef 曲线双重证明** |
| Q9 版本过滤 | 显著提升 | 整体 −3.2pp，分层后 +4.4 / −19.4 | **预期错误**，需条件化 |
| — | 延迟以 numpy 为参照 | REST 慢 50 倍（14.5 ms），换 gRPC 后 1.37 ms（慢 8 倍） | **成本在传输层，不在索引** |
