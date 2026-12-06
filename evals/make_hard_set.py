"""由官方题库规则扰动生成「难查询集」，用于验证编排层的自纠正回边。

**为什么需要它**：`bench_450.jsonl` 上的首轮检索几乎不会失败（150 题抽样
`assess` 判定 150/150 足够），自纠正回边是死代码。难查询集通过 4 类可控扰动
制造首轮失败，才能测出「首轮失败 → 改写 → 挽回」的真实增量。

**为什么用规则扰动而不是让模型生成**：
1. 可复现（固定 seed），不依赖模型版本与温度；
2. 零成本，接真模型前后都能跑同一份数据；
3. 每类扰动有明确的失效假设，能单独归因（口语化 / 省略 / 错别字 / 意图分散）。

代价：机器造的口语化不如真人自然。接真模型后可再生成一版作对照，人工抽检。

**标注口径**：扰动只改问法，不改答案依据，所以 `expected_doc_ids` 沿用母题。
唯一的例外是「跨文档合并」——它把两题拼成一题，标注取两母题的并集；
这类题的并集可能超过 top-5，整体 recall 统计时应单独列出，不与单题意混淆。

产物：
    data/eval/benches/bench_hard.jsonl       数据（进仓库，只增不改）
    data/eval/benches/hard_set_report.md     构成说明（随数据一起重跑）

用法：python -m evals.make_hard_set
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter
from typing import Any

from src.infra import settings as C
from src.retrieval.normalize import has_content, normalize

SEED = 20261111  # 固定种子：同一份代码永远产出同一份难集
PER_TYPE = 25  # 每类 25 题，共 100 题
QTYPES = ("基础事实", "相似文档", "版本更新", "多跳检索", "逻辑推理与边界")

# ── 扰动 1：口语化 ────────────────────────────────────────────────────────────
# 假设：填充词与口语词稀释术语密度，归一与 BM25 都拿不到干净词面。
_HEAD = (
    "诶，想问下，",
    "那个，麻烦问一句，",
    "我这边想打听下，",
    "不好意思啊，",
    "随手问一句，",
)
_TAIL = ("啊", "呢", "来着", "哈", "呀")
_COLLOQUIAL = (
    ("需要什么材料", "要带啥东西"),
    ("需要哪些材料", "要带啥东西"),
    ("提交什么材料", "得交啥"),
    ("什么材料", "啥材料"),
    ("怎么规定", "咋说的"),
    ("按什么范围", "按啥口径"),
    ("如何判断", "咋判断"),
    ("能否", "能不能"),
    ("是否", "是不是"),
    ("适用", "照着"),
    ("一次说全", "给捋一遍"),
    ("算录错了吗", "算写错了不"),
)
# 只加填充词是无效的：实测 25 题 recall 退化 0.00pp——被 normalize 的边缘
# 剥离整段吃掉。必须让核心术语也口语化，查询才会真正变「糊」。
_COLLOQUIAL_TERM = (
    ("基本存款账户", "基本户"),
    ("单位银行结算账户", "单位那个户"),
    ("工程款专户", "工程那个户"),
    ("临时账户", "临时那个户"),
    ("监管协议", "监管那个协议"),
    ("适用条件", "够不够格"),
    ("审批部门", "谁签字那块"),
)

# ── 扰动 2：省略限定 ──────────────────────────────────────────────────────────
# 假设：去掉背景从句与术语全称后，查询退化成「开专户要啥」这类欠定问句，
# 检索会命中一堆相似文档但抓不准目标文档。
# 只删句首背景从句，保留核心术语里的地域/账户类型，避免标注失真。
_BACKGROUND = re.compile(
    r"^(?:我们|公司|这边|这次|有一户|成都有一户|项目|某|我在)[^，。？]{0,38}，"
)
_ABBREV = (
    ("工程款专户", "专户"),
    ("基本存款账户", "基本户"),
    ("单位银行结算账户", "单位户"),
)

# ── 扰动 3：同音 / 形近错别字 ────────────────────────────────────────────────
# 假设：CJK 二字组 BM25 对单字错误敏感（"工程款"→"工城款" 三个二字组全变），
# 而语义路对错字有鲁棒性 —— 正好制造两路候选分歧。
_TYPO = (
    ("监管协议", "监官协议"),
    ("账户", "帐户"),
    ("工程款", "工城款"),
    ("专户", "转户"),
    ("核验", "核检"),
    ("审批", "审比"),
    ("启用", "起用"),
    ("细则", "细责"),
    ("规程", "归程"),
    ("备案", "被案"),
    ("材料", "才料"),
    ("额度", "饿度"),
    ("资质", "资职"),
    ("受理", "受里"),
)

# ── 扰动 4：跨文档合并 ────────────────────────────────────────────────────────
# 假设：一句里塞两个意图，向量被稀释，首轮只能覆盖其中一半。
_MERGE_JOIN = ("，另外，", "；还有，", "，顺带问下，")

PERTURBATIONS = ("口语化", "省略限定", "同音错别字", "跨文档合并")
_CODE = {"口语化": "C", "省略限定": "E", "同音错别字": "T", "跨文档合并": "M"}


def _strip_q(s: str) -> str:
    return s.rstrip("？?。！! ").strip()


def _colloquial(q: str, rng: random.Random) -> str:
    text = _strip_q(q)
    # 疑问词只换一条：整句替换会把领域词全冲掉，噪声过大反而不可归因
    for old, new in _COLLOQUIAL:
        if old in text:
            text = text.replace(old, new, 1)
            break
    # 术语简称替换一条：这是让口语化真正产生检索退化的关键
    for old, new in _COLLOQUIAL_TERM:
        if old in text:
            text = text.replace(old, new, 1)
            break
    return rng.choice(_HEAD) + text + rng.choice(_TAIL) + "？"


def _ellipsis(q: str, rng: random.Random) -> str:
    text = _strip_q(q)
    text = _BACKGROUND.sub("", text).strip("， ")
    for old, new in _ABBREV:
        if old in text:
            text = text.replace(old, new, 1)
            break
    # 兜底：若无任何命中，砍掉**最后一个逗号之后**的补充问句，保留主问题。
    # 方向不能反：砍第一个逗号之前会把主问题整个删掉（曾产出「额度是多少？」），
    # 那样问句与 expected_doc_ids 完全脱节，是标注失真而不是「难查询」。
    if text == _strip_q(q) and "，" in text:
        text = text.rsplit("，", 1)[0]
    return (text or _strip_q(q)) + "？"


def _typo(q: str, rng: random.Random) -> str:
    text = _strip_q(q)
    hits = [(a, b) for a, b in _TYPO if a in text]
    rng.shuffle(hits)
    # 1~2 处替换，保证可读但足以打断二字组
    for old, new in hits[: rng.randint(1, 2)]:
        text = text.replace(old, new, 1)
    return text + "？"


def _merge(
    a: dict[str, Any], b: dict[str, Any], rng: random.Random
) -> tuple[str, list[str], str, str]:
    left = _strip_q(a["question"])
    if len(left) > 42:
        left = left[:42].rstrip("，、 ")
    right = _strip_q(b["question"])
    question = left + rng.choice(_MERGE_JOIN) + right + "？"
    docs = list(dict.fromkeys([*a["expected_doc_ids"], *b["expected_doc_ids"]]))
    answer = f"{a['expected_answer']}／{b['expected_answer']}"
    behavior = f"{a['expected_behavior']}；并回答：{b['expected_behavior']}"
    return question, docs, answer, behavior


def _load_base() -> list[dict[str, Any]]:
    return [json.loads(x) for x in C.BENCH.read_text(encoding="utf-8").splitlines() if x.strip()]


def _candidates(
    rng: random.Random, rows: list[dict[str, Any]], per_qtype: int
) -> dict[str, list[dict[str, Any]]]:
    """按 qtype 分层给候选母题，每个题型独立洗牌。

    多取一些是为了跳过「扰动规则无命中」的题：与其给一道题硬塞一个不相干的
    兜底替换（那样归因就断了），不如换一道真能产生实质变化的母题。
    """
    by_type: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_type.setdefault(r["qtype"], []).append(r)
    out: dict[str, list[dict[str, Any]]] = {}
    for qt in QTYPES:
        pool = list(by_type.get(qt, []))
        rng.shuffle(pool)
        out[qt] = pool[:per_qtype]
    return out


def build() -> tuple[list[dict[str, Any]], list[str]]:
    """生成难集并跑静态断言，返回题目与断言说明。"""
    rng = random.Random(SEED)
    base = _load_base()
    index = {r["case_id"]: r for r in base}
    out: list[dict[str, Any]] = []

    for ptype in PERTURBATIONS:
        pools = _candidates(rng, base, PER_TYPE * 3)
        made = 0
        for qt in QTYPES:
            need = PER_TYPE // len(QTYPES)  # 每题型 5 条，保持分层均衡
            got = 0
            for a in pools[qt]:
                if got >= need:
                    break

                if ptype == "口语化":
                    q = _colloquial(a["question"], rng)
                    docs, answer, behavior = (
                        a["expected_doc_ids"],
                        a["expected_answer"],
                        a["expected_behavior"],
                    )
                    partner = ""
                elif ptype == "省略限定":
                    q = _ellipsis(a["question"], rng)
                    docs, answer, behavior = (
                        a["expected_doc_ids"],
                        a["expected_answer"],
                        a["expected_behavior"],
                    )
                    partner = ""
                elif ptype == "同音错别字":
                    q = _typo(a["question"], rng)
                    docs, answer, behavior = (
                        a["expected_doc_ids"],
                        a["expected_answer"],
                        a["expected_behavior"],
                    )
                    partner = ""
                else:
                    # partner 优先同 qtype 且标注并集 ≤ 5，避免造出 top-5 不可能覆盖的题
                    pool = [
                        r
                        for r in base
                        if r["case_id"] != a["case_id"]
                        and r["qtype"] == a["qtype"]
                        and len(set(r["expected_doc_ids"]) | set(a["expected_doc_ids"])) <= 5
                    ]
                    if not pool:
                        pool = [r for r in base if r["case_id"] != a["case_id"]]
                    b = rng.choice(pool)
                    q, docs, answer, behavior = _merge(a, b, rng)
                    partner = b["case_id"]

                # 无命中 → 换一道母题，不硬塞兜底替换（那会破坏归因）
                if not q or _strip_q(q) == _strip_q(a["question"]):
                    continue

                got += 1
                made += 1
                out.append(
                    {
                        "case_id": f"H{_CODE[ptype]}{made:03d}",
                        "qtype": a["qtype"],
                        "question": q,
                        "difficulty": a["difficulty"],
                        "expected_behavior": behavior,
                        "expected_answer": answer,
                        "expected_doc_ids": docs,
                        # ── 溯源字段 ──
                        "source_case_id": a["case_id"],
                        "perturbation": ptype,
                        "original_question": a["question"],
                        "merge_partner_id": partner,
                    }
                )

    # ── 静态断言：宁可生成失败，也不产出脏题库 ──
    checks: list[str] = []

    def assert_that(ok: bool, msg: str) -> None:
        if not ok:
            raise AssertionError(msg)
        checks.append(msg)

    assert_that(
        len(out) == PER_TYPE * len(PERTURBATIONS),
        f"E1 题数 = {PER_TYPE * len(PERTURBATIONS)}（实测 {len(out)}）",
    )
    dist = Counter(r["perturbation"] for r in out)
    assert_that(
        all(dist[p] == PER_TYPE for p in PERTURBATIONS),
        f"E2 四类各 {PER_TYPE} 条（实测 {dict(dist)}）",
    )
    base_keys = {
        "case_id",
        "qtype",
        "question",
        "difficulty",
        "expected_behavior",
        "expected_answer",
        "expected_doc_ids",
    }
    trace_keys = {"source_case_id", "perturbation", "original_question", "merge_partner_id"}
    assert_that(
        all(base_keys | trace_keys <= set(r) for r in out), "E3 每题 7 个原字段 + 4 个溯源字段齐全"
    )
    assert_that(
        all(
            r["question"] and _strip_q(r["question"]) != _strip_q(r["original_question"])
            for r in out
        ),
        "E4 扰动后问句非空且与母题有实质差异（去标点比较）",
    )
    assert_that(all(r["source_case_id"] in index for r in out), "E5 所有母题都能在 450 题里回查")
    assert_that(all(r["expected_doc_ids"] for r in out), "E6 每题都有应命中文档")
    assert_that(
        all(has_content(normalize(r["question"])["normalized"]) for r in out),
        "E7 没有被空查询护栏拦下的题（否则测不到检索退化）",
    )
    assert_that(
        all(
            set(r["expected_doc_ids"])
            == (
                set(index[r["source_case_id"]]["expected_doc_ids"])
                | set(index[r["merge_partner_id"]]["expected_doc_ids"])
                if r["perturbation"] == "跨文档合并"
                else set(index[r["source_case_id"]]["expected_doc_ids"])
            )
            for r in out
        ),
        "E8 标注口径：单题沿用母题，合并题取两母题并集",
    )
    # 防止「把主问题删光」的退化（曾产出「额度是多少？」这种与标注脱节的问句）
    assert_that(
        all(len(_strip_q(r["question"])) >= 8 for r in out),
        "E9 每句去掉标点后 ≥ 8 字，问句仍可独立定位文档",
    )
    return out, checks


def render(rows: list[dict[str, Any]], checks: list[str]) -> str:
    """由难集题目与断言结果生成构成报告。"""
    dist = Counter(r["perturbation"] for r in rows)
    qdist = Counter(r["qtype"] for r in rows)
    L = [
        "# 难查询集构成报告",
        "",
        f"- 生成方式：`python -m evals.make_hard_set`（规则扰动，seed={SEED}，可复现）",
        f"- 产出：`{C.BENCH_HARD.relative_to(C.ROOT).as_posix()}`（{len(rows)} 条，进仓库）",
        "- 用途：**验证编排层自纠正回边**，不用于检索层的分档增益评测",
        "",
        "## 与 bench_450 的分工",
        "",
        "| 题库 | 服务对象 | 指标 |",
        "|---|---|---|",
        "| `bench_450.jsonl` | 检索层（已冻结） | doc_recall@5 / strict / mrr / 分档增益 |",
        "| `bench_hard.jsonl` | 编排层自纠正 | 首轮失败率 / 改写触发率 / 挽回率 / 引用合法率 |",
        "",
        "难集**只改问法、不改答案依据**（合并题除外），因此可与母题做配对比较；",
        "`source_case_id` 用于回查原题，排除题目本身难度的影响。",
        "",
        "## 四类扰动及失效假设",
        "",
        "| 类型 | 条数 | 制造什么困难 |",
        "|---|---:|---|",
        f"| 口语化 | {dist['口语化']} | 填充词稀释术语密度，归一与 BM25 拿不到干净词面 |",
        f"| 省略限定 | {dist['省略限定']} | 删背景从句、术语缩成简称，查询欠定 |",
        f"| 同音错别字 | {dist['同音错别字']} | 打断 CJK 二字组，制造语义路/关键词路分歧 |",
        f"| 跨文档合并 | {dist['跨文档合并']} | 一句塞两个意图，向量被稀释 |",
        "",
        "**口径提醒**：合并题的 `expected_doc_ids` 是两母题并集，可能超过 top-5；",
        "省略限定题删掉了补充问句，母题里对应那部分标注也可能变得不可达。",
        "这两类题的 recall 天然受压，整体统计时应**按扰动类型分层列出**，",
        "避免把「问句里没问」误读成「检索失败」。配对比较（同母题对照）比绝对值更可靠。",
        "",
        "## 题型分布（按母题 qtype 分层抽样）",
        "",
        "| 题型 | 条数 |",
        "|---|---:|",
    ]
    L += [f"| {k} | {v} |" for k, v in qdist.items()]
    L += ["", "## 静态断言", ""]
    L += [f"- ✅ {c}" for c in checks]
    L += ["", "## 每类抽 3 条对照", ""]
    for p in PERTURBATIONS:
        L += [f"### {p}", ""]
        for r in [x for x in rows if x["perturbation"] == p][:3]:
            L += [
                f"- `{r['case_id']}` ← `{r['source_case_id']}`",
                f"  - 原：{r['original_question']}",
                f"  - 扰：{r['question']}",
            ]
        L.append("")
    L += [
        "## 已知局限",
        "",
        "1. 规则扰动不等同真人提问；接真模型后应再生成一版模型扰动集作对照。",
        "2. 省略限定只删句首背景从句，保留地域/账户类型，避免标注与问句脱节。",
        "3. 本集**不承担**验证生成质量，答案侧指标仍需真模型。",
        "",
    ]
    return "\n".join(L)


def main() -> int:
    """命令行入口。"""
    rows, checks = build()
    C.BENCH_DIR.mkdir(parents=True, exist_ok=True)
    with C.BENCH_HARD.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (C.BENCH_DIR / "hard_set_report.md").write_text(render(rows, checks), encoding="utf-8")
    print(f"写入 {len(rows)} 条 → {C.BENCH_HARD}")
    print(f"断言 {len(checks)}/{len(checks)} 通过")
    print(f"报告 → {C.BENCH_DIR / 'hard_set_report.md'}")
    for k, v in Counter(r["perturbation"] for r in rows).items():
        print(f"  {k:<8} {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
