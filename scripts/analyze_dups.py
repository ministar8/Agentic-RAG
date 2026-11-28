"""分析近重复块的分布与内容，辅助判断切块策略是否需要调整。"""

import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

chunks = [
    json.loads(line)
    for line in Path("data/corpus/bank/chunks.jsonl").read_text(encoding="utf-8").splitlines()[1:]
    if line.strip()
]

dup = [c for c in chunks if c["dup_group"]]
tpl = [c for c in chunks if c.get("is_template")]
solo = [c for c in chunks if not c["dup_group"]]

grp_sizes = Counter(c["dup_group"] for c in dup)
top10 = grp_sizes.most_common(10)

print(f"总块数: {len(chunks)}")
print(f"近重复块: {len(dup)} ({len(dup) / len(chunks):.1%})")
print(f"  其中模板段(跨>=5文档): {len(tpl)} ({len(tpl) / len(chunks):.1%})")
print(f"  其中非模板近重复: {len(dup) - len(tpl)} ({(len(dup) - len(tpl)) / len(chunks):.1%})")
print(f"唯一块: {len(solo)} ({len(solo) / len(chunks):.1%})")
print()
print(f"模板块平均长度: {statistics.mean(c['char_len'] for c in tpl):.0f}字")
print(f"唯一块平均长度: {statistics.mean(c['char_len'] for c in solo):.0f}字")
print()
print("TOP10最大重复组（成员数）:", top10)
print()

# 每个重复组跨几份文档
grp_docs = defaultdict(set)
for c in dup:
    grp_docs[c["dup_group"]].add(c["doc_id"])
doc_span_dist = Counter(len(v) for v in grp_docs.values())
print("重复组跨文档数分布:", sorted(doc_span_dist.items()))
print()

# 看最大的几个模板组的section名
print("=== 最大5个模板组的节名示例 ===")
tpl_grps = [g for g, _ in top10 if len(grp_docs[g]) >= 5][:5]
for g in tpl_grps:
    members = [c for c in chunks if c["dup_group"] == g]
    sections = Counter(c["section"] for c in members)
    print(
        f"  组{g} ({len(members)}块, 跨{len(grp_docs[g])}文档): "
        f"节名={dict(sections.most_common(3))}"
    )
    sample = members[0]
    print(f"    示例前100字: {sample['text'][:100].replace(chr(10), ' ')}")
print()

# 看非模板近重复（同一文档内或跨少量文档的）
non_tpl_grps = [g for g, _ in grp_sizes.most_common(20) if len(grp_docs[g]) < 5]
print("=== 非模板近重复组（跨<5文档）示例 ===")
for g in non_tpl_grps[:5]:
    members = [c for c in chunks if c["dup_group"] == g]
    sections = Counter(c["section"] for c in members)
    print(
        f"  组{g} ({len(members)}块, 跨{len(grp_docs[g])}文档): "
        f"节名={dict(sections.most_common(3))}"
    )
    print(f"    示例前100字: {members[0]['text'][:100].replace(chr(10), ' ')}")
