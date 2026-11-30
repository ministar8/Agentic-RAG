# 提示词模块约定

文本住 `.md`，代码只读取 / 展开 / 渲染（改提示词不动 Python）。机制与契约见 `__init__.py` 的模块 docstring，回归测试见 `tests/test_prompts.py`。

## 文件

- `<节点名>.md`：一个模型调用点一份，以节点名命名。在线只有 `answer`（仅 system 段，经 `agents/prompt.py` 拼上工具规则后交给 `create_agent`）；`assess` / `rewrite` 是已删除五节点编排的历史资料，不在在线路径。
- `_partials/<name>.md`：共享片段，只能被 `@@INCLUDE@@` 引入，不能独立 `load`。

## 格式

- system 段；需要把变量渲染进 user 消息的提示词再加一行 `---USER---` + user 段（user 段可省略）。
- system 段用 `【角色】【规则】【输出】` 组织；工具使用规则不写在 .md 里，由 `agents/prompt.py` 追加。
- 共享约束用严格整行标记 `@@INCLUDE: name@@`（名字限 `[a-z_]+`，独占一行，不递归）。
- 占位符 `{name}`；字面花括号写双花括号 `{{ }}`。

## 占位符契约

- `PROMPTS` 注册表（`__init__.py`）是单一真源；新增提示词先注册。
- 占位符**一律必传**；「可选」内容用空值表达（history 空 → 「（无）」）。
- 只有 system 段的提示词契约登记为空元组 `()`。

## 改动纪律

- 改提示词 = 改实验条件：`prompt_sha` 随之变，真模型评测报告须记录该指纹。
- 两处以上共用才抽片段；节点私有约束留本文件。
- 被证伪的版本留 git 历史，不删。