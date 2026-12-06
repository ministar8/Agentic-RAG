# 提示词模块约定

全项目在线提示词统一使用结构化 Python 模板（`PromptSpec` + 原生 LangChain `ChatPromptTemplate`），收口于 `src/prompts/`，避免散落在编排节点中的裸字符串。

## 模块分工

- `base.py`：`PromptSpec` 与 `PromptMeta`，提供构造期变量契约核对、渲染期严格参数校验、文本卫生检查、确定性 SHA 指纹与结构化 `DEBUG` 日志。
- `partials.py`：跨模板复用的共享约束常量（`DOMAIN_CONTEXT`、`HISTORY_RULE`），原生 `import` 复用。
- `templates.py`：全部在线提示词单一真源（`POLICY_ANSWER`、`ROUTE`、`ANSWER_REPAIR`、`ANSWER_VALIDATION_REPAIR`）。
- `registry.py`：统一注册表、启动期 `validate_all()` 校验、全局溯源指纹 `prompt_fingerprint()` 及 CLI 预览工具。

## 新增与修改规范

1. 在 `templates.py` 中新增 `PromptSpec`，显式声明 `id`、`version`、`required_vars`、`optional_vars` 与 `example_vars`，并加入 `ALL_SPECS`。
2. 支持任意 LangChain 消息组合：`system`、`human`、`ai`（few-shot）以及 `MessagesPlaceholder`（多轮对话历史）。
3. 改动线上提示词正文时同步更新 `version`；`prompt_fingerprint()` 会自动反映所有模板的 SHA 变化并写入运行元数据。

## 调试与校验

```bash
python -m src.prompts.registry          # 全量契约校验并列出版本与指纹
python -m src.prompts.registry --dump   # 打印所有提示词的样例渲染结果
```

回归测试见 `tests/prompts/test_prompts.py`。
