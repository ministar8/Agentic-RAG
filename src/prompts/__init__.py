"""结构化提示词层：集中管理全部在线提示词模板、启动期校验与版本指纹。

调用方按需导入：
- `base`: `PromptSpec`（模板封装、变量核对与 SHA-256 指纹）
- `templates`: 全部在线提示词定义（`POLICY_ANSWER` / `ROUTE` / `ANSWER_REPAIR` /
  `ANSWER_VALIDATION_REPAIR` / `MEMORY_SUMMARY`）以及 `validate_all()` / `prompt_fingerprint()`
"""
