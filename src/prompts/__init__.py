"""结构化提示词层：集中管理全部在线提示词模板、变量契约与版本溯源。

本文件不放业务逻辑，调用方按需从子模块导入：
- `base`: `PromptSpec` / `PromptMeta`（模板封装、自动变量与卫生校验、渲染日志）
- `partials`: 跨模板共享领域约束常量
- `templates`: 全部在线提示词定义（`POLICY_ANSWER` / `ROUTE` / `ANSWER_REPAIR` /
  `ANSWER_VALIDATION_REPAIR`）
- `registry`: `REGISTRY` / `get_prompt()` / `validate_all()` / `prompt_manifest()` /
  `prompt_fingerprint()`
"""
