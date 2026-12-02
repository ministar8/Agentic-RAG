"""存取层：SQLite 表结构、迁移与查询。

只管「怎么把行读出来/写进去」，不含业务裁决（谁有权读、一轮怎么算），
也不 import `src.services` / `src.api`。SQLite 具体语法只出现在本包。
"""

from __future__ import annotations
