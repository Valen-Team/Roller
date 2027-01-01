---
title: "快速上手"
slug: /
description: "导入一次本地智能体会话，在查看器中回放。"
mdx:
  format: mdx
---

import Tabs from '@theme/Tabs';
import TabItem from '@theme/TabItem';

# 快速上手

<Steps>

## 安装 Roller

使用 Python 3.10 或更新版本。导入本地会话无需 Docker 或模型密钥。

<Tabs>
<TabItem value="uv" label="uv">

```bash
uv tool install roller-agent
```

</TabItem>
<TabItem value="pip" label="pip">

```bash
python -m pip install roller-agent
```

</TabItem>
</Tabs>

## 预览会话

按项目列出可用的 Claude Code、Codex、OpenCode 和 Pi 会话。预览不会写入文件。

```bash
roller import --dry-run
```

若只导入一个项目，在预览和导入时都加上 `--project "my-project"`。如果列表为空，可以[采集新轨迹](/roller/docs/collect/)。

## 打开查看器

如需将上述会话复制到一次本地运行中，执行下方命令。查看器会在终端打印本地地址。

```bash
roller import --output runs --run-name my-sessions
roller view runs/my-sessions
```

选择任务并展开一次工具调用。导入的文件可能包含私人提示词、代码和工具输出，分享或训练前请逐项审查。

</Steps>
