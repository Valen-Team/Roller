---
title: "Quickstart"
slug: /
description: "Import a local agent session and inspect it in the viewer."
mdx:
  format: mdx
---

import Tabs from '@theme/Tabs';
import TabItem from '@theme/TabItem';

# Quickstart

<Steps>

## Install Roller

Use Python 3.10 or later. Local import works without Docker or a model key.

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

## Preview sessions

List available Claude Code, Codex, OpenCode and Pi sessions by project. This command writes no files.

```bash
roller import --dry-run
```

To limit the import to one project, add `--project "my-project"` to both the preview and the import. If the list is empty, [collect a new run](/roller/docs/collect/).

## Open the viewer

To copy the listed sessions into one local run, use the commands below. The viewer prints a local address in your terminal.

```bash
roller import --output runs --run-name my-sessions
roller view runs/my-sessions
```

Choose a task and expand a tool call. Imported files may contain private prompts, code and tool outputs. Inspect them before sharing or training.

</Steps>
