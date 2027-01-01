---
title: "Trajectory viewer"
description: "Inspect an agent’s decisions, tool calls and final answer in order."
mdx:
  format: mdx
---

# Trajectory viewer

## Open a run

Pass the run directory created in [Quickstart](/roller/docs/). Open the address printed in the terminal. To change ports add `--port 9000`.

```bash
roller view runs/my-sessions
```

The viewer has no authentication. Keep it on the loopback address. For a remote run use an SSH tunnel with the printed port.

## Follow a tool call

1. Search the left column by task ID, model or error. Select a rollout.
2. In the timeline, expand a step to load its contents. Match each call to its result by `tool_call_id`.
3. In the inspector, check the initial prompt, tool definitions and sample metadata. For a simulated user, check `conversation.json` too.

![Trajectory viewer](/img/roller/upstream/viewer-trajectory.gif)

## Compare models

Select the same task across models. Find the first step where their observations or tool choices diverge. Check elapsed time, token counts and stop reasons before comparing final answers.

![Compare models](/img/roller/upstream/viewer-models.gif)
