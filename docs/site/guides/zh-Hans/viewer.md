---
title: "轨迹查看器"
description: "按顺序检查智能体的决策、工具调用和最终回答。"
mdx:
  format: mdx
---

# 轨迹查看器

## 打开运行记录

传入[快速上手](/roller/docs/)中创建的运行目录，打开终端打印的地址。需要改端口时可添加 `--port 9000`。

```bash
roller view runs/my-sessions
```

查看器没有身份验证。请保留本地回环地址，查看远程运行时可按终端显示的端口建立 SSH 隧道。

## 跟踪工具调用

1. 在左侧按任务 ID、模型或错误搜索，选择一条轨迹。
2. 在时间线上展开步骤，按 `tool_call_id` 对照每次调用与返回结果。
3. 在检查器中核对初始提示词、工具定义和样本元数据。若使用模拟用户，同时查看 `conversation.json`。

![轨迹查看器](/img/roller/upstream/viewer-trajectory.gif)

## 对比模型

在不同模型间选择同一任务，找到观察结果或工具选择第一次出现差异的步骤。比较最终回答前，先核对耗时、令牌数和停止原因。

![对比模型](/img/roller/upstream/viewer-models.gif)
