---
title: "任务格式"
description: "为每次执行指定目标、输入文件和输出目录。"
mdx:
  format: mdx
---

# 任务格式

## 从一行开始

在 `tasks.jsonl` 中每行写一个 JSON 对象。使用唯一且稳定的 ID 匹配不同模型的轨迹。下方任务不需要额外文件。

```json
{"schema_version":"roller.task/v1","id":"sum","prompt":"Compute 2+3. Reply with the number only."}
```

## 添加工作区

这是 `roller init` 创建的第二个任务，为便于阅读已展开。在 JSONL 中请写成一行。

```json
{
  "schema_version": "roller.task/v1",
  "id": "02_local_markdown",
  "file_root": "files/02_local_markdown",
  "prompt": "读取 inputs/product-brief.md，把项目名称写入 outputs/name.txt，只写名称。",
  "files": {
    "inputs": [
      "inputs/product-brief.md"
    ],
    "output_dir": "outputs"
  }
}
```

`file_root` 相对任务列表解析。在 `files.inputs` 中列出所需输入，并告诉智能体将结果写到哪里。评分专用材料请放在智能体输入之外。

## 检查任务包

先完成[模型设置](/roller/docs/collect/)。对任务列表执行预演，检查任务包摘要。文件变更后可与上次计划的摘要比较。

```bash
roller collect \
  --tasks tasks.jsonl \
  --model my-openai-proxy/my-model \
  --model-config examples/config/openclaw/models.json \
  --parallel 1 --output runs --run-name quickstart --dry-run
```
