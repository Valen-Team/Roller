# 导入本地 Pi 会话

[English](README.md)

导入一个 Pi v3 会话，在 Viewer 中查看选中的分支，并导出经过验证的 SFT。
再导入同一会话但不提供捕获的 Calls，看看为什么能查看的轨迹不一定能用于训练。

需要 Python 3.10 或更高版本，以及 Roller 0.8.0 或更高版本。请在 Roller
仓库根目录执行以下命令，并确保 `roller` 已在 PATH 中。准备好 Roller 和
仓库后，均可离线运行，不需要 Pi、Node.js、Docker、模型端点或 API key。

## 1. 导入并查看示例会话

[示例文件](fixtures/session.jsonl) 是一份合成的 Pi v3 会话。选中的分支要求助手
读取 `note.txt`，包含一次 `read` 调用、工具返回结果和回复 `Bring a map.`。同一
文件还保存了一条兄弟分支的回复。末尾的元数据指回了包含工具调用的分支。

同目录的 [Calls 示例](fixtures/session.jsonl.calls.jsonl) 使用 `roller.call/v1`
格式保存两组匹配的合成 Chat Completions 请求和响应。这些文件是导入时的输入，
不是 `roller import` 生成的。导入过程中不会执行工具或调用模型。

```bash
scratch_dir="$(mktemp -d)"
session_file=examples/cookbook/pi-local-import/fixtures/session.jsonl

roller import --harness pi --dry-run "$session_file"
roller import --harness pi "$session_file" \
  --output "$scratch_dir/runs" --run-name pi-with-calls

with_calls_run="$scratch_dir/runs/pi-with-calls"
sample_dir="$with_calls_run/samples/pi-demo-model/00000001_pi-demo-session"
cmp "$session_file" "$sample_dir/trace.jsonl"
```

预览会在 `pi-demo` 下列出一个会话，不会写入文件。正式导入会报告新增一个样本，
且该样本有 SFT 记录。原始文件（包括兄弟分支的回复）逐字节一致，`cmp` 不会输出。

```bash
roller view "$with_calls_run"
```

打开命令打印的网址。在任务列表中点击 **Pi local import demo** 下方的
**pi-demo-model**，展开第 1 步即可查看 `read` 调用和工具结果。第 2 步显示
`Bring a map.`，兄弟分支的回复不会出现。这里展示的是选中分支的原始历史，
而不是 Pi 应用上下文压缩后的界面。如果要在同一终端继续，先用 Ctrl+C 停止 Viewer。

## 2. 导出经过验证的 SFT 分段

```bash
roller export --format sft "$with_calls_run" --output "$scratch_dir/sft-with-calls"
wc -l "$scratch_dir/sft-with-calls/sft_segments.jsonl"
```

导出会报告 `sft_segments.jsonl` 中有两条记录。每个分段只把本次助手回复作为
训练目标，由 `target_start_index` 标记。第二个分段把先前的工具调用和结果作为
最终回复的输入。传统的 `sft.jsonl` 不支持这种掩码，因此其中有零条记录。

导入自己的 Pi 会话时，请把另行捕获的 `roller.call/v1` 证据放到原文件旁边，
命名为 `<session>.jsonl.calls.jsonl`。Roller 按保存的助手响应 ID 匹配调用，
并把重建的消息、工具定义和回复与捕获的 Calls 对照。支持的是使用普通函数工具
的文本 Chat Completions；缺少证据或对不上时，SFT 不可用。

## 3. 不带 Calls 重导同一会话

只复制原始会话到新目录，原示例和 Calls 保持不变。

```bash
mkdir "$scratch_dir/no-calls"
cp "$session_file" "$scratch_dir/no-calls/session.jsonl"
roller import --harness pi "$scratch_dir/no-calls/session.jsonl" \
  --output "$scratch_dir/runs" --run-name pi-without-calls

without_calls_run="$scratch_dir/runs/pi-without-calls"
roller export --format sft "$without_calls_run" --output "$scratch_dir/sft-without-calls"
roller view "$without_calls_run"
```

导入仍会新增一个样本，同一段对话和工具结果仍可查看。再次点击 **pi-demo-model**。
如果没有看到 Inspector 面板，点击轨迹步骤上方的 **Inspector**。在 **概览**
（英文界面为 **Overview**）标签页中，**SFT 不可用**（**SFT unavailable**）会显示
`missing captured Pi model Calls for per-call verification`，即缺少逐次验证所需的调用记录。

导出会报告零条记录，并以 `conversion_unavailable` 跳过一个样本，不会为该 run 创建
`sft_segments.jsonl`。
