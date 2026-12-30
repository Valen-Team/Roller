<!-- English or Chinese is welcome. Remove secrets and private data. Report security or privacy vulnerabilities privately via https://github.com/Valen-Team/Roller/security/advisories/new
中英文均可。请移除密钥和隐私信息。安全或隐私漏洞请通过上方链接私下报告。 -->

## [Approved issue / 已获批准的 Issue](https://github.com/Valen-Team/Roller/blob/main/CONTRIBUTING.md#issue-first)

<!-- Link an open issue marked ready for PR and assigned to you. Use Refs #123 for an agreed partial fix.
Otherwise the bot comments and closes this PR. For an exception, ask a maintainer to add issue-exempt before reopening.
请关联带有 ready for PR 标签且已分配给你的开放 Issue。只完成部分任务时请用 Refs #123。
未通过检查时，机器人会留言并关闭 PR。如需豁免，请等维护者添加 issue-exempt 标签后再重开。 -->
Closes #<!-- issue number / 编号 -->

## What changed and why / 改动与原因

<!-- Describe the problem, its impact and the change within the agreed scope.
说明问题、影响和约定范围内的改动。 -->

## Verification / 验证

<!-- Give reproduction steps for fixes, results before and after, commands, tests and any real runs (Harness, image, model). Note what was not covered.
修复问题时请提供复现步骤和修复前后结果。列出命令、测试和实测情况（Harness、镜像、模型），并说明未覆盖的范围。 -->

## Checklist / 检查项

- [ ] I understand and verified the whole change, including any generated code / 我理解并验证了全部改动，包括生成的代码
- [ ] I have at most two PRs awaiting review including this one, or maintainer approval for more / 含本 PR 在内，待审 PR 不超过两个，或已获维护者同意
- [ ] `python -m pytest`, `ruff check`, and `ruff format --check` pass locally / 本地已通过测试与代码检查
- [ ] Handbook updated per [docs/site/README.md](https://github.com/Valen-Team/Roller/blob/main/docs/site/README.md) for user-visible behavior changes / 如涉及用户可见的行为变更，已按手册翻译范围更新文档
- [ ] `CHANGELOG.md` updated for user-visible changes / 用户可见变更已更新 `CHANGELOG.md`
- [ ] No credentials, private data, or unintended files included / 未包含凭据、隐私数据或无关文件
