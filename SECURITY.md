# Security Policy

[简体中文](#简体中文)

## Supported versions

Fixes are released for the latest version of `roller-agent` on PyPI.

## Reporting a vulnerability privately

Do not open a public issue, pull request, or discussion for a security or privacy vulnerability.

[**Report a vulnerability privately on GitHub**](https://github.com/Valen-Team/Roller/security/advisories/new) (or open the **Security** tab and choose **Report a vulnerability**). Include the Roller version, the Harness and image involved, and minimal steps to reproduce. Remove API keys, tokens, and private data before attaching logs.

## Scope

Roller runs agents in Docker containers or remote sandboxes and passes API keys through environment variables. Reports of interest include a task or model output that reaches host files outside declared inputs and outputs, credentials written to a run directory or log, and container options that weaken isolation by default.

Trajectories, wire traces, and `capture=full` Context contain the prompts, tool arguments, and results of a run. Treat a run directory as sensitive data; that content being present in it is the documented behavior.

---

## 简体中文

### 支持版本

安全修复针对 PyPI 上最新发布的 `roller-agent` 版本提供。

### 私下报告安全漏洞

请勿在公开的 Issue、PR 或讨论区中披露安全或隐私漏洞细节。

[**通过 GitHub 私下提交漏洞报告**](https://github.com/Valen-Team/Roller/security/advisories/new)（或打开仓库 **Security** 标签页点击 **Report a vulnerability**）。请注明 Roller 版本、涉及的 Harness 与镜像标签及最小复现步骤，并在附上日志前移除 API 密钥、令牌与隐私信息。

### 适用范围

Roller 在 Docker 容器或远端沙盒中运行 Agent，并通过环境变量传入 API 密钥。重点关注的问题包括：任务或模型输出越界访问声明范围外的宿主机文件、凭据被写入运行目录或日志，以及默认削弱隔离边界的容器配置。

轨迹文件、wire trace 与 `capture=full` 上下文会记录运行的提示词、工具参数与结果，请将运行目录视为敏感数据。
