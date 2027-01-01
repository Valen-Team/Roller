# Roller Website Documentation Source

This directory is the sole writable source of truth for the Roller handbook published on [valen-team.github.io/roller/](https://valen-team.github.io/roller/).

- `en/`: complete English handbook (all pages).
- `zh-Hans/`: tiered Chinese translations for user-facing overview, getting-started, and cookbook guides (`index.md`, `start/introduction.md`, `start/getting-started.md`, `cookbook/*`). Fast-changing CLI, harness, task, trace, and benchmark references remain English-only and fall back cleanly on the website.
- Update docs here in the same PR as code changes.

## New collection guides

The next handbook uses [English](guides/en/index.md) and [Simplified Chinese](guides/zh-Hans/index.md) guides. Keep filenames and examples in sync in both languages. The existing `en/` and `zh-Hans/` directories still serve the live site until its navigation switches to these guides.
