---
title: "A package rename was undone, so the original package name stands"
author: "高庆丰"
date: 2026-12-07
standing: true
id: l-73bf872a
scope: repo
status: active
src: init-review
---

## Tried and ruled out
- A refactor renamed the seat package and was reverted shortly after; no reason is recorded, so treat the rename as rejected rather than pending.
- In the code: The crate is still `ai-agent-seat`; commit `aad55e9` reverted `3c7d143`, which had renamed it to `mod-vad-bot`. Confirm with the team before attempting that rename again.

_From this repo's docs._
