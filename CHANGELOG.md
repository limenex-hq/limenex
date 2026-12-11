# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.2.0] - 2026-12-12

### Added

- SQLite-backed atomic reservations for workers sharing a local database,
  caller-supplied retry keys, rolling amount windows, and call velocity.
- Durable pending escalations with approval, rejection, editing, and
  versioned executor bindings for resuming after restart.
- Chained JSONL audit records for decisions, resolutions, settlements,
  and replays, with a library verifier for retained records.
- An explicit JSON-to-SQLite migration that preserves the original
  balances and creates a byte-for-byte backup.

### Changed

- SQLite admission includes live holds. Concurrent requests that previously
  passed a limit can now be refused; pending escalations hold capacity.
  Read-only evaluation still does not reserve. Windows remain opt-in.
- Existing unchained audit logs must be archived before starting a new
  chain. See the [migration guide](docs/migration-0.2.0.md).

### Fixed

- Charge, spend, send, and post now record usage after executor success, not
  before dispatch. With SQLite, a confirmed rejection releases the hold;
  an unconfirmed outcome retains it until expiry.

## [0.1.1] - 2026-12-11

### Added

- Add a CrewAI multi-agent governance example notebook. (#4, PR #10)
- Add `raise_on` to `@governed` so callers can receive selected refusal
  verdicts as `EvaluationResult` values. Raising remains the default. (#8)

### Fixed

- A synchronous `@governed` skill called inside a running event loop now
  reports an actionable error directing callers to an async skill. (#7)
- `python -m limenex validate` uses ASCII status labels so reporting a valid
  policy no longer fails on consoles that cannot encode the check mark. (#9)

## [0.1.0] - 2026-04-20

Published on [GitHub](https://github.com/limenex-hq/limenex/releases/tag/v0.1.0) and [PyPI](https://pypi.org/project/limenex/0.1.0/).

Initial public release. Limenex is a deterministic stateful governance layer for
AI agents — see the [README](./README.md) for features, quickstart, and examples.

### Added

- `python -m limenex validate [path]` CLI command for loading and validating a
  policies YAML file, with clear error messages and skill/policy counts.
  (#2, thanks [@mvanhorn](https://github.com/mvanhorn))

[Unreleased]: https://github.com/limenex-hq/limenex/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/limenex-hq/limenex/compare/v0.1.1...v0.2.0
[0.1.1]: https://github.com/limenex-hq/limenex/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/limenex-hq/limenex/releases/tag/v0.1.0
