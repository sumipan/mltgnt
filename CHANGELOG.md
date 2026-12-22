# Changelog

## Unreleased

- `load_server_config` raises `ConfigError` with code `HUB_UNKNOWN_KEY` and an `Allowed: ...` hint when hub server settings YAML contains unknown top-level or `guard` keys.
- `mltgnt conversation migrate` reports a store write failure as `error[CONVERSATION_STORE_WRITE_FAILED]` with a hint (exit `2`) instead of a traceback, and prints unreadable entries and key collisions as `error[CONVERSATION_KEY_UNREADABLE]` / `error[CONVERSATION_KEY_COLLISION]` lines with a hint.

## v0.155.1

- The history of this repository starts at this version; earlier changes are not recorded here. The test suite is being rewritten and is not included yet.
