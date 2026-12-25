# Testing policy

Tests protect contracts, not implementations. A test may pin "this input
gives this output and these side effects". It must not pin function names,
private helpers, call order, source text, or documentation wording.

## Principles

1. Pin behaviour, not shape. Call the function and check the result.
2. One fact lives in one place. Do not copy constants or config into tests;
   derive expected values from the source of truth.
3. Name tests after behaviour. Issue numbers belong in docstrings only.
4. Fake only process boundaries: subprocesses, HTTP, clocks, the filesystem.
   Do not patch private helpers of the module under test and assert their
   call arguments.
5. Repository-wide invariants are convention tests under `tests/conventions/`,
   one per invariant.
6. Tests are a liability, not an asset. When a behaviour is removed, remove
   its tests in the same PR. Verify removals once in review; do not keep a
   permanent "X no longer exists" test.
7. Keep the volume in check: test lines should not exceed source lines, one
   contract per test, new files under 800 lines.
8. Do not tolerate flaky tests. A test that changes outcome on the same
   commit without a code change is defective; delete it or rewrite it
   deterministically.
9. Do not use elapsed time for pass/fail. Inject fake clocks; synchronize
   concurrency with events or barriers, not sleeps in tests.

## Rules

| ID | Rule |
|----|------|
| T1 | Do not read source text or bytecode (`inspect.getsource`, `__code__.co_consts`, `ast.parse` of `src/`) outside `tests/conventions/`. |
| T2 | Do not assert the wording of `README.md`, `CHANGELOG.md`, or docs. Convention scans for forbidden patterns are fine. |
| T3 | Do not keep removal checks (`test_*_removed`, `not hasattr(...)`, `pytest.raises(ImportError)`) as permanent tests. |
| T4 | Do not name files or functions after issue numbers, acceptance-criteria numbers, or phases. |
| T5 | Do not assert call arguments of private helpers in the module under test. Verify boundaries, check results for the rest. |
| T6 | Do not snapshot structural counts or enumerations against directory scans. Public `__all__` snapshots are contracts and are allowed. |
| T7 | Do not import host-specific vocabulary (labels, template names, phase ids) into this repository's tests. |
| T8 | Keep test files under 1,000 lines; split by module when they grow. |
| T9 | Do not write characterization tests that freeze current behaviour before a change. Write one test per acceptance criterion. |
| T12 | Coverage is an observation. The `--cov-fail-under` threshold stays at its current value and is never raised; do not add tests only to satisfy it. |
| T13 | Do not wait on real time (`sleep`, positive timeouts on `join`/`wait`/`result` used as the pass condition, or wall-clock deltas) in tests. |
| T17 | Do not fix flaky tests by extending waits, adding retries, or looser timeouts; delete or rewrite with fakes. |

## Flaky tests

A flaky test passes and fails on the same commit. Default action is deletion.
Do not lengthen waits, add retries, or replace `sleep` with equivalent delays.
Rewrites must use injected clocks and faked processes so outcomes are
deterministic.

## Time and concurrency

The convention test `tests/conventions/test_no_real_time_waits.py` enforces
part of T13: direct `time.sleep` calls and process-wide replacement of
`time.sleep`, `time.time` or `time.monotonic`. Its allow-list
`tests/conventions/known_real_time_waits.txt` must not grow.

1. Pass or fail must not depend on how fast the machine is. A wait may only
   be a safety net. Wait on an explicit signal (an event, a barrier, a file
   the fake task creates when it has started) with a generous upper bound.
   Then assert on the state, never on the elapsed time.
2. A polling predicate must treat "not there yet" as false. It must not
   raise (for example, by reading a file that does not exist yet).
3. Do not replace `time.sleep`, `time.time` or `time.monotonic` for the
   whole process. Inject the clock or sleep function into the object under
   test, or patch the name only in the module under test. Then other threads
   are not affected and not recorded.
4. A test must not leave threads or child processes running. Stop and join
   what the test started in a finalizer, and assert that it stopped.
5. Test retry, backoff and interval logic with a fake clock and a recorded
   list of requested delays, not by waiting.
6. Run a new test for concurrent or timed behaviour repeatedly before
   submitting it: `for i in $(seq 20); do pytest -q <file> || break; done`.
7. If a behaviour cannot be tested without real time, do not test it at this
   level. Say so in the test module docstring.

## Removing tests

For each candidate, ask in order: what contract does it protect; does another
behaviour test already protect it; is the contract worth keeping. Delete when
in doubt; history is in git. Rewrite only when the contract matters and no
behaviour test exists, and only if the rewrite is not longer than the original.

The inventory tool lives in the host repository:
`python3 scripts/test-policy-audit.py --repo <path-to-this-repo>` from a
`sumipan/nexus` checkout lists candidates per rule.
