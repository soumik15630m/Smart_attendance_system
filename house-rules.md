# House rules

Working rules for agents in the Smart Attendance System repository. Read this
file at the start of every session as required by AGENTS.md. Keep both files
tracked so the instructions travel with the repository.

## Project goal

- Build face detection that meets the highest industry standards for accuracy,
  robustness, and reliability, with the best achievable performance on the
  supported hardware. Evaluate quality on representative real-world conditions.
- Correctness comes first. Never sacrifice detection quality, recognition
  accuracy, or attendance correctness for lower latency, higher throughput,
  or lower resource use. Reject optimizations that compromise these guarantees.
- Optimize from measured bottlenecks. Accept a performance improvement only
  with reproducible benchmarks and regression evidence that correctness and
  quality are preserved. Do not claim industry-leading quality without evidence.

## Ownership and writing

- Author and commit as soumik15630m <soumik15630m@gmail.com>. Check both author
  and committer identities before committing. Use command-scoped Git settings
  if needed; do not change global Git configuration.
- Commit messages are one short, human-written line in plain ASCII. Describe
  the concrete change. No body unless requested, no AI attribution, no
  Co-Authored-By trailer, and no assistant signatures.
- Use plain ASCII in new or changed source text, comments, docstrings,
  documentation, configuration, filenames, and commit messages. Use ordinary
  quotes, hyphens, and three periods instead of smart punctuation. This is a
  text-authoring rule; preserve existing non-ASCII content outside the change,
  user names and other runtime data, and binary assets.
- Comments are sparse and useful: explain an invariant, a non-obvious
  constraint, a security boundary, or a reason the obvious approach is wrong.
  Write like a developer leaving a note for the next developer. Do not narrate
  the next line, add assistant commentary, or leave change-history comments.
- Prefer clear names and small, direct functions. Follow the surrounding code
  and configured formatters. Avoid unrelated cleanup, speculative abstractions,
  placeholder implementations, and TODOs standing in for requested behavior.

## Safe Git and atomic commits

- Start by checking the current branch, working tree, and staged diff. Separate
  pre-existing user work from changes made for the task. Never overwrite,
  delete, revert, or commit unrelated work.
- A fetched remote branch is not a merged local branch. Do not pull, merge,
  rebase, or switch branches just because the local branch is behind. Report
  divergence when it affects the task. Use the STK/ prefix for new branches.
- Make atomic commits: the smallest substantial, self-contained change that
  has one purpose, works on its own, and can be reviewed or reverted on its own.
  Keep a feature or fix with the tests, configuration, migration, and docs it
  needs. Do not split inseparable pieces just to make commits smaller.
- Commit each completed, validated feature, fix, or independent documentation
  change before moving to the next independent change. Do not wait for the
  entire task to end and bundle unrelated work into one commit. Do not create
  commits for arbitrary line counts, unfinished scaffolding, or broken states.
- Before committing, review the diff, run the checks relevant to that change,
  and inspect the exact staged diff with git diff --cached. Stage explicit
  paths or hunks; never blindly use git add . or git add -A in a dirty tree.
- Never stage secrets, local environment files (including .env.try), logs,
  model downloads, database dumps, or generated caches. Keep .env.example
  limited to safe example values.
- After committing, verify the commit contents, author, committer, and working
  tree. Report the commit and any remaining changes or validation limitations.
- A local commit does not authorize a push, merge, release, or deployment.
  Perform those only when requested. Do not bypass hooks or failed checks to
  make a commit appear complete.
- Destructive history or cleanup actions need explicit user authorization:
  reset --hard, clean, discarding changes, history rewriting (including amend
  and rebase), force-pushing, and deleting branches or worktrees. Explain the
  concrete effect before asking. Existing explicit authorization still applies.

## Correctness for this repository

- Preserve the split between edge inference and the FastAPI server. Keep API
  contracts, embedding validation, recognition distance semantics, attendance
  deduplication, and cache-outage behavior consistent unless changing them is
  part of the task. Do not claim liveness or replay protection without evidence.
- Preserve authentication, local-only access controls, and safe defaults.
  Never disable a security check to get a test or demo passing. Do not expose
  credentials, face embeddings, personal records, or raw frames in debug output.
- Use Alembic migrations for persistent schema changes. Check upgrade and
  downgrade behavior against a disposable PostgreSQL database with pgvector.
  Never run destructive tests or migrations against a user's live database.
- Keep support compatible with the Python floor in pyproject.toml (currently
  Python 3.10). Keep pyproject.toml and requirements.txt dependency declarations
  in sync using scripts/check_deps_sync.py.
- Recognition thresholds, cooldown policy, access policy, and data-retention
  behavior affect users. Do not silently change them as incidental cleanup.

## Validation and completion

- Read the current pyproject.toml, .pre-commit-config.yaml, and
  .github/workflows/ci.yml when choosing checks. They define the actual tooling;
  do not invent coverage thresholds or copy another project's gates.
- For Python changes, run relevant pytest tests and the applicable quality
  checks: ruff check --extend-select I ., ruff format --check ., and
  mypy . --ignore-missing-imports. Run other CI checks that the change affects,
  including dependency sync, security checks, migrations, and container checks.
- Use a disposable test database. Inspect tests/conftest.py before running
  database tests: fixtures create and drop tables. Use synthetic identities and
  embeddings; do not enroll real people or capture a camera feed for a routine
  test without authorization.
- Add focused regression coverage for behavioral fixes and meaningful new
  behavior. Documentation-only edits need link, ASCII, and diff checks; do not
  add artificial tests for prose or repeat unrelated expensive checks.
- Performance claims need a reproducible before/after measurement with the
  same workload and environment, plus evidence that behavior is preserved.
  Green functional tests alone do not prove a speedup.
- If a required check fails or cannot run, report exactly what failed or is
  unavailable. Do not weaken checks, fabricate results, or call the change
  validated. Resolve the issue or leave the change uncommitted with a clear
  explanation if the required validation is blocked.
