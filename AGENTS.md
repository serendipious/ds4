# DS4 Fork & Upstream Sync Rules

## Git Remotes & Push Policy
- **All local work and pushes MUST target the personal fork remote `fork`** (`https://github.com/serendipious/ds4.git`), never upstream `origin` (`https://github.com/antirez/ds4.git`, whose push URL is intentionally set to `DISABLED`).
- Default branch `main` tracks `fork/main`.

## Mandatory Upstream Reverse-Merge Before Every Push
Every time changes are pushed to `fork`:
1. Fetch upstream: `git fetch origin main:refs/remotes/origin/main`
2. Scan for new upstream commits: `git log --oneline HEAD..origin/main`
3. If `origin/main` has new commits, **reverse-merge `origin/main` into the current branch** (`git merge origin/main`), resolve any conflicts while preserving our M4 Max / Qwen4 / Dual-Tier optimizations, rebuild (`make`) and re-run affected tests (`make test` / kernel tests), and commit the merge.
4. Push to `fork` (e.g. `git push fork <branch>` or run `./tools/sync_and_push_fork.sh`).

## Coding Constraints
- Preserve upstream [AGENT.md](AGENT.md) rules: pure C + Objective-C Metal only (no C++), whole-model Metal graph inference, correctness before speed.
