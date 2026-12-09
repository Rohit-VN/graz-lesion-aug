# ASSUMPTIONS.md — automatic decisions and assumptions (Claude Code appends; newest last)

| Time | Assumption / decision | Why | Alternative rejected |
|---|---|---|---|
| (pre-launch) | Laptop stays plugged in and online for ~36 h; Ubuntu window stays open | required for autopilot + sync | Google Drive persistence (needs interactive mount) |
| (pre-launch) | Windows sleep restored to 30 min (AC) / hibernate 60 min after the run | original values unknown | leaving sleep disabled |
| (pre-launch) | No human reader study; plausibility via C2ST + B12 judge only | zero-human-step requirement | self/peer Turing test |
| 2026-12-09T13:43:25+04:00 | Iteration (pid 4183) found an orphaned concurrent claude iteration (pid 3360, started 13:29 from an earlier autopilot launch) already doing F0 (data job on the existing L4 `gpu` VM, regex fix, tests). It deferred without touching VMs/code (except a bash-executable fix in push_code.sh) and added scripts/other_iteration_alive.sh + prompt step 0 so loop iterations wait while a foreign iteration is alive. Data job runs on the L4 `gpu` VM (12 vCPU, 236 GB) instead of a separate CPU `data` VM | avoids two agents clobbering repo/VM state; the L4 VM was already up and its 12 cores convert far faster than a 2-core CPU VM | killing the orphan (would lose its in-flight work); a second CPU data VM (slower, and a duplicate download) |
