# Fixture corpus

Thirty-six hand-written log lines across two source formats, with one labelled attack run. Every
expected value in `expected/corpus_facts.json` was worked out by hand: when a test disagrees with
it, the code is wrong until proven otherwise, and the fix goes in the code, not in the facts.

The whole test suite runs against this and nothing else. No real corpus is ever downloaded to a
development machine, so the suite has to pass with no data present.

## What is in it

`corpus/auth.log` — 24 lines. Four benign accounts logging in, running sudo, and logging out across
a morning, interleaved so that sessions overlap rather than running one at a time.

`corpus/process.log` — 12 lines of process execution over the same window, sharing hosts and users
with the auth log. Two sources that share entities are what makes cross-source retrieval testable.

`corpus/labels.csv` — labels by file and line number, which is how the primary corpus labels its
own data. Labels are deliberately kept out of the log files: a retriever that can see a label
column is not being measured on retrieval.

## The attack run

One run, `r1`, nine events, four ATT&CK steps in order:

| Step | Events | What it looks like |
|---|---|---|
| `T1110.001` | 2 | Failed logins for `admin` and `root` from `203.0.113.44` |
| `T1078` | 3 | Successful login as `svc_backup`, then sudo to root |
| `T1021.004` | 2 | `svc_backup` moves on to `fileserver.intranet` |
| `T1048` | 2 | A large outbound transfer back to the attacker address |

The attack lines sit at the end of `auth.log` rather than in timestamp order. That is deliberate:
a loader that sorts by file position instead of by timestamp will produce a chain in the wrong
order, and the ordering test is what catches it.

`203.0.113.44` is in the TEST-NET-3 documentation range, so the fixture never names a real host.

## Deliberate traps

- The attacker's second hop (`auth.log` line 23) comes from an **internal** address, `10.1.0.9`,
  not from the attacker address. An arm that finds the chain by matching one address finds five of
  the nine events, and the shortcut check is supposed to notice.
- `dave` runs `sudo -i` at 10:05, which is the same command the compromised account runs at 09:48.
  A single-field classifier keying on the command therefore cannot separate them, which is the
  point: that field is contaminated and the check should say so.
- The four attack steps span eleven minutes inside a three-hour window, so ranking by time
  proximity alone recovers most of the run. That is the time-proximity shortcut the protocol makes
  every class report with and without.
