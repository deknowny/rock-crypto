# Security policy

`rock` has **not been audited**. Do not use it in production or to protect
money or keys of value until an external audit is complete.

## Reporting a vulnerability

Please report suspected vulnerabilities privately — **do not open a public
issue or pull request**:

- use GitHub's private vulnerability reporting on this repository
  (Security → Advisories → Report a vulnerability), or
- contact the repository owner through GitHub.

Include the affected module and commit, a description of the impact, and a
reproducer if you have one (test vector, input, target triple, CPU features,
build mode: default / `--no-default-features` / `--features portable`).

We aim to acknowledge reports within 3 working days and to agree on a
disclosure timeline with the reporter.

## Scope

In scope: incorrect results, missing input validation, secret-dependent
timing or memory access (constant-time violations), missing zeroization of
key material, memory-safety issues in `unsafe`/assembly boundaries, and
divergences from `ring` on equivalent inputs.

Timing results from shared CI runners are noisy; please include measurements
from idle hardware when reporting a constant-time issue.
