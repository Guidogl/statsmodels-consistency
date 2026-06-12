# statsmodels-consistency

[![skills.sh](https://skills.sh/b/guidogl/statsmodels-consistency)](https://skills.sh/guidogl/statsmodels-consistency)
[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](./LICENSE.txt)
[![Agent Skills Spec](https://img.shields.io/badge/Agent%20Skills-Specification-blue)](https://agentskills.io)
[![statsmodels](https://img.shields.io/badge/statsmodels-0.14%2B-4051b5)](https://www.statsmodels.org)

An agent skill that makes generated statsmodels code consistent: one canonical, modern idiom set
instead of a mix of legacy and current APIs.

## What it does

statsmodels is stable, but generated code mixes the formula and array APIs, forgets that the array API adds no intercept (`add_constant`), and imports from removed module paths. This skill pins the canonical model→fit→results workflow, the modern import paths, and the prediction and robust-covariance idioms that keep estimates honest.

## Install

**skills.sh**

```bash
npx skills add guidogl/statsmodels-consistency
```

**Claude Code plugin marketplace**

```
/plugin marketplace add guidogl/statsmodels-consistency
```

## Contents

- `SKILL.md` — the skill instructions: canonical idioms, pitfalls, version notes, workflow.
- `references/statsmodels-patterns.md` — deep reference: legacy→modern migration map and
  expanded per-topic patterns, gotchas, and code examples.

## License

Apache-2.0 — see [`LICENSE.txt`](./LICENSE.txt).
