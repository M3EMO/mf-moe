@AGENTS.md

# mf-moe

North-star: medir si un MoE de 80-100 M de parámetros con división, repetición y fusión de expertos
(MoE fractal) olvida menos que controles con los mismos parámetros al aprender tareas en fila. El
resultado entra al paper "MoE fractal y el router como sensor de duda". El sensor de duda es Vigía.

- Decisiones y tickets: mapa wayfinder en `~/Proyectos/vigia/.scratch/mf-moe-olvido/map.md`.
- Convenciones: @docs/claude/convenciones.md
- Gotchas (leer bajo demanda): `docs/claude/gotchas.md`.
- Research: vault global (`~/.claude/orchestration/vault/`, tag `vigia`), nunca en este repo.

## Instrumentos de investigación

La meta es investigar algo nuevo. Antes de diseñar un experimento o una sonda, buscá huecos con los dos instrumentos.

- Alien propone combinaciones nuevas y Lacuna comprueba si alguien ya las hizo.
- Lacuna es el MCP `lacuna-research`, un mapa de papers de ML. Empezá por `search_lacuna` y citá la URL canónica.
- Alien es `alien-space-of-science`, instalado en `~/.cache/alien-space`, con sus resultados en `resultados/`.
- Alien combina átomos de ideas y puntúa coherencia y no disponibilidad, sin LLM.
- Alien corre en CPU: un trabajo a la vez. Su paso opcional con LiteLLM gasta API y pide permiso.
- Antes de buscar, leé las notas previas del vault con `mmorch_recall` o en `vault/research/`.
- Un resultado leído solo en el resumen de Lacuna lleva confianza media en la nota.
- Checkpoints y resultados pesados van al Google Drive del usuario; en el repo, solo resúmenes.


<!-- BEGIN BEADS INTEGRATION v:1 profile:minimal hash:1105d646 -->
## Beads Issue Tracker

This project uses **bd (beads)** for issue tracking. Run `bd prime` to see full workflow context and commands.

### Quick Reference

```bash
bd ready              # Find available work
bd show <id>          # View issue details
bd update <id> --claim  # Claim work
bd close <id>         # Complete work
```

### Rules

- Use `bd` for ALL task tracking — do NOT use TodoWrite, TaskCreate, or markdown TODO lists
- Run `bd prime` for detailed command reference and session close protocol
- Use `bd remember` for persistent knowledge — do NOT use MEMORY.md files

**Architecture in one line:** issues live in a local Dolt DB; sync uses `refs/dolt/data` on your git remote; `.beads/issues.jsonl` is a passive export. See https://github.com/gastownhall/beads/blob/main/docs/core-concepts/sync-concepts.md for details and anti-patterns.

## Agent Context Profiles

The managed Beads block is task-tracking guidance, not permission to override repository, user, or orchestrator instructions.

- **Conservative (default)**: Use `bd` for task tracking. Do not run git commits, git pushes, or Dolt remote sync unless explicitly asked. At handoff, report changed files, validation, and suggested next commands.
- **Minimal**: Keep tool instruction files as pointers to `bd prime`; use the same conservative git policy unless active instructions say otherwise.
- **Team-maintainer**: Only when the repository explicitly opts in, agents may close beads, run quality gates, commit, and push as part of session close. A current "do not commit" or "do not push" instruction still wins.

## Session Completion

This protocol applies when ending a Beads implementation workflow. It is subordinate to explicit user, repository, and orchestrator instructions.

1. **File issues for remaining work** - Create beads for anything that needs follow-up
2. **Run quality gates** (if code changed) - Tests, linters, builds
3. **Update issue status** - Close finished work, update in-progress items
4. **Handle git/sync by active profile**:
   ```bash
   # Conservative/minimal/default: report status and proposed commands; wait for approval.
   git status

   # Team-maintainer opt-in only, unless current instructions forbid it:
   git pull --rebase
   git push
   git status
   ```
5. **Hand off** - Summarize changes, validation, issue status, and any blocked sync/commit/push step

**Critical rules:**
- Explicit user or orchestrator instructions override this Beads block.
- Do not commit or push without clear authority from the active profile or the current user request.
- If a required sync or push is blocked, stop and report the exact command and error.
<!-- END BEADS INTEGRATION -->
