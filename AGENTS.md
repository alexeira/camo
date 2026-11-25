# Reglas para agentes

`AGENTS.md` guarda solo lo que una herramienta no puede verificar. Cuando una convención pase a ser regla de lint, se borra de aquí. La prevención de un error repetido vive en una regla de lint ejecutable en `lint/rules/`, nunca solo en `AGENTS.md` ni en la memoria del agente.

## Registro de errores (`docs/agents/errors/`)

Un error es cualquier cosa que el usuario tuvo que corregirte: una prueba rota, una suposición falsa, una regla incumplida o un hallazgo de revisión.

1. Antes de crear uno nuevo, busca si ya existe uno parecido:
   ```sh
   grep -ril "<palabra>" docs/agents/errors/
   ```
2. Si existe: suma `1` a `veces`, agrega la fecha (`AAAA-MM-DD`) a `fechas` y, si aporta, una línea de contexto al final.
3. Si no existe: copia `docs/agents/errors/_template.md` a `docs/agents/errors/<capa>-<slug>.md` y complétalo.

## Reglas derivadas

- Cuando `veces` llegue a `2` o más, `regla` deja de estar en `pendiente` y requiere una decisión: la ruta de la regla de lint que lo bloquea (por ejemplo, `lint/rules/<nombre>.yml`) o `"descartada: <motivo>"`.
- No crees reglas de lint de antemano: las reglas nacen de errores reales.
- El hook `pre-commit` (`.githooks/pre-commit`) ejecuta `scripts/agent-check.sh`, que valida los registros de `docs/agents/errors/` y luego corre `scripts/lint.sh`.
