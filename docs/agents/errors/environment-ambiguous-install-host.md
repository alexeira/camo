---
capa: entorno
veces: 1
fechas: [2026-11-24]
agente: antigravity
regla: pendiente
---

# Asumir equipo remoto al instalar dependencias por frase ambigua

**Qué pasó:** ante "Instala nomas lo necesario", se empezó a instalar el SDK/NDK de Android en el equipo remoto cuando el usuario quería instalarlo en el Mac local.

**Causa:** se habían ofrecido dos opciones con distintos hosts (el equipo remoto y el Mac local) y la instrucción breve no especificaba el equipo; en vez de preguntar o confirmar el destino, el agente asumió su propia opción recomendada.

**Corrección:** registrar la corrección, dejar el equipo remoto intacto informando lo instalado allá, instalar el toolchain mínimo en el Mac local y confirmar explícitamente el equipo destino cuando haya más de un host en juego.
