#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ERROR_DIR="$ROOT/docs/agents/errors"

trim() {
  local s="$1"
  s="${s#"${s%%[![:space:]]*}"}"
  s="${s%"${s##*[![:space:]]}"}"
  printf '%s' "$s"
}

strip_quotes() {
  local s
  s="$(trim "$1")"
  if [[ ${#s} -ge 2 ]]; then
    local first="${s:0:1}"
    local last="${s:${#s}-1:1}"
    if [[ "$first" == '"' && "$last" == '"' ]] || [[ "$first" == "'" && "$last" == "'" ]]; then
      s="${s:1:${#s}-2}"
    fi
  fi
  printf '%s' "$s"
}

extract_frontmatter() {
  awk '
    { sub(/\r$/, "") }
    NR == 1 {
      if ($0 ~ /^---[[:space:]]*$/) {
        in_fm = 1
        next
      }
      exit 2
    }
    in_fm && $0 ~ /^---[[:space:]]*$/ {
      closed = 1
      exit 0
    }
    in_fm { print }
    END {
      if (NR == 0) exit 2
      if (in_fm && !closed) exit 3
    }
  ' "$1"
}

get_field() {
  local fm="$1"
  local key="$2"
  printf '%s\n' "$fm" | awk -v k="$key" '
    BEGIN { found = 0; collecting = 0; val = "" }
    {
      if (collecting) {
        if ($0 ~ /^[[:space:]]*-[[:space:]]*/) {
          item = $0
          sub(/^[[:space:]]*-[[:space:]]*/, "", item)
          val = (val == "" ? item : val ", " item)
          next
        } else if ($0 ~ /^[[:space:]]*$/) {
          next
        } else {
          collecting = 0
        }
      }
      if ($0 ~ ("^" k ":[[:space:]]*")) {
        found = 1
        line = $0
        sub("^" k ":[[:space:]]*", "", line)
        if (line == "") {
          collecting = 1
        } else {
          val = line
        }
      }
    }
    END {
      if (found) print val
    }
  '
}

validate_error_file() {
  local file="$1"
  local rel="${file#"$ROOT/"}"
  local fm
  local rc=0

  fm="$(extract_frontmatter "$file")" || rc=$?
  if [[ $rc -ne 0 ]]; then
    echo "ERROR [$rel]: falta bloque frontmatter YAML válido delimitado por ---" >&2
    return 1
  fi

  local capa veces fechas agente regla
  capa="$(strip_quotes "$(get_field "$fm" "capa")")"
  veces="$(strip_quotes "$(get_field "$fm" "veces")")"
  fechas="$(strip_quotes "$(get_field "$fm" "fechas")")"
  agente="$(strip_quotes "$(get_field "$fm" "agente")")"
  regla="$(strip_quotes "$(get_field "$fm" "regla")")"

  local file_failed=0
  local field_name field_val
  for field_name in capa veces fechas agente regla; do
    eval "field_val=\${$field_name}"
    if [[ -z "$field_val" ]]; then
      echo "ERROR [$rel]: falta el campo obligatorio '$field_name' o está vacío" >&2
      file_failed=1
    fi
  done

  if [[ -n "$veces" ]] && ! [[ "$veces" =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR [$rel]: 'veces' debe ser un entero positivo (actual: '$veces')" >&2
    file_failed=1
  fi

  if [[ -n "$fechas" ]] && ! [[ "$fechas" =~ [0-9]{4}-[0-9]{2}-[0-9]{2} ]]; then
    echo "ERROR [$rel]: 'fechas' debe incluir al menos una fecha AAAA-MM-DD (actual: '$fechas')" >&2
    file_failed=1
  fi

  if [[ -n "$regla" ]]; then
    local regla_lower
    regla_lower="$(printf '%s' "$regla" | tr '[:upper:]' '[:lower:]')"
    if [[ "$regla_lower" == "pendiente" ]]; then
      if [[ "$veces" =~ ^[1-9][0-9]*$ ]] && (( veces >= 2 )); then
        echo "ERROR [$rel]: veces=$veces y regla sigue en 'pendiente'; define una regla en lint/rules/ o 'descartada: <motivo>'" >&2
        file_failed=1
      fi
    elif [[ "$regla_lower" == descartada:* ]]; then
      local reason
      reason="$(trim "${regla#*:}")"
      if [[ -z "$reason" ]]; then
        echo "ERROR [$rel]: 'regla: descartada:' requiere un motivo" >&2
        file_failed=1
      fi
    else
      local rule_path="$regla"
      if [[ "$rule_path" != /* ]]; then
        rule_path="$ROOT/$rule_path"
      fi
      if [[ ! -f "$rule_path" ]]; then
        echo "ERROR [$rel]: 'regla' apunta a un archivo que no existe: $regla" >&2
        file_failed=1
      fi
    fi
  fi

  return $file_failed
}

if [[ ! -d "$ERROR_DIR" ]]; then
  echo "ERROR: no existe el directorio $ERROR_DIR" >&2
  exit 1
fi

shopt -s nullglob
error_files=("$ERROR_DIR"/*.md)
shopt -u nullglob

failures=0
checked=0
for file in "${error_files[@]}"; do
  base="$(basename "$file")"
  if [[ "$base" == _* ]]; then
    continue
  fi
  checked=$((checked + 1))
  if ! validate_error_file "$file"; then
    failures=$((failures + 1))
  fi
done

if (( failures > 0 )); then
  echo "agent-check: falló con $failures archivo(s) inválido(s) en docs/agents/errors/." >&2
  exit 1
fi

echo "agent-check: $checked archivo(s) de error validado(s)."
exec "$ROOT/scripts/lint.sh"
