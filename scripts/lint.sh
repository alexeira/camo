#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

status=0

ast_grep_bin=""
if command -v ast-grep >/dev/null 2>&1; then
  ast_grep_bin="ast-grep"
elif command -v sg >/dev/null 2>&1 && sg --version 2>/dev/null | grep -qi "ast-grep"; then
  ast_grep_bin="sg"
fi

shopt -s nullglob
rule_files=("$ROOT"/lint/rules/*.yml "$ROOT"/lint/rules/*.yaml)
shopt -u nullglob

if [[ -n "$ast_grep_bin" ]]; then
  echo "lint: ejecutando $ast_grep_bin scan..."
  if ! "$ast_grep_bin" scan; then
    status=1
  fi
else
  if (( ${#rule_files[@]} > 0 )); then
    echo "ERROR: hay ${#rule_files[@]} regla(s) en lint/rules/ pero ast-grep no está instalado (instala con: brew install ast-grep)." >&2
    status=1
  else
    echo "WARN: ast-grep no está instalado; sin reglas en lint/rules todavía (instala con: brew install ast-grep)." >&2
  fi
fi

go_server_dir=""
if [[ -f "$ROOT/server/go.mod" ]]; then
  go_server_dir="$ROOT/server"
elif [[ -f "$ROOT/go.mod" ]]; then
  go_server_dir="$ROOT"
fi

if [[ -n "$go_server_dir" ]]; then
  echo "lint: ejecutando go vet en $go_server_dir..."
  if ! (cd "$go_server_dir" && go vet ./...); then
    status=1
  fi

  if command -v golangci-lint >/dev/null 2>&1; then
    echo "lint: ejecutando golangci-lint en $go_server_dir..."
    if ! (cd "$go_server_dir" && golangci-lint run ./...); then
      status=1
    fi
  else
    echo "ERROR: golangci-lint no está instalado (instala con: brew install golangci-lint)." >&2
    status=1
  fi
else
  echo "INFO: aún no existe módulo Go del servidor (server/go.mod); omitiendo go vet y golangci-lint." >&2
  if ! command -v golangci-lint >/dev/null 2>&1; then
    echo "WARN: golangci-lint no está instalado (instala con: brew install golangci-lint)." >&2
  fi
fi

exit "$status"
