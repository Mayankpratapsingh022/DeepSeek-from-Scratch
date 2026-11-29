# uv-activate.sh — adds `uv activate` / `uv deactivate` to bash.
#
# Usage: add to ~/.bashrc (direnv hook must already be set up for --auto):
#   source /path/to/DeepSeek-from-Scratch/scripts/uv-activate.sh
#
#   uv activate [--auto]   create .venv if missing (uv sync / uv venv), write a
#                          managed block to the project .envrc and `direnv allow`
#                          it, so the venv activates on cd (default)
#   uv activate --once     activate in the current shell only
#   uv deactivate          deactivate the current shell
#   uv deactivate --auto   remove the managed .envrc block, then deactivate
#
# All other `uv ...` commands pass through to the real uv binary.

# uv activate [--auto (default) | --once], uv deactivate [--auto]
#   --auto: write managed block to project .envrc + direnv allow (auto on cd)
#   --once: activate current shell only
_uv_find_up() {  # $1 = path test relative to dir
  local d="$PWD"
  while [ "$d" != "/" ]; do
    [ -e "$d/$1" ] && { echo "$d"; return 0; }
    d="$(dirname "$d")"
  done
  return 1
}
_uv_find_root() {  # nearest dir with .venv, pyproject.toml or .git
  local d="$PWD"
  while [ "$d" != "/" ]; do
    if [ -f "$d/.venv/bin/activate" ] || [ -f "$d/pyproject.toml" ] || [ -e "$d/.git" ]; then
      echo "$d"; return 0
    fi
    d="$(dirname "$d")"
  done
  return 1
}
_UV_ENVRC_BEGIN="# >>> uv activate >>>"
_UV_ENVRC_END="# <<< uv activate <<<"
_uv_envrc_strip() {  # remove managed block from $1
  [ -f "$1" ] || return 0
  sed -i "/^$_UV_ENVRC_BEGIN\$/,/^$_UV_ENVRC_END\$/d" "$1"
}
uv() {
  case "$1" in
    activate)
      local mode=auto root
      case "${2:-}" in
        ""|--auto) mode=auto ;;
        --once) mode=once ;;
        *) echo "usage: uv activate [--auto|--once]" >&2; return 2 ;;
      esac
      root="$(_uv_find_root || echo "$PWD")"
      if [ ! -f "$root/.venv/bin/activate" ]; then
        if [ -f "$root/pyproject.toml" ]; then
          echo "uv activate: no .venv, running 'uv sync' in $root" >&2
          (cd "$root" && command uv sync) || return 1
        else
          echo "uv activate: no .venv, running 'uv venv' in $root" >&2
          (cd "$root" && command uv venv) || return 1
        fi
      fi
      if [ "$mode" = auto ]; then
        if ! command -v direnv >/dev/null 2>&1; then
          echo "uv activate: direnv not found, falling back to --once" >&2
          mode=once
        else
          _uv_envrc_strip "$root/.envrc"
          cat >> "$root/.envrc" <<ENVRC
$_UV_ENVRC_BEGIN
[ -d .venv ] || { if [ -f pyproject.toml ]; then uv sync; else uv venv; fi; }
export VIRTUAL_ENV="\$PWD/.venv"
PATH_add "\$VIRTUAL_ENV/bin"
unset PYTHONHOME
$_UV_ENVRC_END
ENVRC
          (cd "$root" && direnv allow .) || return 1
          echo "uv activate: auto via $root/.envrc" >&2
          # load now without waiting for next prompt
          eval "$(cd "$root" && direnv export bash 2>/dev/null)"
          return 0
        fi
      fi
      . "$root/.venv/bin/activate"
      ;;
    deactivate)
      case "${2:-}" in
        --auto)
          local root
          if root="$(_uv_find_up .envrc)"; then
            _uv_envrc_strip "$root/.envrc"
            [ -s "$root/.envrc" ] && (cd "$root" && direnv allow .) || rm -f "$root/.envrc"
            echo "uv deactivate: removed auto block from $root/.envrc" >&2
          fi
          ;;
        "") ;;
        *) echo "usage: uv deactivate [--auto]" >&2; return 2 ;;
      esac
      if type deactivate >/dev/null 2>&1; then deactivate; fi
      ;;
    *) command uv "$@" ;;
  esac
}
