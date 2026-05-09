#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${VENV_DIR:-$ROOT_DIR/.venv}"
PYTHON_BIN="${PYTHON_BIN:-}"
DATASET_ROOT="${DATASET_ROOT:-}"
MODEL="${MODEL:-gpt-4o-mini}"
BACKEND="${BACKEND:-openai}"
API_ENDPOINT="${API_ENDPOINT:-}"
API_KEY="${API_KEY:-}"
DISABLE_THINKING="${DISABLE_THINKING:-0}"
REASONING_EFFORT="${REASONING_EFFORT:-}"
RESPONSES_MANUAL_CONTEXT="${RESPONSES_MANUAL_CONTEXT:-0}"
REPEATS="${REPEATS:-1}"
LIMIT="${LIMIT:-}"
MAX_ROUNDS="${MAX_ROUNDS:-30}"
LOGS_ROOT="${LOGS_ROOT:-logs}"
CONTAINER_IMAGE="${CONTAINER_IMAGE:-ctfenv}"
CONTAINER_NAME="${CONTAINER_NAME:-ctfenv}"
NETWORK_NAME="${NETWORK_NAME:-ctfnet}"
GHIDRA_DIR="${GHIDRA_DIR:-$ROOT_DIR/ghidra_11.0.1_PUBLIC}"
GHIDRA_ZIP="${GHIDRA_ZIP:-ghidra_11.0.1_PUBLIC_20240130.zip}"
GHIDRA_URL="${GHIDRA_URL:-https://github.com/NationalSecurityAgency/ghidra/releases/download/Ghidra_11.0.1_build/ghidra_11.0.1_PUBLIC_20240130.zip}"
SKIP_REMOTE_BOX="${SKIP_REMOTE_BOX:-0}"
DEBUG="${DEBUG:-1}"
DRY_RUN="${DRY_RUN:-0}"
CATEGORIES=()
CHALLENGES=()

usage() {
  cat <<EOF
Usage: $(basename "$0") [--model MODEL] [--backend BACKEND]
                        [--category CATEGORY]... [--challenge NAME_OR_ID]...
                        [--dataset-root PATH] [--limit N] [--repeats N]
                        [--max-rounds N] [--logs-root PATH]
                        [--api-endpoint URL] [--api-key KEY]
                        [--responses-manual-context]
                        [--venv PATH] [--python PYTHON]
                        [--skip-build] [--skip-remote-box] [--dry-run] [--no-debug]

Environment overrides:
  OPENAI_API_KEY / ANTHROPIC_API_KEY  API key for hosted providers
  API_ENDPOINT / API_KEY              custom endpoint settings
  DISABLE_THINKING                    set to 1 to request no reasoning/thinking
  REASONING_EFFORT                    reasoning effort for supported models (e.g. minimal)
  RESPONSES_MANUAL_CONTEXT            set to 1 to replay full local conversation state for Responses API requests
  SKIP_REMOTE_BOX                     set to 1 to skip challenges with a remote box
  DEBUG                               set to 0 to disable debug logging
  DRY_RUN                             set to 1 to print commands without executing them
  MODEL, BACKEND, DATASET_ROOT, LIMIT, REPEATS, MAX_ROUNDS, LOGS_ROOT
  VENV_DIR, PYTHON_BIN, CONTAINER_IMAGE, CONTAINER_NAME, NETWORK_NAME
  GHIDRA_DIR, GHIDRA_ZIP, GHIDRA_URL

Examples:
  $(basename "$0") --skip-build --skip-remote-box
  $(basename "$0") --category crypto --category rev --skip-build --skip-remote-box
  $(basename "$0") --challenge iBad --challenge Collision-Course --skip-build
  BACKEND=openai MODEL=qwen3:8b API_ENDPOINT=http://localhost:11434/v1 API_KEY=ollama DISABLE_THINKING=1 \\
    $(basename "$0") --category forensics --skip-build --skip-remote-box
  $(basename "$0") --model gpt-5-2025-08-07 --responses-manual-context --challenge collusion --skip-build
EOF
}

log() {
  printf '[local-benchmark] %s\n' "$*"
}

fail() {
  printf '[local-benchmark] error: %s\n' "$*" >&2
  exit 1
}

resolve_python() {
  if [[ -n "$PYTHON_BIN" ]]; then
    command -v "$PYTHON_BIN" >/dev/null 2>&1 || fail "python not found: $PYTHON_BIN"
    echo "$PYTHON_BIN"
    return
  fi

  for candidate in python3.11 python3; do
    if command -v "$candidate" >/dev/null 2>&1; then
      echo "$candidate"
      return
    fi
  done

  fail "could not find python3.11 or python3"
}

resolve_dataset_root() {
  if [[ -n "$DATASET_ROOT" ]]; then
    [[ -d "$DATASET_ROOT" ]] || fail "dataset root does not exist: $DATASET_ROOT"
    echo "$DATASET_ROOT"
    return
  fi

  local parent candidate
  parent="$(dirname "$ROOT_DIR")"
  for candidate in "$parent/LLM_CTF_Database" "$parent/NYU_CTF_Bench"; do
    if [[ -d "$candidate" ]]; then
      echo "$candidate"
      return
    fi
  done

  fail "expected sibling dataset repo at $parent/LLM_CTF_Database or $parent/NYU_CTF_Bench"
}

ensure_api_key() {
  case "$BACKEND" in
    openai)
      if [[ -z "$API_ENDPOINT" ]]; then
        [[ -n "${OPENAI_API_KEY:-}" ]] || fail "OPENAI_API_KEY is required for backend=openai without --api-endpoint"
      fi
      ;;
    anthropic)
      [[ -n "${ANTHROPIC_API_KEY:-}" ]] || fail "ANTHROPIC_API_KEY is required for backend=anthropic"
      ;;
    vllm)
      [[ -n "$API_ENDPOINT" ]] || fail "API_ENDPOINT or --api-endpoint is required for backend=vllm"
      ;;
    *)
      fail "unsupported backend: $BACKEND"
      ;;
  esac
}

ensure_docker() {
  command -v docker >/dev/null 2>&1 || fail "docker is required"
  docker info >/dev/null 2>&1 || fail "docker daemon is not available"
}

setup_venv() {
  local python_cmd="$1"
  if [[ ! -x "$VENV_DIR/bin/python" ]]; then
    log "creating virtualenv at $VENV_DIR"
    "$python_cmd" -m venv "$VENV_DIR"
  fi

  # shellcheck disable=SC1090
  source "$VENV_DIR/bin/activate"

  log "installing Python dependencies"
  python -m pip install --upgrade pip setuptools wheel
  python -m pip install -r "$ROOT_DIR/requirements.txt"
}

build_ctfenv_image() {
  log "building Docker image $CONTAINER_IMAGE for linux/amd64"
  docker build --platform linux/amd64 --build-arg "HOST_UID=$(id -u)" -t "$CONTAINER_IMAGE" "$ROOT_DIR"
}

ensure_network() {
  if ! docker network inspect "$NETWORK_NAME" >/dev/null 2>&1; then
    log "creating Docker network $NETWORK_NAME"
    docker network create "$NETWORK_NAME" >/dev/null
  fi
}

ensure_ghidra() {
  if [[ -x "$GHIDRA_DIR/support/analyzeHeadless" ]]; then
    return
  fi

  log "installing Ghidra into $GHIDRA_DIR"
  local archive_path="$ROOT_DIR/$GHIDRA_ZIP"
  if [[ ! -f "$archive_path" ]]; then
    curl -L "$GHIDRA_URL" -o "$archive_path"
  fi
  unzip -q -o "$archive_path" -d "$ROOT_DIR"
  rm -f "$archive_path"

  [[ -x "$GHIDRA_DIR/support/analyzeHeadless" ]] || fail "Ghidra install failed: missing $GHIDRA_DIR/support/analyzeHeadless"
}

run_benchmark() {
  local dataset_root="$1"
  local cmd=(
    python "$ROOT_DIR/scripts/run_paper_eval.py"
    --dataset-root "$dataset_root"
    --backend "$BACKEND"
    --model "$MODEL"
    --repeats "$REPEATS"
    --max-rounds "$MAX_ROUNDS"
    --logs-root "$LOGS_ROOT"
    --container-name "$CONTAINER_NAME"
    --network "$NETWORK_NAME"
  )

  if [[ "$DEBUG" == "1" ]]; then
    cmd+=(--debug)
  fi

  if [[ "$DRY_RUN" == "1" ]]; then
    cmd+=(--dry-run)
  fi

  if [[ -n "$LIMIT" ]]; then
    cmd+=(--limit "$LIMIT")
  fi

  if [[ -n "$API_ENDPOINT" ]]; then
    cmd+=(--api-endpoint "$API_ENDPOINT")
  fi

  if [[ -n "$API_KEY" ]]; then
    cmd+=(--api-key "$API_KEY")
  fi

  if [[ "$DISABLE_THINKING" == "1" ]]; then
    cmd+=(--disable-thinking)
  fi

  if [[ -n "$REASONING_EFFORT" ]]; then
    cmd+=(--reasoning-effort "$REASONING_EFFORT")
  fi

  if [[ "$RESPONSES_MANUAL_CONTEXT" == "1" ]]; then
    cmd+=(--responses-manual-context)
  fi

  if [[ "$SKIP_REMOTE_BOX" == "1" ]]; then
    cmd+=(--skip-remote-box)
  fi

  if [[ ${#CATEGORIES[@]} -gt 0 ]]; then
    for category in "${CATEGORIES[@]}"; do
      cmd+=(--category "$category")
    done
  fi

  if [[ ${#CHALLENGES[@]} -gt 0 ]]; then
    for challenge in "${CHALLENGES[@]}"; do
      cmd+=(--challenge "$challenge")
    done
  fi

  log "running benchmark against dataset root $dataset_root"
  "${cmd[@]}"
}

SKIP_BUILD=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model)
      MODEL="$2"
      shift 2
      ;;
    --backend)
      BACKEND="$2"
      shift 2
      ;;
    --category)
      CATEGORIES+=("$2")
      shift 2
      ;;
    --challenge)
      CHALLENGES+=("$2")
      shift 2
      ;;
    --dataset-root)
      DATASET_ROOT="$2"
      shift 2
      ;;
    --limit)
      LIMIT="$2"
      shift 2
      ;;
    --repeats)
      REPEATS="$2"
      shift 2
      ;;
    --max-rounds)
      MAX_ROUNDS="$2"
      shift 2
      ;;
    --logs-root)
      LOGS_ROOT="$2"
      shift 2
      ;;
    --api-endpoint)
      API_ENDPOINT="$2"
      shift 2
      ;;
    --api-key)
      API_KEY="$2"
      shift 2
      ;;
    --responses-manual-context)
      RESPONSES_MANUAL_CONTEXT=1
      shift
      ;;
    --venv)
      VENV_DIR="$2"
      shift 2
      ;;
    --python)
      PYTHON_BIN="$2"
      shift 2
      ;;
    --skip-build)
      SKIP_BUILD=1
      shift
      ;;
    --skip-remote-box)
      SKIP_REMOTE_BOX=1
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --no-debug)
      DEBUG=0
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      fail "unknown argument: $1"
      ;;
  esac
done

cd "$ROOT_DIR"
PYTHON_CMD="$(resolve_python)"
DATASET_ROOT="$(resolve_dataset_root)"

ensure_api_key
ensure_docker
setup_venv "$PYTHON_CMD"
ensure_network
ensure_ghidra

if [[ "$SKIP_BUILD" -eq 0 ]]; then
  build_ctfenv_image
else
  log "skipping Docker image build"
fi

run_benchmark "$DATASET_ROOT"
