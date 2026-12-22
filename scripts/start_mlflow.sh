#!/usr/bin/env bash
# Launch or manage the external MLflow Tracking & Model Registry server outside Docker.
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MLFLOW_VENV="${MLFLOW_VENV:-${PROJECT_ROOT}/.venv-mlflow}"
MLFLOW_DATA_DIR="${MLFLOW_DATA_DIR:-${PROJECT_ROOT}/.mlflow_store}"
MLFLOW_ARTIFACTS_DIR="${MLFLOW_ARTIFACTS_DESTINATION:-${MLFLOW_DATA_DIR}/artifacts}"
MLFLOW_DB_PATH="${MLFLOW_DATA_DIR}/mlflow.db"
MLFLOW_HOST="${MLFLOW_HOST:-0.0.0.0}"
MLFLOW_PORT="${MLFLOW_PORT:-5001}"
MLFLOW_WORKERS="${MLFLOW_WORKERS:-1}"
MLFLOW_ALLOWED_HOSTS="${MLFLOW_ALLOWED_HOSTS:-localhost:*,127.0.0.1:*,host.docker.internal:*,0.0.0.0:*}"
PID_FILE="${MLFLOW_DATA_DIR}/mlflow.pid"
LOG_FILE="${MLFLOW_DATA_DIR}/mlflow.log"

if [[ -f "${PROJECT_ROOT}/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "${PROJECT_ROOT}/.env"
  set +a
fi

BACKEND_URI="${MLFLOW_BACKEND_STORE_URI:-sqlite:///${MLFLOW_DB_PATH}}"

ensure_mlflow_venv() {
  if [[ -x "${MLFLOW_VENV}/bin/mlflow" ]]; then
    return 0
  fi

  echo "[mlflow] Bootstrapping isolated virtualenv at ${MLFLOW_VENV}..."
  if command -v uv >/dev/null 2>&1 || [[ -x "${HOME}/.local/bin/uv" ]]; then
    UV_BIN="$(command -v uv || echo "${HOME}/.local/bin/uv")"
    "${UV_BIN}" venv "${MLFLOW_VENV}" --python python3
    "${UV_BIN}" pip install --python "${MLFLOW_VENV}/bin/python" \
      "mlflow>=3.0,<4.0" "sqlalchemy>=1.4.54,<2.1" "psycopg2-binary>=2.9.10,<3.0" "scikit-learn>=1.6.0,<1.8"
  else
    python3 -m venv "${MLFLOW_VENV}"
    "${MLFLOW_VENV}/bin/python" -m pip install --upgrade pip
    "${MLFLOW_VENV}/bin/python" -m pip install \
      "mlflow>=3.0,<4.0" "sqlalchemy>=1.4.54,<2.1" "psycopg2-binary>=2.9.10,<3.0" "scikit-learn>=1.6.0,<1.8"
  fi
}

is_running() {
  if [[ -f "${PID_FILE}" ]]; then
    local pid
    pid="$(cat "${PID_FILE}")"
    if [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null; then
      return 0
    fi
  fi
  return 1
}

stop_existing() {
  if [[ -f "${PID_FILE}" ]]; then
    local pid
    pid="$(cat "${PID_FILE}")"
    if [[ -n "${pid}" ]]; then
      pkill -TERM -P "${pid}" 2>/dev/null || true
      kill -TERM "${pid}" 2>/dev/null || true
    fi
    rm -f "${PID_FILE}"
  fi
  if command -v lsof >/dev/null 2>&1; then
    local port_pids
    port_pids="$(lsof -tiTCP:"${MLFLOW_PORT}" -sTCP:LISTEN 2>/dev/null || true)"
    if [[ -n "${port_pids}" ]]; then
      echo "${port_pids}" | xargs kill -TERM 2>/dev/null || true
      sleep 1
      port_pids="$(lsof -tiTCP:"${MLFLOW_PORT}" -sTCP:LISTEN 2>/dev/null || true)"
      if [[ -n "${port_pids}" ]]; then
        echo "${port_pids}" | xargs kill -KILL 2>/dev/null || true
      fi
    fi
  fi
}

wait_for_health() {
  local retries=30
  local url="http://127.0.0.1:${MLFLOW_PORT}/health"
  for ((i = 1; i <= retries; i++)); do
    if curl -fsS "${url}" >/dev/null 2>&1; then
      echo "[mlflow] Healthy at http://localhost:${MLFLOW_PORT}"
      return 0
    fi
    sleep 1
  done
  echo "[mlflow] Server did not pass healthcheck within ${retries}s. Check ${LOG_FILE}." >&2
  return 1
}

CMD="${1:-foreground}"

case "${CMD}" in
  setup)
    mkdir -p "${MLFLOW_DATA_DIR}" "${MLFLOW_ARTIFACTS_DIR}"
    ensure_mlflow_venv
    echo "[mlflow] Virtualenv ready at ${MLFLOW_VENV}"
    ;;
  start|--daemon)
    mkdir -p "${MLFLOW_DATA_DIR}" "${MLFLOW_ARTIFACTS_DIR}"
    ensure_mlflow_venv
    if is_running && curl -fsS "http://127.0.0.1:${MLFLOW_PORT}/health" >/dev/null 2>&1; then
      echo "[mlflow] Already running (PID $(cat "${PID_FILE}")) on port ${MLFLOW_PORT}"
      exit 0
    fi
    stop_existing
    echo "[mlflow] Starting external MLflow server in background on ${MLFLOW_HOST}:${MLFLOW_PORT}..."
    nohup "${MLFLOW_VENV}/bin/mlflow" server \
      --host "${MLFLOW_HOST}" \
      --port "${MLFLOW_PORT}" \
      --backend-store-uri "${BACKEND_URI}" \
      --artifacts-destination "${MLFLOW_ARTIFACTS_DIR}" \
      --serve-artifacts \
      --allowed-hosts "${MLFLOW_ALLOWED_HOSTS}" \
      --workers "${MLFLOW_WORKERS}" \
      >"${LOG_FILE}" 2>&1 &
    echo $! >"${PID_FILE}"
    wait_for_health
    ;;
  stop)
    stop_existing
    echo "[mlflow] Stopped MLflow server on port ${MLFLOW_PORT}."
    ;;
  status)
    if is_running && curl -fsS "http://127.0.0.1:${MLFLOW_PORT}/health" >/dev/null 2>&1; then
      echo "[mlflow] Running (PID $(cat "${PID_FILE}")) at http://localhost:${MLFLOW_PORT}"
    else
      echo "[mlflow] Not running."
      exit 1
    fi
    ;;
  foreground)
    mkdir -p "${MLFLOW_DATA_DIR}" "${MLFLOW_ARTIFACTS_DIR}"
    ensure_mlflow_venv
    echo "[mlflow] Starting external MLflow server on http://${MLFLOW_HOST}:${MLFLOW_PORT}..."
    echo "[mlflow] Backend store: ${BACKEND_URI}"
    echo "[mlflow] Artifacts root: ${MLFLOW_ARTIFACTS_DIR}"
    exec "${MLFLOW_VENV}/bin/mlflow" server \
      --host "${MLFLOW_HOST}" \
      --port "${MLFLOW_PORT}" \
      --backend-store-uri "${BACKEND_URI}" \
      --artifacts-destination "${MLFLOW_ARTIFACTS_DIR}" \
      --serve-artifacts \
      --allowed-hosts "${MLFLOW_ALLOWED_HOSTS}" \
      --workers "${MLFLOW_WORKERS}"
    ;;
  *)
    echo "Usage: $0 {foreground|start|stop|status|setup}" >&2
    exit 1
    ;;
esac
