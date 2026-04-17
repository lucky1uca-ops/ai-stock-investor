#!/usr/bin/env bash
# Tarball auth + state for recovery (store copy off the server: S3, another machine, etc.).
# Cron example: 0 3 * * * /opt/ai_stock_investor/scripts/backup_app_state.sh
#
# Env:
#   BACKUP_DIR   Output directory (default: ./backups under app root)
#   KEEP_DAYS    Delete local backups older than this many days (default: 14)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
BACKUP_DIR="${BACKUP_DIR:-${APP_DIR}/backups}"
KEEP_DAYS="${KEEP_DAYS:-14}"
STAMP="$(date +%Y%m%d_%H%M%S)"
NAME="ai_stock_investor_backup_${STAMP}.tar.gz"
mkdir -p "${BACKUP_DIR}"

existing=()
for f in auth_users.json paper_state.json brain_config.json equity_history.json signals_log.csv; do
  if [[ -f "${APP_DIR}/${f}" ]]; then
    existing+=("$f")
  fi
done
if [[ ${#existing[@]} -eq 0 ]]; then
  echo "No state files found under ${APP_DIR}" >&2
  exit 1
fi

tar -czf "${BACKUP_DIR}/${NAME}" -C "${APP_DIR}" "${existing[@]}"
echo "Wrote ${BACKUP_DIR}/${NAME}"

find "${BACKUP_DIR}" -name 'ai_stock_investor_backup_*.tar.gz' -mtime "+${KEEP_DAYS}" -delete 2>/dev/null || true
