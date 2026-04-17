#!/usr/bin/env bash
# Harden a Debian/Ubuntu VPS: UFW firewall (+ optional fail2ban for SSH).
#
# Usage (on the server, as root or with sudo):
#   sudo SSH_PORT=22 ALLOW_HTTP=1 INSTALL_FAIL2BAN=1 ./harden_server.sh
#
# Env:
#   SSH_PORT       SSH port to allow (default: 22). Set before changing sshd_config!
#   ALLOW_HTTP     1 = allow 80/tcp and 443/tcp (default: 0)
#   INSTALL_FAIL2BAN  1 = apt install fail2ban and enable sshd jail (default: 0)
#
set -euo pipefail

SSH_PORT="${SSH_PORT:-22}"
ALLOW_HTTP="${ALLOW_HTTP:-0}"
INSTALL_FAIL2BAN="${INSTALL_FAIL2BAN:-0}"

if [[ "${EUID:-0}" -ne 0 ]]; then
  echo "Run with sudo: sudo $0" >&2
  exit 1
fi

export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq ufw

ufw --force reset
ufw default deny incoming
ufw default allow outgoing

ufw allow "${SSH_PORT}/tcp" comment 'SSH'

if [[ "${ALLOW_HTTP}" == "1" ]]; then
  ufw allow 80/tcp comment 'HTTP'
  ufw allow 443/tcp comment 'HTTPS'
fi

ufw --force enable

echo "UFW status:"
ufw status verbose

if [[ "${INSTALL_FAIL2BAN}" == "1" ]]; then
  apt-get install -y -qq fail2ban
  install -d -m 0755 /etc/fail2ban/jail.d
  cat >/etc/fail2ban/jail.d/sshd.local <<EOF
[sshd]
enabled = true
port = ${SSH_PORT}
filter = sshd
logpath = /var/log/auth.log
maxretry = 5
findtime = 10m
bantime = 1h
EOF
  systemctl enable fail2ban
  systemctl restart fail2ban
  echo "fail2ban enabled for sshd (port ${SSH_PORT})."
fi

echo ""
echo "Done. Verify SSH access before closing this session."
echo "If you use a reverse proxy, keep Streamlit bound to 127.0.0.1 only."
