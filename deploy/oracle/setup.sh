#!/usr/bin/env bash
# One-time setup of the Mongolian Medical Speech server on a fresh Ubuntu VM
# (Oracle Cloud Always Free, Ampere A1: 4 OCPU / 24 GB recommended).
#
#   curl -fsSL https://raw.githubusercontent.com/Ba1jaa/mongolian-medical-speech/main/deploy/oracle/setup.sh | bash
#
# Result: https://<your-ip-with-dashes>.sslip.io  (web demo at /, API docs at /docs)
# Re-run it any time to update the code; your API key is kept.
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive  # no prompts (iptables-persistent asks otherwise)

REPO=https://github.com/Ba1jaa/mongolian-medical-speech.git
APP_DIR=/opt/medspeech
ENV_FILE=/etc/medspeech.env
ASR_MODEL=${ASR_MODEL:-Ba1jaa/whisper-small-mn-med}

echo "==> System packages"
sudo -E apt-get update -y
sudo -E apt-get install -y python3-venv python3-pip git ffmpeg curl debian-keyring debian-archive-keyring apt-transport-https iptables-persistent
if ! command -v caddy >/dev/null; then
  curl -1sLf https://dl.cloudsmith.io/public/caddy/stable/gpg.key | sudo gpg --dearmor --yes -o /usr/share/keyrings/caddy-stable-archive-keyring.gpg
  curl -1sLf https://dl.cloudsmith.io/public/caddy/stable/debian.deb.txt | sudo tee /etc/apt/sources.list.d/caddy-stable.list >/dev/null
  sudo -E apt-get update -y && sudo -E apt-get install -y caddy
fi

echo "==> Open ports 80 and 443 in the VM firewall (Oracle images block them by default)"
for p in 80 443; do
  sudo iptables -C INPUT -p tcp --dport $p -j ACCEPT 2>/dev/null || sudo iptables -I INPUT 5 -p tcp --dport $p -j ACCEPT
done
sudo netfilter-persistent save

echo "==> Code"
if [ -d "$APP_DIR/.git" ]; then sudo git -C "$APP_DIR" pull --ff-only; else sudo git clone "$REPO" "$APP_DIR"; fi
sudo chown -R "$USER":"$USER" "$APP_DIR"
cd "$APP_DIR"
python3 -m venv .venv
.venv/bin/pip install -q --upgrade pip
.venv/bin/pip install -q -r deploy/oracle/requirements-server.txt

echo "==> Settings ($ENV_FILE)"
if [ ! -f "$ENV_FILE" ]; then
  KEY=$(python3 -c "import secrets; print(secrets.token_urlsafe(24))")
  sudo tee "$ENV_FILE" >/dev/null <<CONF
PUBLIC=1
ASR_MODEL=$ASR_MODEL
BASE_MODEL=Blgn94/whisper-small-mn-v3
TTS_MODEL=facebook/mms-tts-mon
API_KEYS=$KEY
RATE_PER_MIN=20
MAX_AUDIO_SEC=60
HF_HOME=$APP_DIR/.hf-cache
PYTHONUNBUFFERED=1
CONF
  sudo chmod 600 "$ENV_FILE"
fi

echo "==> Service (starts on boot, restarts if it crashes)"
sudo tee /etc/systemd/system/medspeech.service >/dev/null <<UNIT
[Unit]
Description=Mongolian Medical Speech (demo + API)
After=network-online.target
Wants=network-online.target

[Service]
User=$USER
WorkingDirectory=$APP_DIR
EnvironmentFile=$ENV_FILE
ExecStart=$APP_DIR/.venv/bin/uvicorn 11_public_server:app --host 127.0.0.1 --port 8000
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
UNIT
sudo systemctl daemon-reload
sudo systemctl enable medspeech
sudo systemctl restart medspeech

echo "==> HTTPS (free certificate via Caddy + sslip.io)"
IP=$(curl -fsS https://api.ipify.org)
DOMAIN=${DOMAIN:-$(echo "$IP" | tr . -).sslip.io}
sudo tee /etc/caddy/Caddyfile >/dev/null <<CADDY
$DOMAIN {
    request_body {
        max_size 12MB
    }
    reverse_proxy 127.0.0.1:8000
}
CADDY
sudo systemctl reload caddy || sudo systemctl restart caddy

echo
echo "Done. First start downloads the models (~2-5 minutes). Watch it with:"
echo "  sudo journalctl -u medspeech -f"
echo
echo "Web demo : https://$DOMAIN/"
echo "API docs : https://$DOMAIN/docs"
echo "API key  : $(sudo grep ^API_KEYS "$ENV_FILE" | cut -d= -f2)"
