#!/usr/bin/env bash
# Configure full boot-time autostart for CinePulse (Docker cluster + Weaviate v1.40.6 + Streamlit Web).
# Run once as root:
#   bash /home/member1/work/douban-rec-system/01_cluster_hive/install_autostart.sh
set -euo pipefail

if [[ "$(id -u)" -ne 0 ]]; then
  echo "请使用 root 身份执行本脚本：sudo bash $0" >&2
  exit 1
fi

REPO_ROOT="/home/member1/work/douban-rec-system"
WEAVIATE_BIN="/home/member3/tools/weaviate-v1.40.6/weaviate"
WEAVIATE_BASE="/srv/douban-data/outputs/member3/full-v1-20261120"
WEB_DIR="${REPO_ROOT}/04_web_app"
WEB_PY="${WEB_DIR}/.venv/bin/python"

for p in "${WEAVIATE_BIN}" "${WEAVIATE_BASE}/weaviate_data" "${WEB_PY}" "${WEB_DIR}/app.py"; do
  if [[ ! -e "${p}" ]]; then
    echo "缺少必要路径，终止安装：${p}" >&2
    exit 1
  fi
done

echo "[1/5] 确保 Docker 服务及 7 个大数据容器开机自启..."
systemctl enable --now docker
for c in $(docker ps -a --filter "name=douban-rec-system-" --format "{{.Names}}"); do
  docker update --restart=unless-stopped "${c}" >/dev/null
done
if [[ "$(docker ps --filter "name=douban-rec-system-" --format "{{.Names}}" | wc -l)" -lt 7 ]]; then
  (cd "${REPO_ROOT}" && docker compose up -d)
fi

echo "[2/5] 写入 cinepulse-weaviate.service (宿主机 Weaviate v1.40.6 · :18080 / gRPC :50052)..."
cat >/etc/systemd/system/cinepulse-weaviate.service <<'EOF'
[Unit]
Description=CinePulse Weaviate v1.40.6 Vector Engine (140,502 Movies Dual Vectors)
After=network-online.target local-fs.target
Wants=network-online.target
RequiresMountsFor=/srv/douban-data

[Service]
Type=simple
User=member3
Group=bigdata
WorkingDirectory=/srv/douban-data/outputs/member3/full-v1-20261120
Environment=PERSISTENCE_DATA_PATH=/srv/douban-data/outputs/member3/full-v1-20261120/weaviate_data
Environment=AUTHENTICATION_ANONYMOUS_ACCESS_ENABLED=true
Environment=DEFAULT_VECTORIZER_MODULE=none
Environment=DISABLE_TELEMETRY=true
Environment=QUERY_DEFAULTS_LIMIT=25
Environment=CLUSTER_HOSTNAME=member3-node
Environment=GRPC_PORT=50052
Environment=RAFT_PORT=18300
Environment=CLUSTER_GOSSIP_BIND_PORT=17946
Environment=CLUSTER_DATA_BIND_PORT=17947
Environment=LOG_LEVEL=info
ExecStart=/home/member3/tools/weaviate-v1.40.6/weaviate --host 127.0.0.1 --port 18080 --scheme http
ExecStartPost=/bin/bash -c 'for i in $(seq 1 60); do curl -fsS http://127.0.0.1:18080/v1/.well-known/ready >/dev/null 2>&1 && exit 0; sleep 1; done; exit 1'
Restart=on-failure
RestartSec=5
TimeoutStartSec=90
LimitNOFILE=65536

[Install]
WantedBy=multi-user.target
EOF

echo "[3/5] 写入 cinepulse-web.service (知影 Streamlit 公网 Web · 0.0.0.0:8501)..."
cat >/etc/systemd/system/cinepulse-web.service <<'EOF'
[Unit]
Description=CinePulse Streamlit Web Application (0.0.0.0:8501)
After=network-online.target docker.service cinepulse-weaviate.service
Wants=network-online.target docker.service cinepulse-weaviate.service
RequiresMountsFor=/srv/douban-data

[Service]
Type=simple
User=member1
Group=member1
WorkingDirectory=/home/member1/work/douban-rec-system/04_web_app
Environment=HOST=0.0.0.0
Environment=PORT=8501
Environment=WEAVIATE_HTTP_PORT=18080
Environment=WEAVIATE_GRPC_PORT=50052
Environment=TOKENIZERS_PARALLELISM=false
Environment=OMP_NUM_THREADS=2
# Wait up to 90s on cold boot for MongoDB (:27017) & Weaviate (:18080) to accept connections
ExecStartPre=/bin/bash -c 'for i in $(seq 1 45); do (echo >/dev/tcp/127.0.0.1/27017) >/dev/null 2>&1 && curl -fsS http://127.0.0.1:18080/v1/.well-known/ready >/dev/null 2>&1 && exit 0; sleep 2; done; exit 0'
ExecStart=/home/member1/work/douban-rec-system/04_web_app/.venv/bin/python -m streamlit run app.py --server.address 0.0.0.0 --server.port 8501 --browser.gatherUsageStats false --theme.base dark --server.headless true --server.runOnSave true
ExecStartPost=/bin/bash -c 'for i in $(seq 1 30); do curl -fsS http://127.0.0.1:8501/_stcore/health >/dev/null 2>&1 && exit 0; sleep 1; done; exit 0'
Restart=on-failure
RestartSec=5
TimeoutStartSec=150

[Install]
WantedBy=multi-user.target
EOF

echo "[4/5] 启用开机自启并将当前手动进程平滑切换至 systemd 托管..."
systemctl daemon-reload
systemctl enable cinepulse-weaviate.service cinepulse-web.service

# Stop any legacy manual processes cleanly (do NOT touch Docker's /bin/weaviate!)
systemctl stop cinepulse-web.service cinepulse-weaviate.service 2>/dev/null || true
pkill -f "streamlit run app.py" 2>/dev/null || true
pkill -u member3 -f "${WEAVIATE_BIN}" 2>/dev/null || true
rm -f "${WEAVIATE_BASE}/weaviate.pid"

for _ in $(seq 1 15); do
  if ! ss -tln | grep -qE ':(18080|8501)\b'; then
    break
  fi
  sleep 1
done

systemctl start cinepulse-weaviate.service
systemctl start cinepulse-web.service

echo "[5/5] 全链路健康验收..."
echo "  docker.service             : $(systemctl is-enabled docker) / $(systemctl is-active docker)"
echo "  cinepulse-weaviate.service : $(systemctl is-enabled cinepulse-weaviate) / $(systemctl is-active cinepulse-weaviate)"
echo "  cinepulse-web.service      : $(systemctl is-enabled cinepulse-web) / $(systemctl is-active cinepulse-web)"
echo "  Docker running containers  : $(docker ps --filter "name=douban-rec-system-" --format "{{.Names}}" | wc -l) / 7"
echo -n "  Weaviate (:18080)          : "
curl -fsS http://127.0.0.1:18080/v1/.well-known/ready && echo "READY"
echo -n "  Web (:8501)                : "
curl -fsS http://127.0.0.1:8501/_stcore/health && echo
ss -tlnp | grep -E ":(8501|18080|50052|10000|27017)\b"
echo "✅ 全部服务已配置开机自启并正常运行！以后关机再开机无需任何手动操作。"
