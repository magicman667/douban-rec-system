"""知影 · CinePulse — Cinema-grade dark UI for TDC-Rec movie discovery & big-data analytics."""
import base64
from concurrent.futures import ThreadPoolExecutor
import html
import importlib
from io import BytesIO
import logging
import os
from pathlib import Path
import re
import time
import urllib.parse

from PIL import Image
import requests
import streamlit as st

import analysis_dashboard as dash
import charts
import data_access as data
import service_access as service


def _sync_submodules():
    changed = False
    for mod in (data, charts, service, dash):
        path = getattr(mod, '__file__', None)
        if not path:
            continue
        mtime = os.path.getmtime(path)
        if getattr(mod, '_hot_mtime', 0.0) != mtime:
            importlib.reload(mod)
            mod._hot_mtime = mtime
            changed = True
            if mod is service:
                service.ml_ranker.clear()
    if changed:
        st.cache_data.clear()


_sync_submodules()

st.set_page_config(page_title='知影 · CinePulse', page_icon='🎬', layout='wide', initial_sidebar_state='expanded')

st.markdown('''<style>
:root {
  --bg: #060913;
  --surface: #0e1525;
  --surface-2: #141e33;
  --border: rgba(148, 163, 184, 0.14);
  --border-hi: rgba(245, 158, 11, 0.45);
  --gold: #f59e0b;
  --cyan: #38bdf8;
  --emerald: #10b981;
  --rose: #fb7185;
  --text: #f1f5f9;
  --muted: #94a3b8;
}

.stApp {
  background: radial-gradient(ellipse 80% 38% at 50% -10%, rgba(245, 158, 11, 0.08), transparent 65%),
              radial-gradient(ellipse 60% 30% at 85% 0%, rgba(56, 189, 248, 0.06), transparent 60%),
              var(--bg);
  color: var(--text);
  font-family: 'Inter', 'PingFang SC', 'Microsoft YaHei', sans-serif;
}

.block-container {
  padding-top: 1.1rem !important;
  padding-bottom: 2rem !important;
  padding-left: 1.8rem !important;
  padding-right: 1.8rem !important;
  max-width: 1480px;
}

[data-testid="stHeader"] { background: rgba(6, 9, 19, 0.65); backdrop-filter: blur(10px); }
[data-testid="stToolbarActions"], [data-testid="stAppDeployButton"], [data-testid="stMainMenu"] { display: none !important; }
[data-testid="stExpandSidebarButton"] {
  visibility: visible !important;
  background: rgba(20, 30, 51, 0.90) !important;
  border: 1px solid rgba(245, 158, 11, 0.50) !important;
  border-radius: 8px !important;
  color: #fbbf24 !important;
}
[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #0b1120 0%, #070b15 100%);
  border-right: 1px solid var(--border);
}

h1 { font-size: 1.75rem !important; font-weight: 700 !important; letter-spacing: -0.01em; margin: 0 !important; color: #f8fafc !important; }
h2, h3 { font-weight: 600 !important; color: #f1f5f9 !important; letter-spacing: 0.01em; }

/* Header & Tech Pills */
.page-head {
  display: flex; justify-content: space-between; align-items: flex-end;
  gap: 14px; flex-wrap: wrap;
  padding-bottom: 12px; margin-bottom: 14px;
  border-bottom: 1px solid var(--border);
}
.eyebrow {
  display: block; font-size: 10.5px; font-weight: 600; letter-spacing: 0.14em;
  color: var(--gold); text-transform: uppercase; margin-bottom: 3px;
}
.tech-row { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }
.tech-pill {
  font-size: 11px; font-weight: 500; color: #cbd5e1;
  background: rgba(15, 23, 42, 0.85);
  border: 1px solid rgba(56, 189, 248, 0.25);
  padding: 4px 10px; border-radius: 999px;
}

.sec-bar {
  display: flex; align-items: center; justify-content: space-between;
  gap: 10px; margin: 4px 0 8px;
}
.sec-title { font-size: 15px; font-weight: 700; color: #f8fafc; letter-spacing: 0.01em; }
.sec-sub { font-size: 11.5px; color: #94a3b8; }
.soft-hr { border: 0; border-top: 1px solid rgba(148, 163, 184, 0.12); margin: 16px 0 14px; }
.summary-strip {
  display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 8px;
  background: rgba(14, 21, 37, 0.72);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 7px 13px;
  margin: 6px 0 12px;
  font-size: 12px; color: #cbd5e1;
}

/* Metrics */
[data-testid="stMetric"] {
  background: linear-gradient(160deg, rgba(20, 30, 51, 0.88), rgba(11, 17, 32, 0.92));
  border: 1px solid var(--border);
  border-radius: 14px;
  padding: 13px 16px !important;
  box-shadow: 0 8px 24px rgba(0, 0, 0, 0.28);
}
[data-testid="stMetricLabel"] { font-size: 11.5px !important; color: var(--muted) !important; letter-spacing: 0.03em; }
[data-testid="stMetricValue"] { font-size: 1.48rem !important; font-weight: 700 !important; color: #f8fafc !important; }
[data-testid="stMetricDelta"] { font-size: 11px !important; }
[data-testid="stMetricDelta"] svg { display: none !important; }

/* Glass Containers */
[data-testid="stVerticalBlockBorderWrapper"] {
  background: linear-gradient(180deg, rgba(16, 24, 42, 0.86), rgba(10, 15, 29, 0.94)) !important;
  border: 1px solid var(--border) !important;
  border-radius: 16px !important;
  padding: 10px 14px !important;
  box-shadow: 0 12px 30px rgba(0, 0, 0, 0.30);
}
.glass-card {
  background: linear-gradient(180deg, rgba(16, 24, 42, 0.85), rgba(10, 15, 29, 0.92));
  border: 1px solid var(--border);
  border-radius: 16px;
  padding: 12px 14px;
  margin-bottom: 10px;
  box-shadow: 0 12px 30px rgba(0, 0, 0, 0.30);
}
.rank-card { min-height: 468px; padding: 13px 15px; margin-bottom: 0; }
.card-kicker {
  font-size: 11px; font-weight: 700; letter-spacing: 0.1em; color: var(--gold);
  text-transform: uppercase; margin-bottom: 8px;
}
.rank-row { padding: 5.5px 0; border-bottom: 1px solid rgba(148, 163, 184, 0.08); }
.rank-row:last-child { border-bottom: none; padding-bottom: 0; }
.rank-top { display: flex; align-items: center; gap: 8px; font-size: 12.5px; }
.rank-idx { font-family: monospace; font-size: 11px; color: var(--gold); font-weight: 700; width: 20px; }
.rank-name { font-weight: 600; color: #f1f5f9; flex: 1; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.rank-meta { font-size: 11px; color: #94a3b8; white-space: nowrap; }
.rank-sub { display: flex; align-items: center; gap: 8px; margin-top: 2px; padding-left: 28px; }
.mini-bar { width: 52px; height: 4px; background: rgba(148,163,184,0.16); border-radius: 99px; overflow: hidden; flex-shrink: 0; }
.mini-bar > div { height: 100%; border-radius: 99px; }
.rank-gem { font-size: 10.5px; color: #94a3b8; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }

/* Live Stream Alert Banner */
.alert-strip {
  display: flex; align-items: center; gap: 10px; flex-wrap: wrap;
  background: linear-gradient(90deg, rgba(244, 63, 94, 0.14), rgba(15, 23, 42, 0.85) 55%);
  border: 1px solid rgba(251, 113, 133, 0.35);
  border-radius: 12px;
  padding: 8px 14px;
  margin-bottom: 10px;
  font-size: 12px;
}
.pulse-dot {
  width: 8px; height: 8px; border-radius: 50%; background: #fb7185;
  box-shadow: 0 0 0 0 rgba(251, 113, 133, 0.7);
  animation: pulse 1.8s infinite; flex-shrink: 0;
}
.pulse-green { background: #10b981; box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.6); }
@keyframes pulse {
  0% { box-shadow: 0 0 0 0 rgba(251, 113, 133, 0.65); }
  70% { box-shadow: 0 0 0 8px rgba(251, 113, 133, 0); }
  100% { box-shadow: 0 0 0 0 rgba(251, 113, 133, 0); }
}
.alert-tag { color: #fda4af; font-weight: 700; letter-spacing: 0.04em; }

/* Cinema 5-Column Poster Card */
.film-card {
  position: relative;
  background: linear-gradient(180deg, #111a2e 0%, #0b1120 100%);
  border: 1px solid var(--border);
  border-radius: 14px;
  overflow: hidden;
  transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease;
  margin-bottom: 6px;
}
.film-card:hover {
  transform: translateY(-4px);
  border-color: var(--border-hi);
  box-shadow: 0 14px 32px rgba(0, 0, 0, 0.45), 0 0 0 1px rgba(245, 158, 11, 0.18);
}
.poster-wrap {
  position: relative;
  width: 100%;
  aspect-ratio: 2 / 2.78;
  background: #0f172a;
  overflow: hidden;
}
.poster-img {
  width: 100%; height: 100%; object-fit: cover; display: block;
}

/* Criterion / MUBI Editorial Typographic Poster Fallback */
.poster-editorial {
  width: 100%; height: 100%;
  position: relative;
  display: flex; flex-direction: column; justify-content: center; align-items: center;
  text-align: center;
  padding: 38px 14px 14px;
  box-sizing: border-box;
  overflow: hidden;
}
.poster-editorial::before {
  content: ''; position: absolute; inset: 7px;
  border: 1px solid rgba(255, 255, 255, 0.10);
  border-radius: 8px;
  pointer-events: none;
}
.poster-editorial::after {
  content: '✦'; position: absolute; right: 14px; bottom: 26px;
  font-size: 56px; line-height: 1; color: rgba(255, 255, 255, 0.045);
  pointer-events: none;
}
.pe-kicker {
  position: relative; z-index: 1;
  font-size: 9.5px; font-weight: 700; letter-spacing: 0.20em;
  color: rgba(251, 191, 36, 0.88); text-transform: uppercase;
  margin-bottom: 8px;
}
.pe-title {
  position: relative; z-index: 1;
  font-family: "Noto Serif CJK SC", "Songti SC", "STSong", "SimSun", Georgia, serif;
  font-size: 18px; font-weight: 700; line-height: 1.4; letter-spacing: 0.06em;
  color: #f8fafc;
  padding: 4px 10px;
  text-shadow: 0 2px 6px rgba(0, 0, 0, 0.35);
  display: -webkit-box; -webkit-line-clamp: 3; -webkit-box-orient: vertical; overflow: hidden;
}
.pe-title-short {
  font-size: 20px;
  letter-spacing: 0.14em;
}
.pe-rule {
  position: relative; z-index: 1;
  width: 28px; height: 2px; border-radius: 99px;
  background: linear-gradient(90deg, transparent, #f59e0b, transparent);
  margin: 10px auto 8px;
}
.pe-crew {
  position: relative; z-index: 1;
  font-size: 11px; color: rgba(226, 232, 240, 0.82);
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis; max-width: 92%;
}
.pe-heat {
  position: relative; z-index: 1;
  margin-top: 8px;
  font-size: 10px; font-weight: 600; color: #fde68a;
  background: rgba(245, 158, 11, 0.14);
  border: 1px solid rgba(245, 158, 11, 0.30);
  padding: 2px 8px; border-radius: 999px;
}

.chip-tl {
  position: absolute; top: 8px; left: 8px; z-index: 2;
  font-size: 10px; font-weight: 700; padding: 3px 7px; border-radius: 999px;
  backdrop-filter: blur(8px);
}
.chip-safe { background: rgba(16, 185, 129, 0.88); color: #022c22; }
.chip-warn { background: rgba(244, 63, 94, 0.90); color: #fff1f2; }
.chip-gem { background: rgba(56, 189, 248, 0.90); color: #082f49; }
.chip-mid { background: rgba(245, 158, 11, 0.90); color: #1c1917; }

.chip-tr {
  position: absolute; top: 8px; right: 8px; z-index: 2;
  font-size: 11px; font-weight: 700; padding: 3px 7px; border-radius: 8px;
  background: rgba(6, 9, 19, 0.80); color: #fbbf24;
  border: 1px solid rgba(251, 191, 36, 0.35);
  backdrop-filter: blur(6px);
}

.film-body { padding: 10px 11px 11px; }
.film-title {
  font-size: 13px; font-weight: 600; color: #f8fafc;
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
  margin-bottom: 3px;
}
.film-meta {
  font-size: 11px; color: #94a3b8;
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
  margin-bottom: 3px;
}
.film-cast {
  display: flex; align-items: center; justify-content: space-between; gap: 4px;
  font-size: 10.5px; color: #64748b;
  white-space: nowrap; overflow: hidden;
  margin-bottom: 6px; min-height: 16px;
}
.ml-fit {
  flex-shrink: 0;
  font-size: 10px; font-weight: 700;
  padding: 1px 6px; border-radius: 6px;
  background: rgba(56, 189, 248, 0.14);
  color: #38bdf8;
  border: 1px solid rgba(56, 189, 248, 0.34);
}
.ml-diag {
  background: rgba(56, 189, 248, 0.08);
  border: 1px solid rgba(56, 189, 248, 0.28);
  border-radius: 10px;
  padding: 8px 13px;
  margin: 6px 0 8px;
  font-size: 12.5px;
  color: #e0f2fe;
}
.meter-row { display: flex; align-items: center; gap: 6px; font-size: 10.5px; color: #94a3b8; }
.meter-track { flex: 1; height: 4px; border-radius: 99px; background: rgba(148,163,184,0.16); overflow: hidden; }
.meter-fill { height: 100%; border-radius: 99px; }

/* Dialog Quotes & AI Card */
.ai-card {
  background: linear-gradient(135deg, rgba(245, 158, 11, 0.10), rgba(56, 189, 248, 0.08));
  border: 1px solid rgba(245, 158, 11, 0.32);
  border-radius: 12px;
  padding: 12px 15px;
  margin: 8px 0 12px;
  font-size: 13.5px;
  line-height: 1.65;
  color: #f1f5f9;
}
.quote-pos {
  background: rgba(16, 185, 129, 0.07);
  border-left: 3px solid #10b981;
  padding: 8px 11px; border-radius: 6px; margin-bottom: 7px; font-size: 12.5px; color: #e2e8f0;
}
.quote-neg {
  background: rgba(244, 63, 94, 0.08);
  border-left: 3px solid #f43f5e;
  padding: 8px 11px; border-radius: 6px; margin-bottom: 7px; font-size: 12.5px; color: #e2e8f0;
}
.div-gauge {
  background: rgba(15, 23, 42, 0.72);
  border: 1px solid rgba(148, 163, 184, 0.16);
  border-radius: 12px;
  padding: 10px 14px;
  margin: 6px 0 10px;
}
.div-gauge-head {
  display: flex; justify-content: space-between; align-items: center;
  font-size: 12px; color: #cbd5e1; gap: 8px; flex-wrap: wrap;
}
.div-gauge-track {
  position: relative; height: 10px; border-radius: 999px; margin: 11px 0 7px;
  background: linear-gradient(90deg, #10b981 0%, #10b981 35%, #f59e0b 35%, #f59e0b 70%, #f43f5e 70%, #f43f5e 100%);
}
.div-gauge-dot {
  position: absolute; top: 50%; transform: translate(-50%, -50%);
  width: 14px; height: 14px; border-radius: 50%;
  background: #f8fafc; border: 3px solid #0f172a;
  box-shadow: 0 0 10px rgba(255, 255, 255, 0.75); z-index: 3;
}
.div-gauge-tau {
  position: absolute; top: -4px; bottom: -4px; width: 2px;
  transform: translateX(-50%);
  background: #38bdf8; box-shadow: 0 0 8px rgba(56, 189, 248, 0.9); z-index: 2;
}
.div-gauge-ticks {
  display: flex; justify-content: space-between; font-size: 10.5px; color: #94a3b8;
}
.div-gauge-foot {
  font-size: 11px; color: #94a3b8; margin-top: 5px;
}

/* Sidebar Telemetry */
.brand-box { padding: 4px 0 10px; }
.brand-title { font-size: 1.45rem; font-weight: 800; color: #f8fafc; letter-spacing: 0.02em; }
.brand-sub { font-size: 10px; font-weight: 600; letter-spacing: 0.16em; color: var(--gold); margin-top: 2px; }
.engine-box {
  background: rgba(14, 21, 37, 0.85);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 11px 12px;
  font-size: 11.5px;
  margin-top: 12px;
}
.engine-head { display: flex; align-items: center; gap: 7px; font-weight: 700; color: #e2e8f0; margin-bottom: 8px; font-size: 11px; letter-spacing: 0.05em; }
.engine-item { display: flex; justify-content: space-between; padding: 4px 0; color: #94a3b8; border-top: 1px solid rgba(148,163,184,0.08); }
.engine-item b { color: #e2e8f0; font-weight: 600; }

/* Button Polish */
.stButton > button {
  border-radius: 10px !important;
  font-size: 12px !important;
  font-weight: 600 !important;
  padding: 0.36rem 0.65rem !important;
  border: 1px solid rgba(148, 163, 184, 0.22) !important;
  background: rgba(20, 30, 51, 0.78) !important;
  color: #e2e8f0 !important;
  transition: all 0.18s ease !important;
}
.stButton > button:hover {
  border-color: var(--gold) !important;
  color: #fef3c7 !important;
  background: rgba(245, 158, 11, 0.14) !important;
}
</style>''', unsafe_allow_html=True)

GENRE_GRADIENTS = {
    '科幻': 'radial-gradient(circle at 25% 20%, rgba(56,189,248,0.22), transparent 55%), linear-gradient(155deg, #0b223f 0%, #17153b 58%, #070b14 100%)',
    '喜剧': 'radial-gradient(circle at 75% 22%, rgba(245,158,11,0.24), transparent 55%), linear-gradient(155deg, #3b1905 0%, #5c210f 52%, #090d18 100%)',
    '爱情': 'radial-gradient(circle at 30% 25%, rgba(251,113,133,0.24), transparent 55%), linear-gradient(155deg, #43081c 0%, #6b143b 55%, #090d18 100%)',
    '动作': 'radial-gradient(circle at 70% 20%, rgba(167,139,250,0.22), transparent 55%), linear-gradient(155deg, #2d0a4e 0%, #172d6e 55%, #080c16 100%)',
    '恐怖': 'radial-gradient(circle at 50% 22%, rgba(244,63,94,0.22), transparent 55%), linear-gradient(155deg, #3a0909 0%, #181f2c 58%, #04060b 100%)',
    '悬疑': 'radial-gradient(circle at 28% 20%, rgba(20,184,166,0.20), transparent 55%), linear-gradient(155deg, #0a3854 0%, #172235 58%, #060913 100%)',
    '动画': 'radial-gradient(circle at 72% 24%, rgba(16,185,129,0.24), transparent 55%), linear-gradient(155deg, #064234 0%, #1a2f6c 58%, #070b14 100%)',
    '纪录片': 'radial-gradient(circle at 30% 20%, rgba(45,212,191,0.18), transparent 55%), linear-gradient(155deg, #103e3c 0%, #192438 58%, #070b14 100%)',
    '剧情': 'radial-gradient(circle at 70% 20%, rgba(245,158,11,0.18), transparent 55%), linear-gradient(155deg, #1b2842 0%, #121a2d 58%, #060913 100%)',
}
DEFAULT_GRADIENT = 'radial-gradient(circle at 70% 20%, rgba(56,189,248,0.16), transparent 55%), linear-gradient(155deg, #1b263b 0%, #0e1525 60%, #060913 100%)'

DOUBAN_HOSTS = ('img1.doubanio.com', 'img2.doubanio.com', 'img3.doubanio.com', 'img9.doubanio.com')
POSTER_HEADERS = {
    'Referer': 'https://movie.douban.com/',
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36',
    'Accept': 'image/avif,image/webp,image/apng,image/*,*/*;q=0.8',
}
POSTER_CACHE_DIR = Path(__file__).parent / 'runtime' / 'poster_cache'
POSTER_CACHE_DIR.mkdir(parents=True, exist_ok=True)
_POSTER_MEM = {}
_OG_IMG_RE = re.compile(
    r'<meta[^>]+(?:property=["\']og:image["\'][^>]+content=["\']([^"\']+)["\']|content=["\']([^"\']+)["\'][^>]+property=["\']og:image["\'])',
    re.I,
)


def _safe_url(url):
    value = str(url or '').strip()
    return value if urllib.parse.urlparse(value).scheme in ('http', 'https') else ''


def _candidate_urls(url):
    parsed = urllib.parse.urlparse(url)
    candidates = [url]
    if parsed.netloc.endswith('.doubanio.com'):
        # Try swapped CDN hosts + .webp + /m/ size variant (Douban migrated many legacy .jpg paths)
        for host in DOUBAN_HOSTS:
            if host != parsed.netloc:
                candidates.append(parsed._replace(netloc=host).geturl())
        if parsed.path.endswith('.jpg'):
            webp_path = parsed.path[:-4] + '.webp'
            candidates.append(parsed._replace(path=webp_path).geturl())
            for host in ('img9.doubanio.com', 'img3.doubanio.com', 'img1.doubanio.com'):
                if host != parsed.netloc:
                    candidates.append(parsed._replace(netloc=host, path=webp_path).geturl())
        if '/s_ratio_poster/' in parsed.path:
            m_path = parsed.path.replace('/s_ratio_poster/', '/m/')
            candidates.append(parsed._replace(netloc='img9.doubanio.com', path=m_path).geturl())
    seen, out = set(), []
    for c in candidates:
        if c not in seen:
            seen.add(c)
            out.append(c)
    return out


def _download_and_encode(candidate):
    try:
        resp = requests.get(candidate, timeout=(2.2, 3.5), headers=POSTER_HEADERS)
        if resp.status_code == 200 and resp.content and resp.headers.get('content-type', '').startswith('image/'):
            if len(resp.content) <= 3_000_000:
                try:
                    with Image.open(BytesIO(resp.content)) as img:
                        img = img.convert('RGB')
                        img.thumbnail((240, 340), Image.Resampling.LANCZOS)
                        buf = BytesIO()
                        img.save(buf, format='JPEG', quality=78, optimize=True)
                        return buf.getvalue()
                except OSError:
                    return resp.content
    except requests.RequestException:
        return b''
    return b''


def _heal_douban_poster_url(movie_id, title=''):
    if not movie_id:
        return ''
    mid_str = str(int(movie_id))
    api_headers = {
        'User-Agent': POSTER_HEADERS['User-Agent'],
        'Referer': 'https://movie.douban.com/',
        'Accept': 'application/json, text/plain, */*',
        'Accept-Language': 'zh-CN,zh;q=0.9',
    }
    # 1. Lightweight official Douban suggest endpoint matched strictly by exact movie_id
    if title:
        try:
            q = urllib.parse.quote(str(title).strip()[:30])
            resp = requests.get(f'https://movie.douban.com/j/subject_suggest?q={q}', timeout=(2.5, 4.0), headers=api_headers)
            if resp.status_code == 200:
                items = resp.json()
                if isinstance(items, list):
                    for item in items:
                        if str(item.get('id', '')).strip() == mid_str:
                            u = _safe_url(item.get('img'))
                            if u and 'movie_default' not in u:
                                return u
        except Exception:
            pass
    # 2. Fallback: subject page og:image meta tag
    try:
        page_headers = {
            'User-Agent': POSTER_HEADERS['User-Agent'],
            'Accept': 'text/html,application/xhtml+xml;q=0.9,*/*;q=0.8',
            'Accept-Language': 'zh-CN,zh;q=0.9',
        }
        resp = requests.get(f'https://movie.douban.com/subject/{mid_str}/', timeout=(2.5, 4.0), headers=page_headers)
        if resp.status_code == 200 and resp.text:
            m = _OG_IMG_RE.search(resp.text)
            if m:
                u = _safe_url(m.group(1) or m.group(2))
                if u and 'movie_default' not in u:
                    return u
    except requests.RequestException:
        pass
    return ''


def _fetch_poster_b64(url, movie_id=None, title=''):
    mid = int(movie_id) if movie_id else 0
    clean = _safe_url(url)
    cache_key = f'id:{mid}' if mid else clean
    if not cache_key:
        return ''

    now = time.time()
    cached = _POSTER_MEM.get(cache_key)
    if cached is not None:
        uri, ts = cached
        if uri or (now - ts) < 120:
            return uri

    disk_path = (POSTER_CACHE_DIR / f'{mid}.jpg') if mid else None
    if disk_path and disk_path.exists() and disk_path.stat().st_size > 800:
        try:
            raw = disk_path.read_bytes()
            uri = 'data:image/jpeg;base64,' + base64.b64encode(raw).decode('ascii')
            _POSTER_MEM[cache_key] = (uri, now)
            return uri
        except OSError:
            pass

    raw = b''
    if clean:
        for candidate in _candidate_urls(clean):
            raw = _download_and_encode(candidate)
            if raw:
                break
    if not raw and mid:
        fresh = _heal_douban_poster_url(mid, title=title)
        if fresh:
            for candidate in _candidate_urls(fresh):
                raw = _download_and_encode(candidate)
                if raw:
                    break

    if raw:
        if disk_path:
            try:
                disk_path.write_bytes(raw)
            except OSError:
                pass
        uri = 'data:image/jpeg;base64,' + base64.b64encode(raw).decode('ascii')
        _POSTER_MEM[cache_key] = (uri, now)
        return uri

    _POSTER_MEM[cache_key] = ('', now)
    return ''


def _prefetch_posters(movies):
    items = []
    seen = set()
    for m in movies:
        mid = int(m.get('movie_id') or 0)
        url = _safe_url(m.get('cover_url'))
        ttl = data.clean_title(m.get('title'))
        key = f'id:{mid}' if mid else url
        if key and key not in seen:
            seen.add(key)
            items.append((key, url, mid, ttl))
    if not items:
        return {}
    with ThreadPoolExecutor(max_workers=min(5, len(items))) as pool:
        results = list(pool.map(lambda it: _fetch_poster_b64(it[1], it[2], it[3]), items))
    return dict(zip([it[0] for it in items], results))


def _fmt_votes(votes, rating_count):
    v = int(votes or 0)
    if v >= 10000:
        return f'{v / 10000:.1f}万人评'
    if v >= 1000:
        return f'{v:,}人评'
    if v > 0:
        return f'{v}人评'
    return f'样本{int(rating_count or 0):,}条'


def _poster_html(movie, poster_cache=None):
    url = _safe_url(movie.get('cover_url'))
    mid = int(movie.get('movie_id') or 0)
    raw_title = data.clean_title(movie.get('title'))
    title = html.escape(raw_title)
    genre = str(movie.get('main_genre') or '电影')
    cache_key = f'id:{mid}' if mid else url
    data_uri = (poster_cache.get(cache_key) if poster_cache is not None else _fetch_poster_b64(url, mid, raw_title)) if cache_key else ''
    if data_uri:
        return f'<img class="poster-img" src="{data_uri}" alt="{title}">'

    grad = GENRE_GRADIENTS.get(genre, DEFAULT_GRADIENT)
    year = str(movie.get('year') or '').strip()
    year = year if year and year != 'None' else ''
    directors = str(movie.get('directors') or '').strip()
    director = directors.split('/')[0].strip() if directors else ''
    actors = str(movie.get('actors') or '').strip()
    actor = actors.split('/')[0].strip() if actors else ''
    kicker = html.escape(' · '.join(p for p in [genre, year] if p) or 'CINEPULSE ARCHIVE')
    crew_text = f'导演 · {director}' if director else (f'主演 · {actor}' if actor else '经典片库')
    crew = html.escape(crew_text)
    display_title = f'《{title}》' if len(raw_title) <= 2 else title
    title_cls = 'pe-title pe-title-short' if len(raw_title) <= 2 else 'pe-title'
    heat_txt = _fmt_votes(movie.get('douban_votes', 0), movie.get('rating_count', 0))
    return (
        f'<div class="poster-editorial" style="background:{grad}">'
        f'<div class="pe-kicker">{kicker}</div>'
        f'<div class="{title_cls}">{display_title}</div>'
        f'<div class="pe-rule"></div>'
        f'<div class="pe-crew">{crew}</div>'
        f'<div class="pe-heat">🔥 {heat_txt}</div>'
        f'</div>'
    )


def _archetype_badge(movie):
    c = float(movie.get('controversy_score', 0))
    div_idx, _, _, _ = data.divergence_tier(c)
    label = str(movie.get('archetype_label') or '')
    if div_idx >= 70 or c >= 0.50:
        return ('⚡ 两极争议', 'chip-warn')
    if '避雷' in label and float(movie.get('bayesian_rating') or 0) < 3.0:
        return ('⚠️ 避雷预警', 'chip-warn')
    if div_idx <= 35:
        if '宝藏' in label and int(movie.get('douban_votes') or 0) < 10000:
            return ('💎 冷门宝藏', 'chip-gem')
        return ('🛡️ 稳妥共识', 'chip-safe')
    return ('✦ 口碑均衡', 'chip-mid')


def _cards(movies, context):
    if not movies:
        return
    extras = service.movie_extras_batch([m['movie_id'] for m in movies])
    merged_list = []
    for m in movies:
        ex = extras.get(int(m['movie_id']), {})
        merged = {**ex, **m}
        merged['year'] = m.get('year') or ex.get('year')
        merged['douban_votes'] = int(m.get('douban_votes') or ex.get('douban_votes') or 0)
        merged['directors'] = str(m.get('directors') or ex.get('directors') or '')
        merged['actors'] = str(m.get('actors') or ex.get('actors') or '')
        merged_list.append(merged)

    poster_cache = _prefetch_posters(merged_list)
    cols_per_row = 5
    for idx, merged in enumerate(merged_list):
        if idx % cols_per_row == 0:
            cols = st.columns(cols_per_row, gap='small')
        score = float(merged.get('bayesian_rating', 0))
        c_val = float(merged.get('controversy_score', 0))
        count = int(merged.get('rating_count', 0))
        votes = int(merged.get('douban_votes', 0))
        title = html.escape(data.clean_title(merged.get('title')))
        genres_list = merged.get('genres') or ([merged.get('main_genre')] if merged.get('main_genre') else [])
        meta_line = html.escape(' / '.join(str(g) for g in list(genres_list)[:2]) + ' · ' + _fmt_votes(votes, count))
        directors = str(merged.get('directors') or '').strip()
        year_txt = str(merged.get('year') or '').strip()
        cast_parts = []
        if year_txt and year_txt != 'None':
            cast_parts.append(year_txt)
        if directors:
            cast_parts.append(f'导: {directors.split("/")[0].strip()}')
        cast_line = html.escape(' · '.join(cast_parts) or '经典片库')
        badge_text, badge_cls = _archetype_badge(merged)
        div_idx, div_lbl, div_col, div_short = data.divergence_tier(c_val)
        c_pct = min(100, max(6, div_idx))
        ml_prob = merged.get('ml_prob')
        fit_html = f'<span class="ml-fit" title="{html.escape(str(merged.get("ml_model") or "GBDT+LR"))} 实时预测合拍度">合拍 {int(round(float(ml_prob) * 100))}%</span>' if ml_prob is not None else ''

        with cols[idx % cols_per_row]:
            st.markdown(
                f'<div class="film-card">'
                f'<div class="poster-wrap">'
                f'{_poster_html(merged, poster_cache)}'
                f'<span class="chip-tl {badge_cls}">{badge_text}</span>'
                f'<span class="chip-tr">★ {score:.2f}</span>'
                f'</div>'
                f'<div class="film-body">'
                f'<div class="film-title" title="{title}">{title}</div>'
                f'<div class="film-meta">{meta_line}</div>'
                f'<div class="film-cast"><span style="overflow:hidden;text-overflow:ellipsis">{cast_line}</span>{fit_html}</div>'
                f'<div class="meter-row">'
                f'<span title="口碑分歧指数 {div_idx}/100（{div_lbl}，原始 C={c_val:.3f}）">分歧 {div_idx}</span>'
                f'<div class="meter-track"><div class="meter-fill" style="width:{c_pct}%;background:{div_col}"></div></div>'
                f'<span style="color:{div_col};font-weight:600">{div_short}</span>'
                f'</div>'
                f'</div></div>',
                unsafe_allow_html=True,
            )
            if st.button('排雷详情', key=f'{context}_{merged["movie_id"]}_{idx}', width='stretch'):
                st.session_state['detail_movie'] = int(merged['movie_id'])
                detail()


@st.dialog('AI 口碑排雷 · 同类平替', width='large')
def detail():
    movie_id = st.session_state['detail_movie']
    try:
        with st.spinner('加载详情与平替…'):
            result = service.detail(movie_id)
            extra = service.movie_extra(movie_id)
    except Exception:
        logging.exception('detail failed for movie_id=%s', movie_id)
        st.warning('电影详情暂时加载失败，请稍后重试。')
        return

    movie = {**extra, **result['movie']}
    movie['year'] = extra.get('year') or movie.get('year')
    movie['douban_votes'] = extra.get('douban_votes') or 0
    movie['directors'] = extra.get('directors') or ''
    clean_name = data.clean_title(movie.get('title'))

    left, right = st.columns([1.0, 2.2], gap='medium')
    with left:
        st.markdown(
            f'<div class="film-card"><div class="poster-wrap">{_poster_html(movie)}</div></div>',
            unsafe_allow_html=True,
        )
        genres = ' / '.join(movie.get('genres') or [])
        regions = ' / '.join(movie.get('regions') or [])
        st.caption(f'{movie.get("year") or "年份未知"} · {genres} · {regions}')
        st.markdown(
            '<div class="tech-row">'
            '<span class="tech-pill">Spark 画像</span>'
            '<span class="tech-pill">MongoDB 短评</span>'
            '<span class="tech-pill">Weaviate 平替</span>'
            '</div>',
            unsafe_allow_html=True,
        )

    with right:
        st.subheader(clean_name)
        directors = str(extra.get('directors') or '').strip()
        actors = str(extra.get('actors') or '').strip()
        crew_bits = []
        if directors:
            crew_bits.append('🎬 导演：' + ' / '.join(p.strip() for p in directors.split('/')[:2]))
        if actors:
            crew_bits.append('🎭 主演：' + ' / '.join(p.strip() for p in actors.split('/')[:4]))
        if crew_bits:
            st.caption('  |  '.join(crew_bits))

        if result.get('stream_alert'):
            st.error('⚡ Spark Streaming 实时预警：' + (result.get('recent_drop_msg') or '近期一星差评激增'))
        score = float(movie.get('bayesian_rating', 0))
        z_val = float(movie.get('z_genre_score', 0))
        c_val = float(movie.get('controversy_score', 0))
        div_idx, div_lbl, div_col, _ = data.divergence_tier(c_val)
        active_tau = float(st.session_state.get('active_tau', 0.28))
        active_label = str(st.session_state.get('active_user_label', '稳妥防雷派'))
        guard_idx = data.guard_threshold_index(active_tau)
        votes = int(extra.get('douban_votes') or 0)
        sample_cnt = int(extra.get('rating_count') or movie.get('rating_count') or 0)

        if div_idx <= 35:
            verdict, v_sub, v_color = '安全可看', f'{active_label} · 稳妥共识区', 'normal'
            gauge_foot = f'属于口碑一致区间（≤35 分），远低于当前警戒线 {guard_idx} 分 → 放心观看'
        elif div_idx <= guard_idx:
            if active_tau > 0.50 and div_idx >= 70:
                verdict, v_sub, v_color = '契合猎奇', f'{active_label} · 偏好两极佳作', 'normal'
                gauge_foot = f'高分歧两极作品，正好契合猎奇探索画像（耐受≤{guard_idx} 分）→ 值得一试'
            else:
                verdict, v_sub, v_color = '在耐受内', f'{active_label} 耐受≤{guard_idx}', 'normal'
                gauge_foot = f'位于当前画像耐受区间内（余量 {guard_idx - div_idx} 分）→ 可放心观看'
        elif div_idx < 70 and score >= 3.6:
            verdict, v_sub, v_color = '温和分化', f'略超警戒线({guard_idx}) · 高分可看', 'off'
            gauge_foot = f'略高于当前警戒线 {div_idx - guard_idx} 分，但口碑达 ★{score:.2f} 且未触 70 高危红线 → 按喜好观看'
        else:
            verdict, v_sub, v_color = '超出防雷线', f'{active_label} 警戒线≤{guard_idx}', 'inverse'
            gauge_foot = f'超出当前画像防雷警戒线 {div_idx - guard_idx} 分 → 建议先看正反短评或下方零差评平替'

        m1, m2, m3, m4 = st.columns(4)
        m1.metric('贝叶斯口碑', f'{score:.2f} / 5', f'{data.genre_rank_label(z_val)} · Z {z_val:+.2f}')
        m2.metric('分歧指数', f'{div_idx} / 100', f'{div_lbl} · C={c_val:.3f}', delta_color='inverse' if div_idx >= 70 else 'off')
        m3.metric('豆瓣全站热度', _fmt_votes(votes, sample_cnt) if votes > 0 else '未收录全站数', f'建模样本 {sample_cnt:,} 条 (80%训练集)', delta_color='off')
        m4.metric('当前画像判定', verdict, v_sub, delta_color=v_color)

        st.markdown(
            f'<div class="div-gauge">'
            f'<div class="div-gauge-head">'
            f'<span><b>⚖️ 口碑分歧标尺</b>（本片 <b style="color:{div_col}">{div_idx}/100 · {div_lbl}</b>）</span>'
            f'<span style="color:#38bdf8">蓝色竖线 = {html.escape(active_label)} 防雷警戒线 ({guard_idx})</span>'
            f'</div>'
            f'<div class="div-gauge-track">'
            f'<div class="div-gauge-tau" style="left:{guard_idx}%"></div>'
            f'<div class="div-gauge-dot" style="left:{div_idx}%;border-color:{div_col}"></div>'
            f'</div>'
            f'<div class="div-gauge-ticks">'
            f'<span>0 口碑一致</span><span>35 稳妥界线</span><span>70 高危红线 (Top 5%)</span><span>100 极度两极</span>'
            f'</div>'
            f'<div class="div-gauge-foot">{gauge_foot}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        storyline = str(extra.get('storyline') or '').strip()
        if storyline:
            st.caption(storyline[:180] + ('…' if len(storyline) > 180 else ''))

        hist = list(extra.get('hist_5bins', []))
        if len(hist) == 5 and sum(hist):
            st.plotly_chart(charts.star_mini(hist), width='stretch', config={'displayModeBar': False})
            st.caption(f'星级分布基于 80% 训练集抽样评分（共 {sum(hist):,} 条；公开数据集每片抽样上限约 320 条）')

    active_uid = int(st.session_state.get('active_uid', 413900))
    active_ranker = str(st.session_state.get('active_ranker', 'GBDT+LR'))
    ml_info = service.predict_match(active_uid, movie, ranker=active_ranker)
    if ml_info and ml_info.get('ml_prob') is not None:
        ml_pct = int(round(float(ml_info['ml_prob']) * 100))
        reasons = ' · '.join(str(x) for x in (ml_info.get('ml_reasons') or [])[:3]) or '21 维特征推理'
        st.markdown(
            f'<div class="ml-diag">🤖 <b>{html.escape(active_ranker)} 实时精排预测</b> · 当前画像（#{active_uid}）合拍度 <b>{ml_pct}%</b> · 贡献因子：{html.escape(reasons)}</div>',
            unsafe_allow_html=True,
        )

    summary = str(result.get('ai_summary') or '暂无正反方短评摘要。')
    summary_html = html.escape(summary).replace('\n', '<br>')
    st.markdown(f'<div class="ai-card"><b>🤖 AI 口碑排雷卡</b><br>{summary_html}</div>', unsafe_allow_html=True)

    pos = result.get('pos_comments') or []
    neg = result.get('neg_comments') or []
    if not pos and not neg:
        st.caption('💡 文本短评库暂未收录本片精选短评，上方已基于本系统评分分布与双向量特征为您完成口碑排雷诊断。')
    else:
        pos_col, neg_col = st.columns(2, gap='medium')
        with pos_col:
            st.markdown('**👍 五星好评**')
            if not pos:
                st.caption('暂无五星短评')
            for text in pos[:3]:
                st.markdown(f'<div class="quote-pos">“{html.escape(str(text)[:140])}”</div>', unsafe_allow_html=True)
        with neg_col:
            st.markdown('**👎 一星差评**')
            if not neg:
                st.caption('暂无一星短评')
            for text in neg[:3]:
                st.markdown(f'<div class="quote-neg">“{html.escape(str(text)[:140])}”</div>', unsafe_allow_html=True)

    st.markdown('**🛡️ 同类型零差评平替（Weaviate 向量检索）**')
    twins = result.get('safe_twins') or []
    if not twins:
        st.caption('暂无低分歧平替推荐')
    else:
        t_cols = st.columns(len(twins), gap='small')
        for idx, twin in enumerate(twins):
            twin_name = data.clean_title(twin.get('title'))
            twin_idx, _, _, twin_short = data.divergence_tier(twin.get('controversy_score', 0))
            sim_pct = int(round(float(twin.get('similarity_score', 0)) * 100))
            with t_cols[idx]:
                st.markdown(
                    f'<div class="glass-card" style="padding:10px 12px;margin-bottom:6px">'
                    f'<div style="font-weight:600;font-size:13px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis">{html.escape(twin_name)}</div>'
                    f'<div style="font-size:11px;color:#94a3b8;margin-top:3px">★ {float(twin["bayesian_rating"]):.2f} · 分歧 {twin_idx}/100 ({twin_short}) · 相似 {sim_pct}%</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
                if st.button('切到这部', key=f'twin_{movie_id}_{twin["movie_id"]}_{idx}', width='stretch'):
                    st.session_state['detail_movie'] = int(twin['movie_id'])
                    st.rerun(scope='fragment')


def _render_alert_bar():
    active = service.alerts(limit=3)
    if not active:
        return
    st.markdown(
        '<div class="alert-strip">'
        '<span class="pulse-dot"></span>'
        '<span class="alert-tag">SPARK STREAMING 实时口碑熔断预警</span>'
        '<span style="color:#94a3b8">MongoDB 滑动窗口捕获 1★ 差评激增 · 点击直达排雷：</span>'
        '</div>',
        unsafe_allow_html=True,
    )
    a_cols = st.columns(len(active), gap='small')
    for idx, item in enumerate(active):
        short_msg = item['recent_drop_msg'].split('收到')[-1].strip() if '收到' in item['recent_drop_msg'] else '1★激增'
        clean_name = data.clean_title(item['title'])
        with a_cols[idx]:
            if st.button(f'⚡ 《{clean_name}》 · {short_msg}', key=f'alert_{item["movie_id"]}', width='stretch'):
                st.session_state['detail_movie'] = int(item['movie_id'])
                detail()


def hall():
    st.markdown(
        '<div class="page-head">'
        '<div><span class="eyebrow">CINEPULSE · TDC-REC MULTI-STAGE ML ENGINE</span><h1>发现电影</h1></div>'
        '<div class="tech-row">'
        '<span class="tech-pill">Weaviate 512D+50D</span>'
        '<span class="tech-pill">GBDT+LR / FM 精排</span>'
        '<span class="tech-pill">Spark YARN 分布式 GBT</span>'
        '</div></div>',
        unsafe_allow_html=True,
    )

    _render_alert_bar()

    genres_df = data.read_csv('genre_controversy')
    top_genres = genres_df[genres_df['movie_count'] >= 50].sort_values('movie_count', ascending=False)['genre'].tolist()

    personal, catalog, scene = st.tabs(['✨ 为你推荐', '🎬 搜电影', '🔍 一句话情境找片'])

    with personal:
        # ── Homepage Spotlight: Representative High-Reliability Chinese Cinema ──
        sp1, sp2 = st.columns([2.2, 2.0], gap='small')
        with sp1:
            st.markdown(
                '<div class="sec-bar"><div>'
                '<span class="sec-title">🇨🇳 华语高热代表作</span> '
                '<span class="sec-sub">· 高口碑、高样本量院线精选</span>'
                '</div></div>',
                unsafe_allow_html=True,
            )
        with sp2:
            cn_mode = st.segmented_control(
                '华语榜单',
                ['华语热门精选', '华语稳妥佳作', '华语高热争议'],
                default='华语热门精选',
                label_visibility='collapsed',
                key='cn_spotlight_mode',
            ) or '华语热门精选'

        try:
            mainland_movies = service.hot_mainland(mode=cn_mode, limit=5)
            _cards(mainland_movies, 'cn_hot')
        except Exception:
            logging.exception('hot_mainland failed')

        st.markdown('<hr class="soft-hr">', unsafe_allow_html=True)

        # ── Personalized TDC-Rec Multi-Stage ML Feed ──
        rk_col1, rk_col2 = st.columns([2.55, 1.45], gap='small')
        with rk_col1:
            st.markdown(
                '<div class="sec-bar"><div>'
                '<span class="sec-title">✨ 个性化多阶段推荐</span> '
                '<span class="sec-sub">· ALS+BGE 双向量召回 + 机器学习实时精排</span>'
                '</div></div>',
                unsafe_allow_html=True,
            )
        ranker_options = {
            'GBDT+LR 树叶交叉精排': ('GBDT+LR', '树叶交叉 + LR'),
            'Hist-GBDT 梯度提升树': ('GBDT', '240 棵提升树'),
            'FM 分解机 (二阶交叉)': ('FM', 'k=16 特征交叉'),
            '规则重排 (对照组)': ('规则重排', 'RRF 手工公式'),
        }
        with rk_col2:
            ranker_choice = st.selectbox(
                '精排引擎',
                list(ranker_options.keys()),
                label_visibility='collapsed',
                key='rec_ranker_select',
            )
        ranker_key, ranker_desc = ranker_options[ranker_choice]

        personas = service.personas()
        label_map = {
            '稳妥防雷派': '稳妥防雷',
            '均衡观影派': '均衡观影',
            '猎奇探索派': '猎奇探索',
        }
        ordered_labels = ['稳妥防雷', '均衡观影', '猎奇探索']
        option_uid = {label_map.get(p['user_type_label'], p['user_type_label']): int(p['user_id']) for p in personas}
        choices = [lbl for lbl in ordered_labels if lbl in option_uid] or list(option_uid.keys())

        mode_specs = {
            '经典热片': (100, 0.24, 50000, '高可信 ≥100样本 · ≥5万人评'),
            '主流口碑': (100, 0.16, 20000, '高可信 ≥100样本 · ≥2万人评'),
            '全库挖宝': (0, 0.0, 0, '全库 140,502 无热度门槛'),
        }

        bar1, bar2, bar3, bar4, bar5 = st.columns([1.85, 1.85, 0.85, 0.85, 0.60], gap='small')
        with bar1:
            chosen = st.segmented_control('观影口味', choices, default=choices[0], label_visibility='collapsed') or choices[0]
        uid = option_uid[chosen]
        with bar2:
            pop_mode = st.segmented_control(
                '选片风格',
                list(mode_specs.keys()),
                default='主流口碑',
                label_visibility='collapsed',
            ) or '主流口碑'
        min_r, pop_w, min_v, mode_desc = mode_specs[pop_mode]
        with bar3:
            rec_region = st.selectbox('推荐地区', ['全部地区', '中国大陆', '华语电影'], label_visibility='collapsed', key='rec_region_select')
        with bar4:
            genre = st.selectbox('题材', ['全部题材'] + top_genres, label_visibility='collapsed', key='rec_genre_select')
        with bar5:
            with st.popover('档案 ID', width='stretch'):
                use_custom = st.toggle('按 ID 查询', value=False)
                custom_uid = st.number_input('用户 ID', min_value=1, value=int(uid), step=1)
        if use_custom:
            uid = int(custom_uid)

        try:
            with st.spinner('双通道召回与机器学习精排推理…'):
                result = service.recommend(
                    uid,
                    None if genre == '全部题材' else genre,
                    min_ratings=min_r,
                    popularity_weight=pop_w,
                    region_scope=rec_region,
                    ranker=ranker_key,
                    min_votes=min_v,
                )
        except KeyError:
            st.info(f'未找到档案 #{uid}，请切换顶部预设口味。')
        except Exception:
            logging.exception('recommend failed for uid=%s', uid)
            st.warning('推荐服务繁忙，请稍后重试。')
        else:
            user_info = result['user']
            prefs = user_info.get('genre_preferences') or {}
            top_pref = ' · '.join(sorted(prefs, key=prefs.get, reverse=True)[:3]) or '多元题材'
            tau = float(user_info.get('tolerance_tau', 0.0))
            user_label = user_info.get('user_type_label', '均衡观影派')
            st.session_state['active_tau'] = tau
            st.session_state['active_user_label'] = user_label
            st.session_state['active_uid'] = int(user_info['user_id'])
            st.session_state['active_ranker'] = ranker_key
            guard_idx = data.guard_threshold_index(tau)
            k1, k2, k3, k4 = st.columns(4, gap='small')
            k1.metric('当前画像', user_label, f'档案 #{user_info["user_id"]}')
            k2.metric('防雷警戒线', f'{guard_idx} / 100', f'基准 τ={tau:.2f} · ' + ('推荐严选 ≤35 绿标' if tau < 0.28 else ('专探 ≥70 两极片' if tau > 0.50 else '拦截 ≥70 高危片')))
            k3.metric('偏好题材', top_pref, f'历史 {int(user_info.get("rating_count", 0)):,} 部')
            k4.metric('当前精排引擎', f'{ranker_key} · {pop_mode}', f'{ranker_desc} · {rec_region}')

            movies = result.get('recommendations') or []
            if not movies:
                st.info('该组合下暂无推荐，试试切换地区或题材。')
            else:
                _cards(movies, 'rec')

    with catalog:
        quick_queries = ['流浪地球', '我不是药神', '哪吒', '霸王别姬', '肖申克', '大鱼海棠', '无极', '周星驰']
        q_cols = st.columns(len(quick_queries) + 1, gap='small')
        for idx, q_text in enumerate(quick_queries):
            with q_cols[idx]:
                if st.button(q_text, key=f'cat_quick_{idx}', width='stretch'):
                    st.session_state['catalog_query_box'] = q_text
        with q_cols[-1]:
            if st.button('重置', key='cat_reset', width='stretch'):
                st.session_state['catalog_query_box'] = ''
                st.session_state['cat_region_select'] = '全部地区'
                st.session_state['cat_genre_select'] = '全部题材'
                st.session_state['cat_risk_select'] = '全部'
                st.session_state['cat_sort_select'] = '人气最高'

        c1, c2, c3, c4, c5 = st.columns([2.25, 0.95, 0.95, 0.9, 0.95], gap='small')
        with c1:
            cat_query = st.text_input(
                '搜电影',
                key='catalog_query_box',
                max_chars=120,
                placeholder='输入片名、导演、主演或标签（回车搜全库 14 万部）…',
                label_visibility='collapsed',
            )
        with c2:
            cat_region = st.selectbox(
                '搜电影地区',
                ['全部地区', '中国大陆', '华语电影', '美国', '日本', '韩国', '欧美日韩'],
                key='cat_region_select',
                label_visibility='collapsed',
            )
        with c3:
            cat_genre = st.selectbox(
                '搜电影题材',
                ['全部题材'] + top_genres,
                key='cat_genre_select',
                label_visibility='collapsed',
            )
        with c4:
            cat_risk = st.selectbox(
                '口碑筛选',
                ['全部', '稳妥共识', '两极争议'],
                key='cat_risk_select',
                label_visibility='collapsed',
            )
        with c5:
            cat_sort = st.selectbox(
                '排序方式',
                ['人气最高', '最新热门', '口碑最高', '最具争议'],
                key='cat_sort_select',
                label_visibility='collapsed',
            )

        active_cat_q = str(cat_query or '').strip()
        try:
            cat_movies, total_hits = service.catalog_search(
                query_text=active_cat_q,
                genre=None if cat_genre == '全部题材' else cat_genre,
                region_filter=cat_region,
                risk_filter=cat_risk,
                sort_by=cat_sort,
                min_ratings=0 if active_cat_q else 20,
                limit=15,
            )
        except Exception as exc:
            logging.exception('catalog_search failed')
            cat_movies, total_hits = [], 0
            st.error(f'检索异常：{exc}')

        if cat_movies:
            avg_r = sum(float(m.get('bayesian_rating', 0)) for m in cat_movies) / len(cat_movies)
            avg_div = int(round(sum(data.divergence_index_float(m.get('controversy_score', 0)) for m in cat_movies) / len(cat_movies)))
            head_txt = f'🔍 关键词「<b>{html.escape(active_cat_q)}</b>」命中 <b>{total_hits:,}</b> 部' if active_cat_q else f'🔥 <b>{html.escape(cat_region)} · {html.escape(cat_sort)}</b>（共 {total_hits:,} 部符合条件）'
            st.markdown(
                f'<div class="summary-strip">'
                f'<span>{head_txt}</span>'
                f'<span>展示 Top {len(cat_movies)} · 平均口碑 <b>★ {avg_r:.2f}</b> · 平均分歧 <b>{avg_div}/100</b></span>'
                f'</div>',
                unsafe_allow_html=True,
            )
            _cards(cat_movies, 'cat')
        else:
            st.info('未找到匹配电影，试试点击上方「重置」或换个关键词。')

    with scene:
        presets = ['雨天独自看的温暖科幻片', '零差评轻松喜剧', '节奏紧凑的高分悬疑', '华语高口碑剧情佳作']
        p_cols = st.columns(len(presets), gap='small')
        for idx, p_text in enumerate(presets):
            with p_cols[idx]:
                if st.button(f'✦ {p_text}', key=f'preset_{idx}', width='stretch'):
                    st.session_state['scene_query_box'] = p_text
                    st.session_state['scene_trigger'] = p_text

        with st.form('scene_search', border=False):
            s1, s2, s3 = st.columns([3.2, 1.15, 0.95], gap='small')
            with s1:
                query = st.text_input(
                    '情境描述',
                    key='scene_query_box',
                    max_chars=200,
                    placeholder='输入心情、场景或想看的感觉（BGE 512维中文语义检索）…',
                    label_visibility='collapsed',
                )
            with s2:
                avoid = st.toggle('🛡️ 过滤高争议', value=True)
            with s3:
                submit = st.form_submit_button('帮我找电影', width='stretch')

        active_query = query.strip() if submit else st.session_state.pop('scene_trigger', '')
        if active_query:
            try:
                with st.spinner('Weaviate 512 维语义检索中…'):
                    found = service.search(active_query, avoid, min_ratings=50, popularity_weight=0.12)
                st.session_state['scene_result'] = (active_query, avoid, found)
            except Exception:
                logging.exception('scene search failed')
                st.session_state.pop('scene_result', None)
                st.warning('检索服务繁忙，请稍后重试。')
        elif submit:
            st.info('请输入搜索词或点击上方快捷场景。')

        if 'scene_result' in st.session_state:
            text, preferred, movies = st.session_state['scene_result']
            st.markdown(f'**「{html.escape(text)}」 · Top {len(movies)}**')
            if movies:
                _cards(movies, 'scene')
            else:
                st.info('暂无匹配结果，换个描述试试。')


with st.sidebar:
    st.markdown(
        '<div class="brand-box">'
        '<div class="brand-title">🎬 知影</div>'
        '<div class="brand-sub">CINEPULSE · BIG DATA REC</div>'
        '</div>',
        unsafe_allow_html=True,
    )
    page = st.radio('导航', ['发现电影', '口碑全景', '观影发现'], label_visibility='collapsed')
    live_alerts = len(service.alerts(limit=6))
    st.markdown(
        '<div class="engine-box">'
        '<div class="engine-head"><span class="pulse-dot pulse-green"></span><span>分布式架构在线</span></div>'
        '<div class="engine-item"><span>Hadoop · YARN</span><b>3 节点集群</b></div>'
        '<div class="engine-item"><span>Hive · Spark</span><b>416.9 万评分</b></div>'
        '<div class="engine-item"><span>Weaviate</span><b>140,502 双向量</b></div>'
        '<div class="engine-item"><span>ML 精排引擎</span><b>GBDT+LR · FM · YARN</b></div>'
        '<div class="engine-item"><span>分歧标尺</span><b>0-35一致 · ≥70高危</b></div>'
        f'<div class="engine-item"><span>Streaming</span><b>{live_alerts} 条实时预警</b></div>'
        '</div>',
        unsafe_allow_html=True,
    )

try:
    {'发现电影': hall, '口碑全景': dash.panorama, '观影发现': dash.overview}[page]()
except Exception:
    logging.exception('page failed: %s', page)
    st.warning('页面加载异常，请刷新重试。')
