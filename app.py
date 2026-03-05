import re
import time
import warnings
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests as req
import pandas as pd
import yfinance as yf
from flask import Flask, Response, request, render_template_string
import json

warnings.filterwarnings("ignore")

app = Flask(__name__)

# ── AYARLAR ────────────────────────────────────────────────────
LOOKBACK_DAYS = 90
MAX_WORKERS   = 12
MIN_AVG_VOL   = 50_000

W = {
    "rsi_momentum_zone"      : 2,
    "bb_upper_approach"      : 2,
    "volume_drought"         : 1,
    "macd_positive"          : 1,
    "price_above_ma20"       : 1,
    "volume_spike_2x"        : 3,
    "volume_spike_3x"        : 2,
    "macd_negative_vol_spike": 1,
    "low_rsi_dip"            : 2,
    "stoch_oversold"         : 2,
    "bb_lower_touch"         : 2,
    "consecutive_high_vol"   : 1,
    "price_52w_low_break"    : 2,
    "golden_cross_recent"    : 2,
}

# ── BIST LİSTESİ ───────────────────────────────────────────────
def get_bist_tickers():
    url = ("https://www.isyatirim.com.tr/tr-tr/analiz/hisse/Sayfalar/"
           "Temel-Degerler-Ve-Oranlar.aspx")
    r = req.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=20)
    codes = re.findall(r'<option value="([A-Z]{3,6})">([A-Z]{3,6})\s*\|', r.text)
    return [f"{c[0]}.IS" for c in codes]

# ── İNDİKATÖRLER ───────────────────────────────────────────────
def compute_indicators(df):
    c, h, l, v = df["Close"], df["High"], df["Low"], df["Volume"]
    df["MA5"]  = c.rolling(5).mean()
    df["MA20"] = c.rolling(20).mean()
    delta = c.diff()
    gain  = delta.clip(lower=0).rolling(14).mean()
    loss  = (-delta.clip(upper=0)).rolling(14).mean()
    df["RSI"] = 100 - (100 / (1 + gain / (loss + 1e-9)))
    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    df["MACD"]   = ema12 - ema26
    df["MACD_s"] = df["MACD"].ewm(span=9, adjust=False).mean()
    mid = c.rolling(20).mean()
    std = c.rolling(20).std()
    df["BB_upper"] = mid + 2 * std
    df["BB_lower"] = mid - 2 * std
    df["BB_pos"]   = (c - df["BB_lower"]) / (df["BB_upper"] - df["BB_lower"] + 1e-9)
    rmax = h.rolling(10).max()
    rmin = l.rolling(10).min()
    df["Stoch_K"]  = 100 * (c - rmin) / (rmax - rmin + 1e-9)
    df["Vol_MA20"] = v.rolling(20).mean()
    df["Vol_ratio"]= v / (df["Vol_MA20"] + 1e-9)
    return df

# ── TEK HİSSE TARA ─────────────────────────────────────────────
def scan_ticker(ticker, scan_date: datetime, min_score=5):
    # scan_date: taramanın yapılacağı gün (o günün kapanışına göre değerlendirme)
    end   = scan_date + timedelta(days=1)          # yfinance end exclusive
    start = scan_date - timedelta(days=LOOKBACK_DAYS + 30)
    try:
        raw = yf.download(ticker,
                          start=start.strftime("%Y-%m-%d"),
                          end=end.strftime("%Y-%m-%d"),
                          auto_adjust=True, progress=False)
        if raw.empty or len(raw) < 30:
            return None
        raw.columns = [c[0] if isinstance(c, tuple) else c for c in raw.columns]
        df = raw[["Open","High","Low","Close","Volume"]].copy()
        df.index = pd.to_datetime(df.index)

        # Sadece scan_date'e kadar olan veriyi kullan
        df = df[df.index.date <= scan_date.date()]
        df = compute_indicators(df).dropna(subset=["RSI","MACD","BB_pos","Stoch_K"])
        if len(df) < 20:
            return None
        if float(df["Vol_MA20"].iloc[-1]) < MIN_AVG_VOL:
            return None

        last   = df.iloc[-1]
        prev5  = df.iloc[-6:-1]
        prev30 = df.tail(30).iloc[:-1]

        score, signals = 0, []

        rsi = float(last["RSI"])
        if 60 <= rsi <= 72:
            score += W["rsi_momentum_zone"]; signals.append(f"RSI momentum ({rsi:.0f})")
        bb_pos = float(last["BB_pos"])
        if bb_pos >= 0.70:
            score += W["bb_upper_approach"]; signals.append(f"BB üst banda yakın (%{bb_pos*100:.0f})")
        vol_ratio_avg = float(prev30["Vol_ratio"].mean())
        if vol_ratio_avg < 0.80:
            score += W["volume_drought"]; signals.append(f"Hacim kuruma ({vol_ratio_avg:.2f}x)")
        if float(last["MACD"]) > float(last["MACD_s"]):
            score += W["macd_positive"]; signals.append("MACD pozitif")
        if float(last["Close"]) > float(last["MA20"]):
            score += W["price_above_ma20"]; signals.append("Kapanış MA20 üstünde")

        max_vol_5d = float(prev5["Vol_ratio"].max()) if len(prev5) > 0 else 0
        if max_vol_5d >= 2.0:
            score += W["volume_spike_2x"]; signals.append(f"Son 5 günde {max_vol_5d:.1f}x hacim patlaması")
        if max_vol_5d >= 3.0:
            score += W["volume_spike_3x"]; signals.append(f"Ekstra: {max_vol_5d:.1f}x hacim")
        macd_avg = float(prev30["MACD"].mean() - prev30["MACD_s"].mean())
        if macd_avg < 0 and max_vol_5d >= 2.0:
            score += W["macd_negative_vol_spike"]; signals.append("MACD negatifken hacim girişi")

        if rsi < 35:
            score += W["low_rsi_dip"]; signals.append(f"RSI dip ({rsi:.0f})")
        stoch = float(last["Stoch_K"])
        if stoch < 20:
            score += W["stoch_oversold"]; signals.append(f"Stoch aşırı satım ({stoch:.0f})")
        if bb_pos <= 0.15:
            score += W["bb_lower_touch"]; signals.append(f"BB alt bandına değdi (%{bb_pos*100:.0f})")

        if len(prev5) >= 3 and all(prev5.tail(3)["Vol_ratio"] > 1.5):
            score += W["consecutive_high_vol"]; signals.append("Art arda 3 gün yüksek hacim")

        low_52w   = float(df["Low"].min())
        cur_close = float(last["Close"])
        if cur_close > low_52w * 1.10 and len(df) >= 6 and float(df.iloc[-6]["Low"]) <= low_52w * 1.05:
            score += W["price_52w_low_break"]; signals.append("52h dibinden toparlanma")

        cross = df.tail(6)
        ma5_v, ma20_v = cross["MA5"].values, cross["MA20"].values
        if any(ma5_v[i] > ma20_v[i] and ma5_v[i-1] <= ma20_v[i-1] for i in range(1, len(ma5_v))):
            score += W["golden_cross_recent"]; signals.append("Altın kesişim (MA5>MA20)")

        if score < min_score:
            return None

        tip = "TİP 1 Momentum"
        if max_vol_5d >= 2.0:
            tip = "TİP 2 Hacim Anomalisi"
        elif rsi < 35 or stoch < 20:
            tip = "TİP 3 Spekülatif Dip"

        return {
            "ticker"    : ticker.replace(".IS",""),
            "score"     : score,
            "tip"       : tip,
            "close"     : round(cur_close, 2),
            "rsi"       : round(rsi, 1),
            "stoch_k"   : round(stoch, 1),
            "bb_pos"    : round(bb_pos * 100, 0),
            "vol_ratio" : round(vol_ratio_avg, 2),
            "vol_spike" : round(max_vol_5d, 1),
            "macd_dir"  : "+" if float(last["MACD"]) > float(last["MACD_s"]) else "-",
            "signals"   : signals,
        }
    except Exception:
        return None

# ── SSE TARAMA STREAM ──────────────────────────────────────────
def run_scan_stream(min_score, scan_date: datetime):
    date_label = scan_date.strftime("%d.%m.%Y")
    yield f"data: {json.dumps({'type':'status','msg':f'{date_label} tarihi için BIST hisse listesi çekiliyor...'})}\n\n"
    try:
        tickers = get_bist_tickers()
    except Exception as e:
        yield f"data: {json.dumps({'type':'error','msg':str(e)})}\n\n"
        return

    total = len(tickers)
    yield f"data: {json.dumps({'type':'status','msg':f'{total} hisse bulundu. {date_label} tarihi için tarama başlıyor...'})}\n\n"

    results = []
    done = 0
    seen_keys = set()

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futures = {ex.submit(scan_ticker, t, scan_date, min_score): t for t in tickers}
        for future in as_completed(futures):
            done += 1
            res = future.result()
            if res:
                key = (res["close"], res["vol_spike"], round(res["rsi"]))
                if key not in seen_keys:
                    seen_keys.add(key)
                    results.append(res)
                    yield f"data: {json.dumps({'type':'hit','data':res})}\n\n"
            if done % 50 == 0 or done == total:
                yield f"data: {json.dumps({'type':'progress','done':done,'total':total,'hits':len(results)})}\n\n"

    results.sort(key=lambda x: x["score"], reverse=True)
    yield f"data: {json.dumps({'type':'done','total_hits':len(results),'time':date_label,'is_past': scan_date.date() < datetime.today().date()})}\n\n"

# ── ROUTES ─────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template_string(HTML)

@app.route("/scan")
def scan():
    min_score  = int(request.args.get("min_score", 5))
    date_str   = request.args.get("date", datetime.today().strftime("%Y-%m-%d"))
    try:
        scan_date = datetime.strptime(date_str, "%Y-%m-%d")
    except ValueError:
        scan_date = datetime.today()
    return Response(run_scan_stream(min_score, scan_date),
                    mimetype="text/event-stream",
                    headers={"Cache-Control":"no-cache","X-Accel-Buffering":"no"})

# ── HTML ───────────────────────────────────────────────────────
HTML = """
<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>BIST Patlama Tarayici</title>
<style>
  * { margin:0; padding:0; box-sizing:border-box; }
  body { font-family:'Segoe UI',system-ui,sans-serif; background:#0d1117; color:#e6edf3; min-height:100vh; }

  header { background:#161b22; border-bottom:1px solid #30363d; padding:18px 32px; display:flex; align-items:center; gap:16px; }
  header h1 { font-size:20px; font-weight:700; color:#58a6ff; letter-spacing:-.3px; }
  header span { font-size:13px; color:#8b949e; }

  .container { max-width:1400px; margin:0 auto; padding:24px 32px; }

  .controls { background:#161b22; border:1px solid #30363d; border-radius:12px; padding:20px 24px; margin-bottom:20px; display:flex; align-items:flex-end; gap:20px; flex-wrap:wrap; }
  .ctrl-group { display:flex; flex-direction:column; gap:6px; }
  .ctrl-group label { font-size:12px; color:#8b949e; font-weight:600; text-transform:uppercase; letter-spacing:.4px; }
  .controls select,
  .controls input[type=number],
  .controls input[type=date] {
    background:#0d1117; border:1px solid #30363d; color:#e6edf3;
    padding:8px 12px; border-radius:8px; font-size:14px; min-width:140px;
  }
  .controls input[type=date]::-webkit-calendar-picker-indicator { filter:invert(.6); cursor:pointer; }

  .date-mode-toggle { display:flex; gap:0; border:1px solid #30363d; border-radius:8px; overflow:hidden; }
  .date-mode-toggle button {
    background:#0d1117; border:none; color:#8b949e; padding:8px 16px;
    font-size:13px; cursor:pointer; transition:all .2s;
  }
  .date-mode-toggle button.active { background:#1f6feb; color:#fff; }

  .past-badge {
    display:inline-flex; align-items:center; gap:6px;
    background:#2d1b00; border:1px solid #9e6a03; color:#e3b341;
    border-radius:6px; padding:4px 10px; font-size:12px; font-weight:600;
    margin-left:8px; vertical-align:middle;
  }

  #startBtn { background:#238636; color:#fff; border:none; padding:10px 28px; border-radius:8px; font-size:14px; font-weight:600; cursor:pointer; transition:background .2s; white-space:nowrap; }
  #startBtn:hover { background:#2ea043; }
  #startBtn:disabled { background:#21262d; color:#8b949e; cursor:not-allowed; }

  .progress-bar { background:#21262d; border-radius:4px; height:6px; overflow:hidden; margin-bottom:8px; }
  .progress-fill { height:100%; background:linear-gradient(90deg,#1f6feb,#58a6ff); transition:width .3s; width:0%; }
  .progress-text { font-size:12px; color:#8b949e; }

  .stats { display:grid; grid-template-columns:repeat(auto-fit,minmax(160px,1fr)); gap:12px; margin-bottom:24px; }
  .stat-card { background:#161b22; border:1px solid #30363d; border-radius:10px; padding:16px; text-align:center; }
  .stat-card .val { font-size:26px; font-weight:700; color:#58a6ff; }
  .stat-card .lbl { font-size:12px; color:#8b949e; margin-top:4px; }

  table { width:100%; border-collapse:collapse; font-size:13px; }
  thead th { background:#161b22; padding:10px 12px; text-align:left; color:#8b949e; font-weight:600; font-size:12px; text-transform:uppercase; letter-spacing:.5px; border-bottom:1px solid #30363d; position:sticky; top:0; z-index:1; }
  tbody tr { border-bottom:1px solid #21262d; transition:background .15s; }
  tbody tr:hover { background:#161b22; }
  tbody td { padding:10px 12px; }

  .ticker-badge { font-weight:700; font-size:14px; color:#e6edf3; }
  .score-badge { display:inline-block; padding:3px 10px; border-radius:20px; font-weight:700; font-size:13px; }
  .score-high { background:#0d4a1a; color:#3fb950; border:1px solid #238636; }
  .score-mid  { background:#1c2b3a; color:#58a6ff; border:1px solid #1f6feb; }
  .score-low  { background:#2d1b00; color:#e3b341; border:1px solid #9e6a03; }

  .tip-badge { display:inline-block; padding:2px 8px; border-radius:4px; font-size:11px; font-weight:600; }
  .tip1 { background:#1c2b3a; color:#58a6ff; }
  .tip2 { background:#2d1b00; color:#e3b341; }
  .tip3 { background:#2d0d28; color:#f778ba; }

  .signal-tag { display:inline-block; background:#21262d; color:#8b949e; border-radius:4px; padding:2px 6px; font-size:11px; margin:1px; }
  .rsi-hot { color:#f85149; } .rsi-cold { color:#58a6ff; } .rsi-ok { color:#3fb950; }
  .macd-pos { color:#3fb950; font-weight:700; } .macd-neg { color:#f85149; font-weight:700; }

  #tableWrap { background:#0d1117; border:1px solid #30363d; border-radius:12px; overflow:hidden; }
  #tableWrap .table-scroll { overflow-x:auto; max-height:62vh; overflow-y:auto; }

  #statusBar { font-size:13px; color:#8b949e; padding:6px 0 12px; min-height:28px; display:flex; align-items:center; gap:8px; }

  .empty-state { text-align:center; padding:60px; color:#8b949e; }
  .empty-state svg { margin-bottom:16px; opacity:.3; display:block; margin-left:auto; margin-right:auto; }

  @keyframes pulse { 0%,100%{opacity:1} 50%{opacity:.4} }
  .scanning { animation:pulse 1.2s infinite; color:#58a6ff; }
</style>
</head>
<body>

<header>
  <svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="#58a6ff" stroke-width="2"><polyline points="22 7 13.5 15.5 8.5 10.5 2 17"/><polyline points="16 7 22 7 22 13"/></svg>
  <h1>BIST Patlama Tarayici</h1>
  <span>Patlama öncesi sinyal tespit sistemi</span>
</header>

<div class="container">

  <div class="controls">

    <div class="ctrl-group">
      <label>Tarama Modu</label>
      <div class="date-mode-toggle">
        <button id="modeToday" class="active" onclick="setMode('today')">Bugün</button>
        <button id="modePast"  onclick="setMode('past')">Geçmiş Tarih</button>
      </div>
    </div>

    <div class="ctrl-group" id="dateGroup" style="display:none;">
      <label>Tarama Tarihi</label>
      <input type="date" id="scanDate" max="">
    </div>

    <div class="ctrl-group">
      <label>Min. Puan Eşiği</label>
      <input type="number" id="minScore" value="5" min="1" max="20" style="width:90px;">
    </div>

    <div class="ctrl-group">
      <label>Sinyal Tipi</label>
      <select id="tipFilter">
        <option value="all">Tümü</option>
        <option value="TİP 1">TİP 1 – Momentum</option>
        <option value="TİP 2">TİP 2 – Hacim Anomalisi</option>
        <option value="TİP 3">TİP 3 – Spekülatif Dip</option>
      </select>
    </div>

    <div style="margin-left:auto;">
      <button id="startBtn" onclick="startScan()">Taramayı Başlat</button>
    </div>
  </div>

  <div style="margin-bottom:14px;">
    <div class="progress-bar"><div class="progress-fill" id="progressFill"></div></div>
    <div class="progress-text" id="progressText"></div>
  </div>

  <div id="statusBar"></div>

  <div class="stats">
    <div class="stat-card"><div class="val" id="statTotal">–</div><div class="lbl">Taranan Hisse</div></div>
    <div class="stat-card"><div class="val" id="statHits">–</div><div class="lbl">Sinyal Tespit</div></div>
    <div class="stat-card"><div class="val" id="statStrong">–</div><div class="lbl">Güçlü Sinyal (≥8)</div></div>
    <div class="stat-card"><div class="val" id="statDate">–</div><div class="lbl">Tarama Tarihi</div></div>
  </div>

  <div id="tableWrap">
    <div class="table-scroll">
      <table id="resultsTable">
        <thead>
          <tr>
            <th>#</th><th>Hisse</th><th>Puan</th><th>Tip</th>
            <th>Kapanış</th><th>RSI</th><th>Stoch</th><th>BB%</th>
            <th>Hacim Ort</th><th>Hacim Spike</th><th>MACD</th><th>Sinyaller</th>
          </tr>
        </thead>
        <tbody id="tableBody">
          <tr><td colspan="12">
            <div class="empty-state">
              <svg width="48" height="48" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/></svg>
              <div>Taramayı başlatmak için butona tıklayın</div>
            </div>
          </td></tr>
        </tbody>
      </table>
    </div>
  </div>

</div>

<script>
let allResults = [];
let eventSource = null;
let currentMode = 'today';

// Tarihi bugünle sınırla
const today = new Date().toISOString().split('T')[0];
document.getElementById('scanDate').max = today;
document.getElementById('scanDate').value = today;

function setMode(mode) {
  currentMode = mode;
  document.getElementById('modeToday').classList.toggle('active', mode === 'today');
  document.getElementById('modePast').classList.toggle('active', mode === 'past');
  document.getElementById('dateGroup').style.display = mode === 'past' ? 'flex' : 'none';
}

function startScan() {
  const btn      = document.getElementById('startBtn');
  const minScore = document.getElementById('minScore').value;
  const date     = currentMode === 'past'
                   ? document.getElementById('scanDate').value
                   : today;

  if (!date) { alert('Lütfen bir tarih seçin.'); return; }
  if (eventSource) { eventSource.close(); }

  allResults = [];
  document.getElementById('tableBody').innerHTML = '';
  document.getElementById('statHits').textContent = '0';
  document.getElementById('statStrong').textContent = '0';
  document.getElementById('progressFill').style.width = '0%';
  document.getElementById('progressText').textContent = '';

  btn.disabled = true;
  btn.textContent = 'Taranıyor...';

  const isPast = date < today;
  const dateLabel = date.split('-').reverse().join('.');
  setStatus(`<span class="scanning">Tarama başlatılıyor...</span>${isPast ? `<span class="past-badge">⏪ GEÇMİŞ: ${dateLabel}</span>` : ''}`);

  eventSource = new EventSource(`/scan?min_score=${minScore}&date=${date}`);

  eventSource.onmessage = (e) => {
    const msg = JSON.parse(e.data);
    if (msg.type === 'status') {
      setStatus(msg.msg + (isPast ? ` <span class="past-badge">⏪ ${dateLabel}</span>` : ''));
    } else if (msg.type === 'progress') {
      const pct = Math.round(msg.done / msg.total * 100);
      document.getElementById('progressFill').style.width = pct + '%';
      document.getElementById('progressText').textContent =
        `${msg.done} / ${msg.total} hisse tarandı — ${msg.hits} sinyal bulundu`;
      document.getElementById('statTotal').textContent = msg.total;
      document.getElementById('statHits').textContent  = msg.hits;
    } else if (msg.type === 'hit') {
      allResults.push(msg.data);
      allResults.sort((a,b) => b.score - a.score);
      renderTable();
      document.getElementById('statStrong').textContent = allResults.filter(r => r.score >= 8).length;
    } else if (msg.type === 'done') {
      document.getElementById('progressFill').style.width = '100%';
      document.getElementById('statDate').textContent = msg.time + (msg.is_past ? ' ⏪' : '');
      setStatus(`Tarama tamamlandı — ${msg.total_hits} sinyal${msg.is_past ? ` (${msg.time} verisi)` : ''}`);
      btn.disabled = false;
      btn.textContent = 'Yeniden Tara';
      eventSource.close();
    } else if (msg.type === 'error') {
      setStatus('Hata: ' + msg.msg);
      btn.disabled = false;
      btn.textContent = 'Taramayı Başlat';
      eventSource.close();
    }
  };

  eventSource.onerror = () => {
    eventSource.close();
    btn.disabled = false;
    btn.textContent = 'Taramayı Başlat';
  };
}

function renderTable() {
  const tipFilter = document.getElementById('tipFilter').value;
  const filtered  = tipFilter === 'all' ? allResults : allResults.filter(r => r.tip.includes(tipFilter));
  document.getElementById('tableBody').innerHTML = filtered.map((r, i) => {
    const sc  = r.score >= 10 ? 'score-high' : r.score >= 7 ? 'score-mid' : 'score-low';
    const tc  = r.tip.includes('1') ? 'tip1' : r.tip.includes('2') ? 'tip2' : 'tip3';
    const rc  = r.rsi > 70 ? 'rsi-hot' : r.rsi < 35 ? 'rsi-cold' : 'rsi-ok';
    const mc  = r.macd_dir === '+' ? 'macd-pos' : 'macd-neg';
    const vc  = r.vol_spike >= 3 ? '#e3b341' : r.vol_spike >= 2 ? '#58a6ff' : '#8b949e';
    const tags = r.signals.map(s => `<span class="signal-tag">${s}</span>`).join('');
    return `<tr>
      <td style="color:#8b949e">${i+1}</td>
      <td><span class="ticker-badge">${r.ticker}</span></td>
      <td><span class="score-badge ${sc}">${r.score}</span></td>
      <td><span class="tip-badge ${tc}">${r.tip}</span></td>
      <td>${r.close.toLocaleString('tr-TR')} ₺</td>
      <td class="${rc}">${r.rsi}</td>
      <td>${r.stoch_k}</td>
      <td>${r.bb_pos}%</td>
      <td>${r.vol_ratio}x</td>
      <td style="font-weight:600;color:${vc}">${r.vol_spike}x</td>
      <td class="${mc}">${r.macd_dir}</td>
      <td>${tags}</td>
    </tr>`;
  }).join('');
}

function setStatus(html) { document.getElementById('statusBar').innerHTML = html; }
document.getElementById('tipFilter').addEventListener('change', renderTable);
</script>
</body>
</html>
"""

if __name__ == "__main__":
    print("BIST Tarayici -> http://localhost:5050")
    app.run(host="0.0.0.0", port=5050, debug=False, threaded=True)
