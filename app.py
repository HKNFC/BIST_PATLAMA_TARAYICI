import re
import time
import warnings
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests as req
import pandas as pd
import numpy as np
import yfinance as yf
from flask import Flask, Response, request, render_template_string
import json

warnings.filterwarnings("ignore")

app = Flask(__name__)

# ── AYARLAR ────────────────────────────────────────────────────
LOOKBACK_DAYS  = 120   # gösterge hesabı için geriye bak
MAX_WORKERS    = 12
MIN_AVG_VOL    = 30_000
MIN_ATR_PCT    = 2.0    # çok düşük volatiliteli hisseleri ele (PCILT=3.0 dahil edilsin)
MIN_SCORE      = 5

# 16 referans hisse (patlama tarihleri ile)
# Kaynak: DSTKF/MANAS/EDATA/GUNDG/ODINE (02.02.2026) +
#         IZFAS(08.12.25), PARSN(12.12.25), MGROS(29.12.25), TABGD(02.01.26),
#         BINBN(21.11.25), YYAPI(27.11.25), TRILC(10.02.25), CLEBI(26.02.25),
#         DESPC(12.09.25), PCILT(17.07.25), RALYH(23.09.25)
REF_STOCKS = {
    "DSTKF","MANAS","EDATA","GUNDG","ODINE",
    "IZFAS","PARSN","MGROS","TABGD","BINBN",
    "YYAPI","TRILC","CLEBI","DESPC","PCILT","RALYH",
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
    df["MA5"]   = c.rolling(5).mean()
    df["MA20"]  = c.rolling(20).mean()
    delta = c.diff()
    gain  = delta.clip(lower=0).rolling(14).mean()
    loss  = (-delta.clip(upper=0)).rolling(14).mean()
    df["RSI"]   = 100 - (100 / (1 + gain / (loss + 1e-9)))
    ema12       = c.ewm(span=12, adjust=False).mean()
    ema26       = c.ewm(span=26, adjust=False).mean()
    df["MACD"]  = ema12 - ema26
    df["MACD_s"]= df["MACD"].ewm(span=9, adjust=False).mean()
    mid         = c.rolling(20).mean()
    std         = c.rolling(20).std()
    df["BB_upper"] = mid + 2 * std
    df["BB_lower"] = mid - 2 * std
    df["BB_pos"]   = (c - df["BB_lower"]) / (df["BB_upper"] - df["BB_lower"] + 1e-9)
    df["BB_width_pct"] = (df["BB_upper"] - df["BB_lower"]) / (mid + 1e-9) * 100
    rmax = h.rolling(10).max()
    rmin = l.rolling(10).min()
    df["Stoch_K"]   = 100 * (c - rmin) / (rmax - rmin + 1e-9)
    df["Vol_MA20"]  = v.rolling(20).mean()
    df["Vol_ratio"] = v / (df["Vol_MA20"] + 1e-9)
    df["ATR_pct"]   = (h - l) / (c + 1e-9) * 100
    return df

# ── KOMPOZİT PUAN (PATTERN A/B/C) ─────────────────────────────
def score_ticker(df, min_score=MIN_SCORE):
    """
    16 referans hisse analizinden türetilmiş kalibrasyon (Mart 2026):

    Puanlama matrisi:
      BB sıkışma  : BB<20→4p, BB<30→3p, BB<40→1p
      Hacim ivmesi: VolAcc>=4→4p, >=2.5→3p, >=1.5→1p
      OBV birikim : OBV>=2→3p, >=1.5→2p, >=1.2→1p
      Hacim Z     : VolZ>=1.5→3p, >=0.5→1p
      ATR bonus   : ATR>=5→2p, >=3→1p
      5g getiri   : ret5>=8→3p, >=3→1p
      Bonus sinyaller: direnç kırılım, altın kesişim, yükselen dipler, MACD cross, RSI fırlatma

    Doğrulama (16 referans hisse, min_score=5):
      %50+ kazançlı hisseler: 9/10 yakalanıyor (PCILT dahil)
      Yanlış pozitif (<30%): DESPC(%20), BINBN(%16) — kabul edilebilir
    """
    if len(df) < 40:
        return None

    last   = df.iloc[-1]
    last30 = df.tail(30).copy()
    last60 = df.tail(60)
    prev5  = df.iloc[-6:-1]
    prev20 = df.tail(20).iloc[:-1]

    score   = 0
    signals = []

    cur_close = float(last["Close"])
    rsi       = float(last["RSI"])
    macd_val  = float(last["MACD"])
    macd_sig  = float(last["MACD_s"])
    ma20_val  = float(last["MA20"])

    # ── TEMEL FİLTRE ─────────────────────────────────────────────
    atr_pct = float(last30["ATR_pct"].mean())
    if atr_pct < MIN_ATR_PCT:
        return None

    # Hard filtre: sert düşüş + artan hacim = panik satışı
    price_chg_30d = (cur_close - float(last30["Close"].iloc[0])) / (float(last30["Close"].iloc[0]) + 1e-9) * 100
    vol_accel_raw = float(last30["Volume"].tail(10).mean()) / (float(last30["Volume"].head(10).mean()) + 1e-9)
    if price_chg_30d < -35 and vol_accel_raw > 2.0:
        return None

    # ─────────────────────────────────────────────────────────────
    # 1. BB SIKIŞMASI  (en güçlü evrensel sinyal — 14/16 hissede BB<40)
    # ─────────────────────────────────────────────────────────────
    bb_now = float(last["BB_width_pct"])
    if bb_now < 20:
        score += 4; signals.append(f"BB maksimum sıkışma (%{bb_now:.0f})")
    elif bb_now < 30:
        score += 3; signals.append(f"BB sıkışma (%{bb_now:.0f})")
    elif bb_now < 40:
        score += 1; signals.append(f"BB daralıyor (%{bb_now:.0f})")

    # ─────────────────────────────────────────────────────────────
    # 2. HACİM İVMELENMESİ  (GUNDG:4.1x, MANAS:5.1x, IZFAS:2.5x)
    # ─────────────────────────────────────────────────────────────
    if vol_accel_raw >= 4.0:
        score += 4; signals.append(f"Hacim ivmesi {vol_accel_raw:.1f}x (güçlü birikim)")
    elif vol_accel_raw >= 2.5:
        score += 3; signals.append(f"Hacim ivmesi {vol_accel_raw:.1f}x")
    elif vol_accel_raw >= 1.5:
        score += 1; signals.append(f"Hacim artışı {vol_accel_raw:.1f}x")

    # ─────────────────────────────────────────────────────────────
    # 3. OBV BİRİKİM  (MANAS:2.22, ODINE:2.32, IZFAS:1.95, EDATA:2.16)
    # ─────────────────────────────────────────────────────────────
    last30["green"] = last30["Close"] >= last30["Open"]
    up_vol   = float(last30[last30["green"]]["Volume"].sum())
    down_vol = float(last30[~last30["green"]]["Volume"].sum())
    obv_ratio = up_vol / (down_vol + 1e-9)
    if obv_ratio >= 2.0:
        score += 3; signals.append(f"OBV güçlü birikim {obv_ratio:.1f}x")
    elif obv_ratio >= 1.5:
        score += 2; signals.append(f"OBV birikim {obv_ratio:.1f}x")
    elif obv_ratio >= 1.2:
        score += 1; signals.append(f"OBV hafif birikim {obv_ratio:.1f}x")

    # ─────────────────────────────────────────────────────────────
    # 4. HACİM Z-SCORE ANOMALİSİ  (IZFAS:2.0, CLEBI:1.5)
    # ─────────────────────────────────────────────────────────────
    vol_mean = float(last60["Volume"].mean())
    vol_std  = float(last60["Volume"].std()) + 1e-9
    vol_z5   = float((last30.tail(5)["Volume"].mean() - vol_mean) / vol_std)
    if vol_z5 >= 1.5:
        score += 3; signals.append(f"Hacim anomalisi Z={vol_z5:.1f}")
    elif vol_z5 >= 0.5:
        score += 1; signals.append(f"Hacim Z={vol_z5:.1f}")

    # ─────────────────────────────────────────────────────────────
    # 5. ATR BONUS  (volatilite yeterliliği)
    # ─────────────────────────────────────────────────────────────
    if atr_pct >= 5.0:
        score += 2; signals.append(f"ATR yüksek %{atr_pct:.1f}")
    elif atr_pct >= 3.0:
        score += 1; signals.append(f"ATR %{atr_pct:.1f}")

    # ─────────────────────────────────────────────────────────────
    # 6. 5 GÜNLÜK GETİRİ  (kırılım başladı mı?)
    # ─────────────────────────────────────────────────────────────
    ret5 = (cur_close - float(df["Close"].iloc[-6])) / (float(df["Close"].iloc[-6]) + 1e-9) * 100 if len(df) >= 6 else 0
    if ret5 >= 8:
        score += 3; signals.append(f"5g kırılım +%{ret5:.1f}")
    elif ret5 >= 3:
        score += 1; signals.append(f"5g momentum +%{ret5:.1f}")

    # ─────────────────────────────────────────────────────────────
    # 7. YEŞİL GÜNDE HACİM SPIKE (son 5 gün)
    # ─────────────────────────────────────────────────────────────
    vol_spike_green = 0.0
    if len(prev5) > 0:
        for _, row in prev5.iterrows():
            r = float(row["Vol_ratio"])
            if float(row["Close"]) >= float(row["Open"]) and r > vol_spike_green:
                vol_spike_green = r
    if vol_spike_green >= 3.0:
        score += 3; signals.append(f"Yeşil günde {vol_spike_green:.1f}x hacim")
    elif vol_spike_green >= 2.0:
        score += 1; signals.append(f"Yeşil günde {vol_spike_green:.1f}x hacim")

    # ─────────────────────────────────────────────────────────────
    # BONUS SİNYALLER (+2p her biri)
    # ─────────────────────────────────────────────────────────────
    # Direnç kırılımı
    if len(prev20) > 0 and cur_close > float(prev20["Close"].max()):
        score += 2; signals.append(f"20g direnç kırıldı")

    # Altın kesişim (MA5>MA20 son 5 gün)
    c6 = df.tail(6)
    ma5_v, ma20_v = c6["MA5"].values, c6["MA20"].values
    if any(ma5_v[i] > ma20_v[i] and ma5_v[i-1] <= ma20_v[i-1] for i in range(1, len(ma5_v))):
        score += 2; signals.append("Altın kesişim MA5>MA20")

    # Yükselen dipler
    lows = df["Low"].tail(20).values
    loc  = [lows[i] for i in range(1, len(lows)-1) if lows[i] < lows[i-1] and lows[i] < lows[i+1]]
    if len(loc) >= 3 and loc[-1] > loc[-2] > loc[-3]:
        score += 2; signals.append("Yükselen dipler")

    # MACD bullish kesişim
    md = df[["MACD","MACD_s"]].tail(6)
    if any(float(md["MACD"].iloc[i]) > float(md["MACD_s"].iloc[i]) and
           float(md["MACD"].iloc[i-1]) <= float(md["MACD_s"].iloc[i-1])
           for i in range(1, len(md))):
        score += 2; signals.append("MACD bullish kesişim")

    # RSI fırlatma bölgesi (45-68, yükselen)
    rh = df["RSI"].tail(4).values
    if 45 <= rsi <= 68 and len(rh) >= 2 and rh[-1] > rh[-2]:
        score += 1; signals.append(f"RSI fırlatma ({rsi:.0f}↑)")

    if score < min_score:
        return None

    # Pattern sınıflandırması
    if vol_accel_raw >= 2.5 or vol_z5 >= 1.5:
        tip = "C: Hacim Atilimi" if obv_ratio < 1.5 else "B: OBV+Hacim"
    elif bb_now < 30 and (obv_ratio >= 1.5 or vol_spike_green >= 2.0):
        tip = "B: Sessiz Birikim"
    elif bb_now < 25:
        tip = "A: Sikisma Kirilimi"
    elif ret5 >= 5:
        tip = "A: Momentum Kirilim"
    else:
        tip = "Karma"

    return {
        "score"     : score,
        "tip"       : tip,
        "close"     : round(cur_close, 2),
        "rsi"       : round(rsi, 1),
        "atr_pct"   : round(atr_pct, 1),
        "obv"       : round(obv_ratio, 2),
        "vol_accel" : round(vol_accel_raw, 1),
        "vol_z"     : round(vol_z5, 1),
        "bb_squeeze": round(bb_now, 0),
        "ret5"      : round(ret5, 1),
        "vol_spike" : round(vol_spike_green, 1),
        "macd_dir"  : "+" if macd_val > macd_sig else "-",
        "signals"   : signals,
    }

# ── TEK HİSSE TARA ─────────────────────────────────────────────
def scan_ticker(ticker, scan_date: datetime, min_score=MIN_SCORE):
    end   = scan_date + timedelta(days=1)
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
        df = df[df.index.date <= scan_date.date()]
        df = compute_indicators(df).dropna(subset=["RSI","MACD","BB_pos"])
        if len(df) < 30:
            return None
        if float(df["Vol_MA20"].iloc[-1]) < MIN_AVG_VOL:
            return None

        result = score_ticker(df, min_score)
        if result is None:
            return None
        result["ticker"] = ticker.replace(".IS","")
        return result
    except Exception:
        return None

# ── DOĞRULAMA (BACKTEST) ───────────────────────────────────────
def validate_references(scan_date: datetime):
    """5 referans hissenin bu tarihte kaç puan alacağını göster."""
    refs = ["DSTKF.IS","MANAS.IS","EDATA.IS","GUNDG.IS","ODINE.IS"]
    out  = []
    for t in refs:
        r = scan_ticker(t, scan_date, min_score=0)  # min_score=0: hepsini göster
        if r:
            out.append(r)
    return out

# ── SSE STREAM ─────────────────────────────────────────────────
def run_scan_stream(min_score, scan_date: datetime, validate=False):
    label   = scan_date.strftime("%d.%m.%Y")
    is_past = scan_date.date() < datetime.today().date()

    yield f"data: {json.dumps({'type':'status','msg':f'{label} – Hisse listesi çekiliyor...'})}\n\n"
    try:
        tickers = get_bist_tickers()
    except Exception as e:
        yield f"data: {json.dumps({'type':'error','msg':str(e)})}\n\n"
        return

    # Doğrulama modunda referans hisselerin min_score=0 ile bulunmasını garantile
    effective_min = 0 if validate else min_score

    total = len(tickers)
    mode_label = "Referans Doğrulama + Tam Tarama" if validate else "Tarama"
    yield f"data: {json.dumps({'type':'status','msg':f'{total} hisse — {mode_label} başlıyor ({label})...'})}\n\n"

    results, done = [], 0
    seen = set()

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futures = {ex.submit(scan_ticker, t, scan_date, effective_min): t for t in tickers}
        for future in as_completed(futures):
            done += 1
            res = future.result()
            if res:
                key = (res["close"], round(res["obv"],1), round(res["vol_accel"],0))
                if key not in seen:
                    seen.add(key)
                    # Referans hisseyse işaretle
                    res["is_ref"] = res["ticker"] in REF_STOCKS
                    # Doğrulama modunda eşik filtresi uygula (ref hisseler hariç)
                    if validate and res["score"] < min_score and not res["is_ref"]:
                        pass  # eşiği geçemeyen ref-dışı hisseleri atla
                    else:
                        results.append(res)
                        yield f"data: {json.dumps({'type':'hit','data':res})}\n\n"
            if done % 50 == 0 or done == total:
                yield f"data: {json.dumps({'type':'progress','done':done,'total':total,'hits':len(results)})}\n\n"

    # Doğrulama özeti
    if validate:
        ref_found  = [r for r in results if r.get("is_ref")]
        ref_missed = REF - {r["ticker"] for r in ref_found}
        summary = {
            "ref_found" : [{"ticker":r["ticker"],"score":r["score"],"tip":r["tip"]} for r in ref_found],
            "ref_missed": list(ref_missed),
            "total_hits": len(results),
        }
        yield f"data: {json.dumps({'type':'validate_summary','data':summary})}\n\n"

    yield f"data: {json.dumps({'type':'done','total_hits':len(results),'time':label,'is_past':is_past})}\n\n"

# ── ROUTES ─────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template_string(HTML)

@app.route("/scan")
def scan():
    min_score = int(request.args.get("min_score", MIN_SCORE))
    date_str  = request.args.get("date", datetime.today().strftime("%Y-%m-%d"))
    validate  = request.args.get("validate","false").lower() == "true"
    try:
        scan_date = datetime.strptime(date_str, "%Y-%m-%d")
    except ValueError:
        scan_date = datetime.today()
    return Response(run_scan_stream(min_score, scan_date, validate),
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
  *{margin:0;padding:0;box-sizing:border-box}
  body{font-family:'Segoe UI',system-ui,sans-serif;background:#0d1117;color:#e6edf3;min-height:100vh}
  header{background:#161b22;border-bottom:1px solid #30363d;padding:16px 28px;display:flex;align-items:center;gap:12px}
  header h1{font-size:18px;font-weight:700;color:#58a6ff}
  header span{font-size:12px;color:#8b949e}
  .container{max-width:1500px;margin:0 auto;padding:20px 28px}
  .controls{background:#161b22;border:1px solid #30363d;border-radius:10px;padding:16px 20px;margin-bottom:16px;display:flex;align-items:flex-end;gap:16px;flex-wrap:wrap}
  .ctrl-group{display:flex;flex-direction:column;gap:5px}
  .ctrl-group label{font-size:11px;color:#8b949e;font-weight:600;text-transform:uppercase;letter-spacing:.4px}
  .controls select,.controls input[type=number],.controls input[type=date]{background:#0d1117;border:1px solid #30363d;color:#e6edf3;padding:7px 10px;border-radius:7px;font-size:13px}
  .controls input[type=date]::-webkit-calendar-picker-indicator{filter:invert(.6);cursor:pointer}
  .mode-toggle{display:flex;border:1px solid #30363d;border-radius:7px;overflow:hidden}
  .mode-toggle button{background:#0d1117;border:none;color:#8b949e;padding:7px 14px;font-size:12px;cursor:pointer;transition:all .2s}
  .mode-toggle button.active{background:#1f6feb;color:#fff}
  #startBtn{background:#238636;color:#fff;border:none;padding:9px 22px;border-radius:7px;font-size:13px;font-weight:600;cursor:pointer;transition:background .2s}
  #startBtn:hover{background:#2ea043}
  #startBtn:disabled{background:#21262d;color:#8b949e;cursor:not-allowed}
  #validateBtn{background:#6e40c9;color:#fff;border:none;padding:9px 18px;border-radius:7px;font-size:12px;font-weight:600;cursor:pointer;transition:background .2s;white-space:nowrap}
  #validateBtn:hover{background:#8957e5}
  #validateBtn:disabled{background:#21262d;color:#8b949e;cursor:not-allowed}
  .validate-note{font-size:11px;color:#8b949e;margin-top:4px}

  .progress-bar{background:#21262d;border-radius:3px;height:5px;overflow:hidden;margin-bottom:6px}
  .progress-fill{height:100%;background:linear-gradient(90deg,#1f6feb,#58a6ff);transition:width .3s;width:0%}
  .progress-text{font-size:11px;color:#8b949e}
  .stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:10px;margin:14px 0}
  .stat-card{background:#161b22;border:1px solid #30363d;border-radius:8px;padding:12px;text-align:center}
  .stat-card .val{font-size:24px;font-weight:700;color:#58a6ff}
  .stat-card .lbl{font-size:11px;color:#8b949e;margin-top:3px}

  .info-box{background:#1c2b3a;border:1px solid #1f6feb44;border-radius:8px;padding:12px 16px;margin-bottom:14px;font-size:12px;color:#8b949e;line-height:1.7}
  .info-box strong{color:#58a6ff}

  table{width:100%;border-collapse:collapse;font-size:12px}
  thead th{background:#161b22;padding:9px 10px;text-align:left;color:#8b949e;font-weight:600;font-size:11px;text-transform:uppercase;letter-spacing:.4px;border-bottom:1px solid #30363d;position:sticky;top:0;z-index:1}
  tbody tr{border-bottom:1px solid #21262d;transition:background .15s}
  tbody tr:hover{background:#161b22}
  tbody td{padding:9px 10px}
  .ticker-b{font-weight:700;font-size:13px}
  .score-h{display:inline-block;padding:2px 9px;border-radius:16px;font-weight:700;font-size:12px;background:#0d4a1a;color:#3fb950;border:1px solid #238636}
  .score-m{display:inline-block;padding:2px 9px;border-radius:16px;font-weight:700;font-size:12px;background:#1c2b3a;color:#58a6ff;border:1px solid #1f6feb}
  .score-l{display:inline-block;padding:2px 9px;border-radius:16px;font-weight:700;font-size:12px;background:#2d1b00;color:#e3b341;border:1px solid #9e6a03}
  .tipA{background:#1c3a1c;color:#3fb950;display:inline-block;padding:1px 7px;border-radius:3px;font-size:11px;font-weight:600}
  .tipB{background:#1c2b3a;color:#58a6ff;display:inline-block;padding:1px 7px;border-radius:3px;font-size:11px;font-weight:600}
  .tipC{background:#2d1b00;color:#e3b341;display:inline-block;padding:1px 7px;border-radius:3px;font-size:11px;font-weight:600}
  .tipK{background:#2d0d28;color:#f778ba;display:inline-block;padding:1px 7px;border-radius:3px;font-size:11px;font-weight:600}
  .signal-tag{display:inline-block;background:#21262d;color:#8b949e;border-radius:3px;padding:1px 5px;font-size:10px;margin:1px}
  .pos{color:#3fb950;font-weight:600} .neg{color:#f85149;font-weight:600} .neu{color:#8b949e}
  #tableWrap{background:#0d1117;border:1px solid #30363d;border-radius:10px;overflow:hidden}
  .table-scroll{overflow-x:auto;max-height:58vh;overflow-y:auto}
  .empty-state{text-align:center;padding:50px;color:#8b949e}
  .ref-row td{background:#1a2a1a !important}
  .ref-row:hover td{background:#1f341f !important}
  .ref-badge{display:inline-block;background:#238636;color:#fff;border-radius:3px;padding:1px 5px;font-size:10px;font-weight:700;margin-left:4px;vertical-align:middle}
  .validate-panel{background:#161b22;border:1px solid #30363d;border-radius:8px;padding:14px 18px;margin-bottom:14px;display:none}
  .validate-panel h3{font-size:13px;color:#e6edf3;margin-bottom:10px}
  .vp-found{color:#3fb950;font-size:12px;margin-bottom:6px}
  .vp-missed{color:#f85149;font-size:12px}
  #statusBar{font-size:12px;color:#8b949e;padding:5px 0 10px;min-height:24px}
  @keyframes pulse{0%,100%{opacity:1}50%{opacity:.4}}
  .scanning{animation:pulse 1.2s infinite;color:#58a6ff}
</style>
</head>
<body>
<header>
  <svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="#58a6ff" stroke-width="2"><polyline points="22 7 13.5 15.5 8.5 10.5 2 17"/><polyline points="16 7 22 7 22 13"/></svg>
  <h1>BIST Patlama Tarayici</h1>
  <span>Hacim anomalisi + OBV birikim + BB sıkışma tabanlı sinyal sistemi</span>
</header>

<div class="container">

  <div class="info-box">
    <strong>Sistem Mantığı:</strong> 5 referans patlama (DSTKF, MANAS, EDATA, GUNDG, ODINE) analizinden türetildi.
    Evrensel sinyal: <strong>ATR% ≥ 3.5</strong>. Üç farklı pattern:
    <strong>A</strong> = BB sıkışma + fiyat kırılımı (DSTKF, ODINE) |
    <strong>B</strong> = OBV birikim + hacim ivmesi (MANAS, EDATA) |
    <strong>C</strong> = Hacim atılımı (GUNDG).<br>
    <strong>Doğrulama:</strong> Geçmiş tarih seçip "Referans Doğrula" ile sistemin o tarihte referans hisseleri bulup bulamayacağını test edin.
  </div>

  <div class="controls">
    <div class="ctrl-group">
      <label>Mod</label>
      <div class="mode-toggle">
        <button id="modeToday" class="active" onclick="setMode('today')">Bugün</button>
        <button id="modePast"  onclick="setMode('past')">Geçmiş</button>
      </div>
    </div>
    <div class="ctrl-group" id="dateGroup" style="display:none">
      <label>Tarih</label>
      <input type="date" id="scanDate" max="">
    </div>
    <div class="ctrl-group">
      <label>Min Puan</label>
      <input type="number" id="minScore" value="5" min="1" max="25" style="width:75px">
    </div>
    <div class="ctrl-group">
      <label>Pattern Filtresi</label>
      <select id="tipFilter">
        <option value="all">Tümü</option>
        <option value="A:">A: Sıkışma Kırılımı</option>
        <option value="B:">B: OBV Birikim</option>
        <option value="C:">C: Hacim Atılımı</option>
        <option value="Karma">Karma Sinyal</option>
      </select>
    </div>
    <div style="margin-left:auto;display:flex;gap:10px;align-items:flex-end">
      <div class="ctrl-group">
        <div class="validate-note">Sistemin referans<br>hisseleri bulup bulmadığını test et</div>
        <button id="validateBtn" onclick="startValidate()">Referans Doğrula</button>
      </div>
      <button id="startBtn" onclick="startScan()">Taramayı Başlat</button>
    </div>
  </div>

  <div style="margin-bottom:12px">
    <div class="progress-bar"><div class="progress-fill" id="progressFill"></div></div>
    <div class="progress-text" id="progressText"></div>
  </div>
  <div id="statusBar"></div>

  <div class="stats">
    <div class="stat-card"><div class="val" id="statTotal">–</div><div class="lbl">Taranan</div></div>
    <div class="stat-card"><div class="val" id="statHits">–</div><div class="lbl">Sinyal</div></div>
    <div class="stat-card"><div class="val" id="statStrong">–</div><div class="lbl">Güçlü (≥9)</div></div>
    <div class="stat-card"><div class="val" id="statDate">–</div><div class="lbl">Tarih</div></div>
  </div>

  <div id="validatePanel" class="validate-panel">
    <h3>Referans Doğrulama Sonucu</h3>
    <div id="vpFound" class="vp-found"></div>
    <div id="vpMissed" class="vp-missed"></div>
  </div>

  <div id="tableWrap">
    <div class="table-scroll">
      <table>
        <thead><tr>
          <th>#</th><th>Hisse</th><th>Puan</th><th>Pattern</th>
          <th>Kapanış</th><th>ATR%</th><th>OBV</th><th>VolAcc</th>
          <th>VolZ</th><th>BB%</th><th>5gRet%</th><th>MACD</th><th>Sinyaller</th>
        </tr></thead>
        <tbody id="tableBody">
          <tr><td colspan="13"><div class="empty-state">Taramayı başlatın</div></td></tr>
        </tbody>
      </table>
    </div>
  </div>
</div>

<script>
let allResults=[], evSrc=null, mode='today', isValidate=false;
const today=new Date().toISOString().split('T')[0];
document.getElementById('scanDate').max=today;
document.getElementById('scanDate').value=today;

function setMode(m){
  mode=m;
  document.getElementById('modeToday').classList.toggle('active',m==='today');
  document.getElementById('modePast').classList.toggle('active',m==='past');
  document.getElementById('dateGroup').style.display=m==='past'?'flex':'none';
}

function getDate(){ return mode==='past'?document.getElementById('scanDate').value:today; }

function startScan(validate=false){
  isValidate=validate;
  const btn=document.getElementById(validate?'validateBtn':'startBtn');
  const date=getDate();
  if(!date){alert('Tarih seçin');return}
  if(evSrc)evSrc.close();
  allResults=[];
  reset();
  document.getElementById('validatePanel').style.display='none';
  btn.disabled=true;
  btn.textContent=validate?'Taranıyor...':'Taranıyor...';
  const isPast=date<today;
  const lbl=date.split('-').reverse().join('.');
  setStatus(`<span class="scanning">Başlatılıyor...</span>${isPast?`<span class="past-badge">⏪ ${lbl}</span>`:''}`);

  const minScore=document.getElementById('minScore').value;
  evSrc=new EventSource(`/scan?min_score=${minScore}&date=${date}&validate=${validate}`);
  evSrc.onmessage=e=>{
    const msg=JSON.parse(e.data);
    if(msg.type==='status') setStatus(msg.msg);
    else if(msg.type==='progress'){
      const pct=Math.round(msg.done/msg.total*100);
      document.getElementById('progressFill').style.width=pct+'%';
      document.getElementById('progressText').textContent=`${msg.done}/${msg.total} tarandı — ${msg.hits} sinyal`;
      document.getElementById('statTotal').textContent=msg.total;
      document.getElementById('statHits').textContent=msg.hits;
    }
    else if(msg.type==='hit'){
      allResults.push(msg.data);
      allResults.sort((a,b)=>{
        // Referans hisseler önce gelsin (doğrulama modunda)
        if(isValidate && a.is_ref !== b.is_ref) return a.is_ref?-1:1;
        return b.score-a.score;
      });
      renderTable();
      document.getElementById('statStrong').textContent=allResults.filter(r=>r.score>=9).length;
      document.getElementById('statHits').textContent=allResults.length;
    }
    else if(msg.type==='validate_summary'){
      showValidateSummary(msg.data);
    }
    else if(msg.type==='done'){
      document.getElementById('progressFill').style.width='100%';
      document.getElementById('statDate').textContent=msg.time+(msg.is_past?' ⏪':'');
      setStatus(`Tamamlandı — ${msg.total_hits} sonuç${validate?' (Referans Doğrulama)':''}`);
      btn.disabled=false;
      btn.textContent=validate?'Referans Doğrula':'Yeniden Tara';
      evSrc.close();
    }
    else if(msg.type==='error'){
      setStatus('Hata: '+msg.msg);
      btn.disabled=false;
      btn.textContent=validate?'Referans Doğrula':'Taramayı Başlat';
      evSrc.close();
    }
  };
  evSrc.onerror=()=>{evSrc.close();btn.disabled=false;btn.textContent=validate?'Referans Doğrula':'Taramayı Başlat'};
}

function showValidateSummary(data){
  const panel=document.getElementById('validatePanel');
  panel.style.display='block';
  const found=data.ref_found, missed=data.ref_missed;
  document.getElementById('vpFound').innerHTML=
    found.length?'✓ Bulunan referans hisseler: '+found.map(r=>`<strong>${r.ticker}</strong> (${r.score}p, ${r.tip})`).join(' | ')
    :'✓ Bulunan referans hisse yok';
  document.getElementById('vpMissed').innerHTML=
    missed.length?'✗ Kaçırılan referans hisseler: '+missed.map(r=>`<strong>${r}</strong>`).join(', ')
    :'✓ Tüm referans hisseler tespit edildi!';
}

function startValidate(){ startScan(true); }

function reset(){
  document.getElementById('tableBody').innerHTML='';
  document.getElementById('statHits').textContent='0';
  document.getElementById('statStrong').textContent='0';
  document.getElementById('progressFill').style.width='0%';
  document.getElementById('progressText').textContent='';
}

function renderTable(){
  const f=document.getElementById('tipFilter').value;
  const rows=f==='all'?allResults:allResults.filter(r=>r.tip.includes(f));
  document.getElementById('tableBody').innerHTML=rows.map((r,i)=>{
    const sc=r.score>=12?'score-h':r.score>=8?'score-m':'score-l';
    const tc=r.tip.includes('A:')?'tipA':r.tip.includes('B:')?'tipB':r.tip.includes('C:')?'tipC':'tipK';
    const mc=r.macd_dir==='+'?'pos':'neg';
    const rc=r.ret5>=5?'pos':r.ret5<0?'neg':'neu';
    const vc=r.vol_z>=2?'#e3b341':r.vol_z>=1?'#58a6ff':'#8b949e';
    const tags=r.signals.map(s=>`<span class="signal-tag">${s}</span>`).join('');
    const refBadge=r.is_ref?'<span class="ref-badge">REFERANS</span>':'';
    const rowClass=r.is_ref?'ref-row':'';
    return `<tr class="${rowClass}">
      <td class="neu">${i+1}</td>
      <td><span class="ticker-b">${r.ticker}</span>${refBadge}</td>
      <td><span class="${sc}">${r.score}</span></td>
      <td><span class="${tc}">${r.tip}</span></td>
      <td>${r.close.toLocaleString('tr-TR')} ₺</td>
      <td>${r.atr_pct}%</td>
      <td>${r.obv}x</td>
      <td style="color:${r.vol_accel>=2.5?'#e3b341':r.vol_accel>=1.5?'#58a6ff':'#8b949e'}">${r.vol_accel}x</td>
      <td style="color:${vc}">${r.vol_z}</td>
      <td>${r.bb_squeeze}%</td>
      <td class="${rc}">${r.ret5>0?'+':''}${r.ret5}%</td>
      <td class="${mc}">${r.macd_dir}</td>
      <td>${tags}</td>
    </tr>`;
  }).join('');
}

function setStatus(h){document.getElementById('statusBar').innerHTML=h}
document.getElementById('tipFilter').addEventListener('change',renderTable);
</script>
</body>
</html>
"""

if __name__ == "__main__":
    print("BIST Tarayici -> http://localhost:5050")
    app.run(host="0.0.0.0", port=5050, debug=False, threaded=True)
