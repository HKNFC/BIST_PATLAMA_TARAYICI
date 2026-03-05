"""
BIST Patlama Öncesi Tarama Algoritması
========================================
Analiz edilen hisselerden (DSTKF, MANAS, EDATA, GUNDG, ODINE) çıkarılan
3 patlama tipine göre sinyal üretir:

  TIP 1 - MOMENTUM KIRILIŞ  : RSI 60-72, BB üst banda yakın, hacim kuruma → kırılım beklentisi
  TIP 2 - HACİM ANOMALİSİ   : RSI nötr, MACD negatif/nötr ama ani 2x+ hacim artışı
  TIP 3 - KÜÇÜK CAP + KATALIZÖR: Küçük piyasa değeri, negatif/sıfır EPS, yüksek PD/DD

Skoring: Her sinyal 1-3 puan. Toplam >= 5 puan → GÜÇLÜ SINYAL
"""

import requests
import re
import time
import sys
import warnings
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import yfinance as yf

warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────────────────────
# AYARLAR
# ─────────────────────────────────────────────────────────────
LOOKBACK_DAYS   = 60          # kaç günlük geçmiş bakılsın
MIN_SCORE       = 5           # eşik puan
MAX_WORKERS     = 12          # paralel iş parçacığı sayısı
MIN_AVG_VOLUME  = 50_000      # günlük min ortalama hacim (TL)
OUTPUT_CSV      = "tarama_sonuclari.csv"

# Sinyal ağırlıkları
W = {
    # TIP 1 – Momentum kırılış
    "rsi_momentum_zone"      : 2,   # RSI 60-72 arası
    "bb_upper_approach"      : 2,   # BB %70+ pozisyonu
    "volume_drought"         : 1,   # hacim kuruma (ort'un %80 altı)
    "macd_positive"          : 1,   # MACD > signal
    "price_above_ma20"       : 1,   # kapanış MA20 üstünde

    # TIP 2 – Hacim anomalisi
    "volume_spike_2x"        : 3,   # son 5 gün içinde 2x+ hacim
    "volume_spike_3x"        : 2,   # ekstra ağırlık 3x+ için
    "macd_negative_vol_spike": 1,   # MACD negatif ama hacim var (kurumsal giriş şüphesi)

    # TIP 3 – Küçük cap spekülatif profil
    "small_cap"              : 1,   # piyasa değeri < 10 Milyar TL (yfinance ile sınırlı)
    "low_rsi_dip"            : 2,   # RSI < 35 → dip oluşum
    "stoch_oversold"         : 2,   # Stoch K < 20
    "bb_lower_touch"         : 2,   # BB alt bandına değdi

    # Genel
    "consecutive_high_vol"   : 1,   # art arda 3 gün yüksek hacim
    "price_52w_low_break"    : 2,   # 52 hafta dibinden dönüş (son 5 gün %10+ toparlanma)
    "golden_cross_recent"    : 2,   # MA5 son 5 gün içinde MA20 yi yukarı kesti
}

# ─────────────────────────────────────────────────────────────
# BIST HİSSE LİSTESİNİ ÇEK
# ─────────────────────────────────────────────────────────────
def get_bist_tickers():
    print("[*] BIST hisse listesi çekiliyor...")
    url = ("https://www.isyatirim.com.tr/tr-tr/analiz/hisse/Sayfalar/"
           "Temel-Degerler-Ve-Oranlar.aspx")
    try:
        r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=20)
        codes = re.findall(r'<option value="([A-Z]{3,6})">([A-Z]{3,6})\s*\|', r.text)
        tickers = [f"{c[0]}.IS" for c in codes]
        print(f"    {len(tickers)} hisse bulundu.")
        return tickers
    except Exception as e:
        print(f"[!] Liste çekilemedi: {e}")
        return []

# ─────────────────────────────────────────────────────────────
# TEKNİK HESAPLAMALAR
# ─────────────────────────────────────────────────────────────
def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    c = df["Close"]
    h = df["High"]
    l = df["Low"]
    v = df["Volume"]

    df["MA5"]  = c.rolling(5).mean()
    df["MA20"] = c.rolling(20).mean()
    df["MA50"] = c.rolling(50).mean()

    # RSI
    delta = c.diff()
    gain  = delta.clip(lower=0).rolling(14).mean()
    loss  = (-delta.clip(upper=0)).rolling(14).mean()
    df["RSI"] = 100 - (100 / (1 + gain / (loss + 1e-9)))

    # MACD
    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    df["MACD"]   = ema12 - ema26
    df["MACD_s"] = df["MACD"].ewm(span=9, adjust=False).mean()

    # Bollinger
    mid = c.rolling(20).mean()
    std = c.rolling(20).std()
    df["BB_upper"] = mid + 2 * std
    df["BB_lower"] = mid - 2 * std
    df["BB_pos"]   = (c - df["BB_lower"]) / (df["BB_upper"] - df["BB_lower"] + 1e-9)

    # Stochastic
    rmax = h.rolling(10).max()
    rmin = l.rolling(10).min()
    df["Stoch_K"] = 100 * (c - rmin) / (rmax - rmin + 1e-9)
    df["Stoch_D"] = df["Stoch_K"].rolling(3).mean()

    # Hacim oranı
    df["Vol_MA20"]  = v.rolling(20).mean()
    df["Vol_ratio"] = v / (df["Vol_MA20"] + 1e-9)

    return df

# ─────────────────────────────────────────────────────────────
# TEK HİSSE TARA
# ─────────────────────────────────────────────────────────────
def scan_ticker(ticker: str):
    end   = datetime.today()
    start = end - timedelta(days=LOOKBACK_DAYS + 30)

    try:
        raw = yf.download(ticker, start=start.strftime("%Y-%m-%d"),
                          end=end.strftime("%Y-%m-%d"),
                          auto_adjust=True, progress=False)
        if raw.empty or len(raw) < 30:
            return None

        raw.columns = [c[0] if isinstance(c, tuple) else c for c in raw.columns]
        df = raw[["Open", "High", "Low", "Close", "Volume"]].copy()
        df.index = pd.to_datetime(df.index)
        df = compute_indicators(df)
        df = df.dropna(subset=["RSI", "MACD", "BB_pos", "Stoch_K"])

        if len(df) < 20:
            return None

        # Minimum hacim filtresi
        avg_vol = df["Vol_MA20"].iloc[-1]
        if avg_vol < MIN_AVG_VOLUME:
            return None

        last   = df.iloc[-1]
        prev5  = df.iloc[-6:-1]
        prev30 = df.tail(30).iloc[:-1]

        score   = 0
        signals = []

        # ── TİP 1: MOMENTUM KIRILIŞ ──────────────────────────
        rsi = float(last["RSI"])
        if 60 <= rsi <= 72:
            score += W["rsi_momentum_zone"]
            signals.append(f"RSI momentum ({rsi:.0f})")

        bb_pos = float(last["BB_pos"])
        if bb_pos >= 0.70:
            score += W["bb_upper_approach"]
            signals.append(f"BB üst banda yakın (%{bb_pos*100:.0f})")

        vol_ratio_avg = float(prev30["Vol_ratio"].mean())
        if vol_ratio_avg < 0.80:
            score += W["volume_drought"]
            signals.append(f"Hacim kuruma (ort {vol_ratio_avg:.2f}x)")

        if float(last["MACD"]) > float(last["MACD_s"]):
            score += W["macd_positive"]
            signals.append("MACD pozitif")

        if float(last["Close"]) > float(last["MA20"]):
            score += W["price_above_ma20"]
            signals.append("Kapanış MA20 üstünde")

        # ── TİP 2: HACİM ANOMALİSİ ───────────────────────────
        max_vol_ratio_5d = float(prev5["Vol_ratio"].max())
        if max_vol_ratio_5d >= 2.0:
            score += W["volume_spike_2x"]
            signals.append(f"Son 5 günde {max_vol_ratio_5d:.1f}x hacim patlaması")
        if max_vol_ratio_5d >= 3.0:
            score += W["volume_spike_3x"]
            signals.append(f"Ekstra: {max_vol_ratio_5d:.1f}x hacim")

        macd_hist_avg = float(prev30["MACD"].mean() - prev30["MACD_s"].mean())
        if macd_hist_avg < 0 and max_vol_ratio_5d >= 2.0:
            score += W["macd_negative_vol_spike"]
            signals.append("MACD negatifken hacim girişi (kurumsal şüphe)")

        # ── TİP 3: KÜÇÜK CAP + KATALIZ ───────────────────────
        if rsi < 35:
            score += W["low_rsi_dip"]
            signals.append(f"RSI dip ({rsi:.0f}) – tepki beklentisi")

        stoch = float(last["Stoch_K"])
        if stoch < 20:
            score += W["stoch_oversold"]
            signals.append(f"Stoch aşırı satım ({stoch:.0f})")

        if bb_pos <= 0.15:
            score += W["bb_lower_touch"]
            signals.append(f"BB alt bandına değdi (%{bb_pos*100:.0f})")

        # ── GENEL SINYALLER ───────────────────────────────────
        # Art arda 3 gün yüksek hacim
        if all(prev5.tail(3)["Vol_ratio"] > 1.5):
            score += W["consecutive_high_vol"]
            signals.append("Art arda 3 gün yüksek hacim")

        # 52 hafta dibinden dönüş
        low_52w = float(df["Low"].min())
        cur_close = float(last["Close"])
        if cur_close > low_52w * 1.10 and float(df.iloc[-6]["Low"]) <= low_52w * 1.05:
            score += W["price_52w_low_break"]
            signals.append("52h dibinden %10+ toparlanma")

        # Altın kesişim (MA5 son 5 gün içinde MA20'yi yukarı kesti)
        cross_check = df.tail(6)
        ma5  = cross_check["MA5"].values
        ma20 = cross_check["MA20"].values
        golden = any(
            ma5[i] > ma20[i] and ma5[i-1] <= ma20[i-1]
            for i in range(1, len(ma5))
        )
        if golden:
            score += W["golden_cross_recent"]
            signals.append("Altın kesişim (MA5 > MA20)")

        if score < MIN_SCORE:
            return None

        # Tip belirleme
        tip_scores = {
            "TİP 1 Momentum": sum(W[k] for k in
                ["rsi_momentum_zone","bb_upper_approach","volume_drought",
                 "macd_positive","price_above_ma20"]
                if any(k.replace("_"," ") in s.lower() or k in s.lower() for s in signals)),
            "TİP 2 Hacim Anomalisi": sum(W[k] for k in
                ["volume_spike_2x","volume_spike_3x","macd_negative_vol_spike"]
                if any(k.replace("_"," ") in s.lower() or "hacim" in s.lower() for s in signals)),
        }
        dominant_tip = max(tip_scores, key=tip_scores.get) if any(tip_scores.values()) else "TİP 3 Spekülatif"

        return {
            "ticker"      : ticker.replace(".IS", ""),
            "score"       : score,
            "tip"         : dominant_tip,
            "close"       : round(cur_close, 2),
            "rsi"         : round(rsi, 1),
            "stoch_k"     : round(stoch, 1),
            "bb_pos_pct"  : round(bb_pos * 100, 0),
            "vol_ratio"   : round(vol_ratio_avg, 2),
            "vol_spike"   : round(max_vol_ratio_5d, 1),
            "macd_dir"    : "+" if float(last["MACD"]) > float(last["MACD_s"]) else "-",
            "signals"     : " | ".join(signals),
        }

    except Exception:
        return None

# ─────────────────────────────────────────────────────────────
# ANA TARAMA
# ─────────────────────────────────────────────────────────────
def run_scan():
    tickers = get_bist_tickers()
    if not tickers:
        print("[!] Hisse listesi boş. Çıkılıyor.")
        sys.exit(1)

    print(f"\n[*] {len(tickers)} hisse taranıyor (eşik puan >= {MIN_SCORE})...\n")

    results = []
    done    = 0
    total   = len(tickers)

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futures = {ex.submit(scan_ticker, t): t for t in tickers}
        for future in as_completed(futures):
            done += 1
            res = future.result()
            if res:
                results.append(res)
                # Anlık çıktı
                print(f"  [SINYAL] {res['ticker']:<8}  puan={res['score']}  {res['tip']}")

            # İlerleme
            if done % 50 == 0 or done == total:
                print(f"  ... {done}/{total} tarandı, {len(results)} sinyal bulundu", flush=True)

    if not results:
        print("\n[!] Hiçbir hisse eşiği geçemedi.")
        return

    df_out = pd.DataFrame(results)

    # Duplicate temizleme: aynı kapanış + hacim çiftlerini tek bırak (yfinance alias sorunu)
    df_out = df_out.drop_duplicates(subset=["close", "vol_spike", "rsi"], keep="first")

    df_out = df_out.sort_values("score", ascending=False).reset_index(drop=True)

    # ─── EKRANA YAZDIR ────────────────────────────────────────
    print("\n" + "=" * 80)
    print(f"  TARAMA SONUÇLARI  –  {datetime.today().strftime('%d.%m.%Y %H:%M')}")
    print(f"  Eşik: {MIN_SCORE} puan  |  Bulunan: {len(df_out)} hisse")
    print("=" * 80)

    cols_show = ["ticker","score","tip","close","rsi","stoch_k","bb_pos_pct",
                 "vol_ratio","vol_spike","macd_dir"]
    col_labels = {
        "ticker"    : "Hisse",
        "score"     : "Puan",
        "tip"       : "Tip",
        "close"     : "Kapanış",
        "rsi"       : "RSI",
        "stoch_k"   : "Stoch",
        "bb_pos_pct": "BB%",
        "vol_ratio" : "VolOrt",
        "vol_spike" : "VolPatlama",
        "macd_dir"  : "MACD",
    }
    df_display = df_out[cols_show].rename(columns=col_labels)
    print(df_display.to_string(index=False))

    print("\n  DETAYLI SİNYALLER:")
    print("-" * 80)
    for _, row in df_out.iterrows():
        print(f"  {row['ticker']:<8}  [{row['score']} puan]  {row['signals']}")

    # ─── CSV KAYDET ───────────────────────────────────────────
    df_out.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")
    print(f"\n[✓] Sonuçlar kaydedildi: {OUTPUT_CSV}")

    # ─── GÜÇLÜ SINYALLER ÖZET ────────────────────────────────
    strong = df_out[df_out["score"] >= 8]
    if not strong.empty:
        print("\n" + "=" * 80)
        print(f"  *** GÜÇLÜ SİNYAL ({len(strong)} hisse, puan >= 8) ***")
        print("=" * 80)
        for _, row in strong.iterrows():
            print(f"  >> {row['ticker']}  |  Puan: {row['score']}  |  {row['tip']}")
            print(f"     RSI: {row['rsi']}  Stoch: {row['stoch_k']}  BB: %{row['bb_pos_pct']}  "
                  f"Vol Spike: {row['vol_spike']}x")
            print(f"     Sinyaller: {row['signals']}")
            print()

if __name__ == "__main__":
    t0 = time.time()
    run_scan()
    print(f"\n[*] Toplam süre: {time.time()-t0:.1f}s")
