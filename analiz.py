import yfinance as yf
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

tickers = {
    "DSTKF": "DSTKF.IS",
    "MANAS": "MANAS.IS",
    "EDATA": "EDATA.IS",
    "GUNDG": "GUNDG.IS",
    "ODINE": "ODINE.IS"
}

start = "2025-10-01"
end = "2026-03-05"
blast_date = "2026-02-02"

results = {}

for name, ticker in tickers.items():
    print(f"\n{'='*60}")
    print(f"  {name} ({ticker})")
    print('='*60)
    
    df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
    
    if df.empty:
        print("  [!] Veri alinamadi.")
        continue

    df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]
    df = df[['Open','High','Low','Close','Volume']].copy()
    df.index = pd.to_datetime(df.index)
    
    pre = df[df.index < blast_date]
    post = df[df.index >= blast_date]
    
    if pre.empty or post.empty:
        print("  [!] Yeterli veri yok.")
        continue

    blast_start_price = pre['Close'].iloc[-1]
    blast_peak_price = post['High'].max()
    blast_peak_date = post['High'].idxmax()
    pct_gain = (blast_peak_price - blast_start_price) / blast_start_price * 100

    print(f"\n  FIYAT HAREKETI:")
    print(f"    02.02.2026 oncesi son kapani  : {blast_start_price:.2f} TL")
    print(f"    Patlama sonrasi zirve         : {blast_peak_price:.2f} TL  ({blast_peak_date.date()})")
    print(f"    Yukseli orani                 : %{pct_gain:.1f}")

    df['MA5']  = df['Close'].rolling(5).mean()
    df['MA20'] = df['Close'].rolling(20).mean()
    df['MA50'] = df['Close'].rolling(50).mean()

    delta = df['Close'].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(14).mean()
    avg_loss = loss.rolling(14).mean()
    rs = avg_gain / avg_loss
    df['RSI'] = 100 - (100 / (1 + rs))

    df['BB_mid'] = df['Close'].rolling(20).mean()
    df['BB_std'] = df['Close'].rolling(20).std()
    df['BB_upper'] = df['BB_mid'] + 2 * df['BB_std']
    df['BB_lower'] = df['BB_mid'] - 2 * df['BB_std']

    df['Vol_MA20'] = df['Volume'].rolling(20).mean()
    df['Vol_ratio'] = df['Volume'] / df['Vol_MA20']

    df['EMA12'] = df['Close'].ewm(span=12, adjust=False).mean()
    df['EMA26'] = df['Close'].ewm(span=26, adjust=False).mean()
    df['MACD']  = df['EMA12'] - df['EMA26']
    df['MACD_signal'] = df['MACD'].ewm(span=9, adjust=False).mean()

    window = 10
    roll_max = df['High'].rolling(window).max()
    roll_min = df['Low'].rolling(window).min()
    df['Stoch_K'] = 100 * (df['Close'] - roll_min) / (roll_max - roll_min + 1e-9)
    df['Stoch_D'] = df['Stoch_K'].rolling(3).mean()

    pre_30 = df[df.index < blast_date].tail(30)
    blast_day_window = post.head(10)

    print(f"\n  PATLAMA ONCESI 30 GUN TEKNIK DURUM (ort):")
    rsi_pre = pre_30['RSI'].mean()
    macd_pre = pre_30['MACD'].mean()
    macd_sig_pre = pre_30['MACD_signal'].mean()
    vol_ratio_pre = pre_30['Vol_ratio'].mean()
    stoch_pre = pre_30['Stoch_K'].mean()
    bb_pos_pre = ((pre_30['Close'] - pre_30['BB_lower']) / (pre_30['BB_upper'] - pre_30['BB_lower'] + 1e-9)).mean()
    
    print(f"    RSI (14)            : {rsi_pre:.1f}  {'[ASIRI SATIS - Tepki beklenir]' if rsi_pre < 35 else '[Normal/Asiri Alim]' if rsi_pre > 65 else '[Notral]'}")
    print(f"    MACD - Signal farki : {(macd_pre - macd_sig_pre):.4f}  {'[POZITIF / Yukari]' if macd_pre > macd_sig_pre else '[NEGATIF / Asagi]'}")
    print(f"    Stoch K             : {stoch_pre:.1f}  {'[ASIRI SATIS]' if stoch_pre < 20 else '[ASIRI ALIM]' if stoch_pre > 80 else '[Notral]'}")
    print(f"    BB pozisyonu        : %{bb_pos_pre*100:.0f}  ({'Alt banda yakin - sikisma' if bb_pos_pre < 0.3 else 'Ust banda yakin' if bb_pos_pre > 0.7 else 'Orta bant'})")
    print(f"    Hacim/Ort Hacim     : {vol_ratio_pre:.2f}x  {'[Dusuk - Sessizlik]' if vol_ratio_pre < 0.8 else '[Yuksek - Hareketlilik]'}")

    pre_vol_avg = pre_30['Volume'].mean()
    post_vol_avg = blast_day_window['Volume'].mean()
    vol_spike = post_vol_avg / (pre_vol_avg + 1e-9)

    ma5_cross_ma20 = (pre_30['MA5'] > pre_30['MA20']).sum()
    
    print(f"\n  PATLAMA SIRASINDA (ilk 10 gun):")
    print(f"    Hacim carpani       : {vol_spike:.1f}x normal hacme gore")
    print(f"    Zirve kazanim       : %{pct_gain:.1f}")

    print(f"\n  TANI / OLAGANUST SINYAL OZETI:")
    signals = []
    
    if rsi_pre < 35:
        signals.append("+ RSI asiri satis bolgesi: dip olusum sinyali")
    if rsi_pre > 60:
        signals.append("+ RSI momentum zaten yukarida: guc devam ediyor")
    
    if macd_pre < macd_sig_pre and (pre_30['MACD'].iloc[-1] > pre_30['MACD_signal'].iloc[-1]):
        signals.append("+ MACD alim kesisimi: momentum donus")
    
    if stoch_pre < 25:
        signals.append("+ Stochastic asiri satis: ani yukselis riski")
    
    if bb_pos_pre < 0.25:
        signals.append("+ Bollinger alt bandinda sikisma: patlama ozlemi")
    
    if vol_ratio_pre < 0.75:
        signals.append("+ Patlama oncesi sessizlik / hacim kurumasi")
    
    if vol_spike > 3:
        signals.append(f"+ Patlama aninda {vol_spike:.0f}x hacim patlamasi: kurumsal giris sinyali")
    
    if not signals:
        signals.append("- Belirgin bir teknik on sinyal tespit edilemedi (temel/haber kaynaklı olabilir)")

    for s in signals:
        print(f"    {s}")

    results[name] = {
        'pre_close': blast_start_price,
        'peak': blast_peak_price,
        'peak_date': blast_peak_date.date(),
        'pct_gain': pct_gain,
        'rsi_pre': rsi_pre,
        'macd_cross': macd_pre > macd_sig_pre,
        'stoch_pre': stoch_pre,
        'bb_pos_pre': bb_pos_pre,
        'vol_ratio_pre': vol_ratio_pre,
        'vol_spike': vol_spike,
        'signals': signals
    }

    info = yf.Ticker(ticker).info
    market_cap = info.get('marketCap', None)
    pe = info.get('trailingPE', None)
    pb = info.get('priceToBook', None)
    eps = info.get('trailingEps', None)
    sector = info.get('sector', 'Bilinmiyor')
    industry = info.get('industry', 'Bilinmiyor')
    
    print(f"\n  TEMEL VERILER:")
    print(f"    Sektör              : {sector} / {industry}")
    if market_cap:
        print(f"    Piyasa Degeri       : {market_cap/1e9:.2f} Milyar TL")
    if pe:
        print(f"    F/K (P/E)           : {pe:.2f}  {'[Ucuz]' if pe < 10 else '[Pahali]' if pe > 30 else '[Orta]'}")
    if pb:
        print(f"    PD/DD (P/B)         : {pb:.2f}  {'[Deger altinda]' if pb < 1 else ''}")
    if eps:
        print(f"    EPS                 : {eps:.2f}")
    if not any([market_cap, pe, pb]):
        print("    (Temel veri yfinance'dan alinamiyor - kucuk cap BIST hissesi)")

print("\n\n" + "="*60)
print("  KARSILASTIRMALI OZET TABLOSU")
print("="*60)
summary_rows = []
for name, r in results.items():
    summary_rows.append({
        'Hisse': name,
        'Patlama %': f"%{r['pct_gain']:.0f}",
        'Zirve Tarihi': str(r['peak_date']),
        'RSI Oncesi': f"{r['rsi_pre']:.0f}",
        'Stoch Oncesi': f"{r['stoch_pre']:.0f}",
        'Hacim Carpan': f"{r['vol_spike']:.1f}x",
        'BB Poz': f"%{r['bb_pos_pre']*100:.0f}",
        'Sessiz Hacim': 'EVET' if r['vol_ratio_pre'] < 0.8 else 'HAYIR',
    })

if summary_rows:
    df_sum = pd.DataFrame(summary_rows)
    print(df_sum.to_string(index=False))
