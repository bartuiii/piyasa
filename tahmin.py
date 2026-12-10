# -*- coding: utf-8 -*-
"""
Piyasa Pusulasi - tahmin motoru.

1) Yahoo Finance'ten son 5 yilin gunluk fiyatlarini ceker.
2) Gunluk / haftalik / aylik degisim ve teknik gostergelerden ozellik uretir.
3) Tum varliklar uzerinde ortak bir LSTM (derin ogrenme) agi egitir;
   1 gun, 1 hafta (5 islem gunu) ve 1 ay (21 islem gunu) sonrasini tahmin eder.
4) Son 6 ayi modele gostermeden test eder ve her varlik icin isabet oranini olcer.
5) Google Haberler'deki son 7 gunun basliklarini cok dilli bir duygu modeliyle puanlar.
6) Hepsini birlestirip siralar ve site/veri.json dosyasina yazar.
"""
import datetime as dt
import json
import math
import time
import urllib.parse
import warnings
from pathlib import Path

import feedparser
import numpy as np
import pandas as pd
import torch
import yfinance as yf
from torch import nn

warnings.filterwarnings("ignore")
torch.set_num_threads(4)

CIKTI = Path(__file__).resolve().parent / "site" / "veri.json"
PENCERE = 30            # modele verilen gecmis gun sayisi
UFUKLAR = (1, 5, 21)    # gun, hafta, ay (islem gunu)
TEST_GUN = 180          # son kac takvim gunu test icin ayrilir
TR_SAATI = dt.timezone(dt.timedelta(hours=3))
DUYGU_MODELI = "lxyuan/distilbert-base-multilingual-cased-sentiments-student"


def varlik(kod, ad, kategori, birim, sorgu, dil="tr"):
    return dict(kod=kod, ad=ad, kategori=kategori, birim=birim, sorgu=sorgu, dil=dil)


HISSELER = {
    "AKBNK": "Akbank", "ALARK": "Alarko Holding", "ASELS": "Aselsan", "ASTOR": "Astor Enerji",
    "BIMAS": "BİM", "EKGYO": "Emlak Konut", "ENKAI": "Enka İnşaat", "EREGL": "Ereğli Demir Çelik",
    "FROTO": "Ford Otosan", "GARAN": "Garanti BBVA", "GUBRF": "Gübre Fabrikaları",
    "ISCTR": "İş Bankası", "KCHOL": "Koç Holding", "KRDMD": "Kardemir", "MGROS": "Migros",
    "PETKM": "Petkim", "PGSUS": "Pegasus", "SAHOL": "Sabancı Holding", "SASA": "SASA Polyester",
    "SISE": "Şişecam", "TAVHL": "TAV Havalimanları", "TCELL": "Turkcell", "THYAO": "Türk Hava Yolları",
    "TOASO": "Tofaş", "TTKOM": "Türk Telekom", "TUPRS": "Tüpraş", "ULKER": "Ülker", "YKBNK": "Yapı Kredi",
}

VARLIKLAR = [varlik(k + ".IS", ad, "Borsa", "TL", f'"{ad}" hisse') for k, ad in HISSELER.items()] + [
    varlik("XU100.IS", "BIST 100 Endeksi", "Borsa", "puan", "Borsa İstanbul BIST 100"),
    varlik("^GSPC", "S&P 500 (ABD)", "Borsa", "puan", "S&P 500 stock market", "en"),
    varlik("^IXIC", "Nasdaq (ABD)", "Borsa", "puan", "Nasdaq stock market", "en"),
    varlik("^GDAXI", "DAX (Almanya)", "Borsa", "puan", "DAX German stocks", "en"),
    varlik("GRAM", "Gram Altın", "Değerli Maden", "TL", "gram altın fiyatı"),
    varlik("GC=F", "Altın (ons)", "Değerli Maden", "USD", "gold price", "en"),
    varlik("SI=F", "Gümüş (ons)", "Değerli Maden", "USD", "silver price", "en"),
    varlik("PL=F", "Platin (ons)", "Değerli Maden", "USD", "platinum price", "en"),
    varlik("USDTRY=X", "Dolar / TL", "Döviz", "TL", "dolar kuru"),
    varlik("EURTRY=X", "Euro / TL", "Döviz", "TL", "euro kuru"),
    varlik("GBPTRY=X", "Sterlin / TL", "Döviz", "TL", "sterlin kuru"),
    varlik("EURUSD=X", "Euro / Dolar", "Döviz", "USD", "EUR USD exchange rate", "en"),
]


# ----------------------------------------------------------------- veri
def fiyat_cek(kod):
    for deneme in range(3):
        try:
            df = yf.Ticker(kod).history(period="5y", interval="1d", auto_adjust=True)
            s = df["Close"].dropna()
            if len(s):
                s.index = pd.to_datetime(s.index.date)
                s = s[~s.index.duplicated(keep="last")]
                return s[s > 0].astype(float)
        except Exception as hata:
            print(f"  {kod}: {hata}")
        time.sleep(3 * (deneme + 1))
    return None


def tum_fiyatlar():
    fiyatlar = {}
    for v in VARLIKLAR:
        if v["kod"] == "GRAM":
            continue
        s = fiyat_cek(v["kod"])
        if s is not None and len(s) > 300:
            fiyatlar[v["kod"]] = s
        else:
            print(f"  ATLANDI (veri yok): {v['kod']}")
    if "GC=F" in fiyatlar and "USDTRY=X" in fiyatlar:
        ikili = pd.concat([fiyatlar["GC=F"], fiyatlar["USDTRY=X"]], axis=1).ffill().dropna()
        fiyatlar["GRAM"] = ikili.iloc[:, 0] * ikili.iloc[:, 1] / 31.1034768
    return fiyatlar


# ----------------------------------------------------------- ozellikler
def ozellikler(s):
    lc = np.log(s)
    r1 = lc.diff()
    vol = r1.rolling(21).std().clip(lower=1e-4)
    vol_uzun = r1.rolling(252, min_periods=60).std().clip(lower=1e-4)
    fark = s.diff()
    kazanc = fark.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    kayip = (-fark.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rsi = 100 - 100 / (1 + kazanc / (kayip + 1e-12))
    F = pd.DataFrame({
        "r1": r1 / vol,
        "r5": lc.diff(5) / (vol * math.sqrt(5)),
        "r21": lc.diff(21) / (vol * math.sqrt(21)),
        "vol": np.log(vol / vol_uzun),
        "rsi": (rsi - 50) / 25,
        "ma50": np.log(s / s.rolling(50).mean()) / (vol * math.sqrt(50)),
    }).clip(-5, 5)
    # Hedef: oynakliga gore olceklenmis gelecek getiri (varliklar arasi karsilastirilabilir olsun diye)
    Y = pd.DataFrame({f"y{h}": (lc.shift(-h) - lc) / (vol * math.sqrt(h)) for h in UFUKLAR}).clip(-5, 5)
    return F, Y, vol


def pencereler(F, Y):
    f = F.values.astype(np.float32)
    y = Y.values.astype(np.float32)
    f_tamam = ~np.isnan(f).any(axis=1)
    y_tamam = ~np.isnan(y).any(axis=1)
    birikimli = np.concatenate([[0], np.cumsum(f_tamam)])
    X, T, tarih = [], [], []
    for t in range(PENCERE - 1, len(f)):
        if birikimli[t + 1] - birikimli[t + 1 - PENCERE] == PENCERE and y_tamam[t]:
            X.append(f[t - PENCERE + 1:t + 1])
            T.append(y[t])
            tarih.append(F.index[t])
    son = f[-PENCERE:] if f_tamam[-PENCERE:].all() else None
    return X, T, tarih, son


# ---------------------------------------------------------------- model
class LSTMAg(nn.Module):
    def __init__(self, n_ozellik, gizli=32):
        super().__init__()
        self.lstm = nn.LSTM(n_ozellik, gizli, batch_first=True)
        self.cikis = nn.Sequential(nn.Dropout(0.2), nn.Linear(gizli, len(UFUKLAR)))

    def forward(self, x):
        o, _ = self.lstm(x)
        return self.cikis(o[:, -1])


def egit(X, Y, tohum, tur=12):
    torch.manual_seed(tohum)
    model = LSTMAg(X.shape[2])
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    kayip_fn = nn.HuberLoss()
    Xt, Yt = torch.from_numpy(X), torch.from_numpy(Y)
    for _ in range(tur):
        model.train()
        sira = torch.randperm(len(Xt))
        for i in range(0, len(Xt), 256):
            b = sira[i:i + 256]
            opt.zero_grad()
            kayip = kayip_fn(model(Xt[b]), Yt[b])
            kayip.backward()
            opt.step()
    model.eval()
    return model


def tahmin_et(modeller, X):
    with torch.no_grad():
        Xt = torch.from_numpy(np.asarray(X, dtype=np.float32))
        return np.mean([m(Xt).numpy() for m in modeller], axis=0)


# --------------------------------------------------------------- haberler
def haber_duygusu(varliklar):
    sonuc = {v["kod"]: {"skor": 0.0, "adet": 0, "basliklar": []} for v in varliklar}
    try:
        from transformers import pipeline
        siniflandirici = pipeline("text-classification", model=DUYGU_MODELI, top_k=None, truncation=True)
    except Exception as hata:
        print("Duygu modeli yuklenemedi, haberler atlaniyor:", hata)
        return sonuc
    for v in varliklar:
        try:
            tr = v["dil"] == "tr"
            parametre = dict(q=v["sorgu"] + " when:7d", hl="tr" if tr else "en-US",
                             gl="TR" if tr else "US", ceid="TR:tr" if tr else "US:en")
            akis = feedparser.parse("https://news.google.com/rss/search?" + urllib.parse.urlencode(parametre))
            girdiler = akis.entries[:12]
            if not girdiler:
                continue
            basliklar = [g.title.rsplit(" - ", 1)[0] for g in girdiler]
            puanlar = []
            for cikti in siniflandirici(basliklar):
                p = {d["label"].lower(): d["score"] for d in cikti}
                puanlar.append(p.get("positive", 0) - p.get("negative", 0))
            sonuc[v["kod"]] = {
                "skor": float(np.mean(puanlar)),
                "adet": len(puanlar),
                "basliklar": [{"baslik": b, "link": g.link, "duygu": round(p, 2)}
                              for b, g, p in list(zip(basliklar, girdiler, puanlar))[:5]],
            }
            time.sleep(1)
        except Exception as hata:
            print(f"  haber hatasi {v['kod']}: {hata}")
    return sonuc


# ------------------------------------------------------------- yardimci
def yuvarla(x, basamak=2):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return round(x, basamak) if math.isfinite(x) else None


def yuzde_degisim(s, gun):
    return (s.iloc[-1] / s.iloc[-1 - gun] - 1) * 100 if len(s) > gun else None


def standart(x):
    """Aykiri degerlere dayanikli olcekleme (medyan / MAD), +-3 ile sinirli."""
    x = np.asarray(x, dtype=float)
    medyan = np.median(x)
    sapma = 1.4826 * np.median(np.abs(x - medyan))
    if sapma < 1e-9:
        sapma = x.std()
    return np.clip((x - medyan) / sapma, -3, 3) if sapma > 1e-9 else np.zeros_like(x)


# ------------------------------------------------------------------ ana
def main():
    print("Fiyatlar cekiliyor...")
    fiyatlar = tum_fiyatlar()
    if len(fiyatlar) < 5:
        raise SystemExit("Yeterli fiyat verisi alinamadi.")
    varliklar = [v for v in VARLIKLAR if v["kod"] in fiyatlar]

    print("Ozellikler hazirlaniyor...")
    X, Y, tarih, sahip, son_pencere, son_vol = [], [], [], [], {}, {}
    for i, v in enumerate(varliklar):
        F, T, vol = ozellikler(fiyatlar[v["kod"]])
        x, y, t, son = pencereler(F, T)
        X += x; Y += y; tarih += t; sahip += [i] * len(x)
        if son is not None:
            son_pencere[i] = son
            son_vol[i] = float(vol.iloc[-1])
    X = np.stack(X); Y = np.stack(Y)
    tarih = pd.to_datetime(pd.Series(tarih)).values
    sahip = np.array(sahip)

    kesim = tarih.max() - np.timedelta64(TEST_GUN, "D")
    egitim = tarih < kesim - np.timedelta64(35, "D")   # hedefler teste tasmasin
    test = tarih >= kesim
    print(f"Ornek: {len(X)}  egitim: {egitim.sum()}  test: {test.sum()}")

    print("Test modeli egitiliyor...")
    test_modeli = egit(X[egitim], Y[egitim], tohum=1)
    tahmin_test = tahmin_et([test_modeli], X[test])
    # isabet: yonu dogru bilme orani.
    # beceri: isabet eksi "hep cogunluk yonunu soyleseydi" isabeti (Dolar/TL gibi hep
    # yukselen seriler kolay yuksek isabet alir; gercek beceri bunun ustundeki kisimdir).
    isabet, beceri = {}, {}
    for i in range(len(varliklar)):
        maske = sahip[test] == i
        oranlar, beceriler = [], []
        for h in range(len(UFUKLAR)):
            gercek = Y[test][maske, h]
            tahmin = tahmin_test[maske, h]
            gecerli = gercek != 0
            if gecerli.sum() >= 20:
                oran = float((np.sign(gercek[gecerli]) == np.sign(tahmin[gecerli])).mean() * 100)
                yukari = float((gercek[gecerli] > 0).mean() * 100)
                oranlar.append(oran)
                beceriler.append(oran - max(yukari, 100 - yukari))
            else:
                oranlar.append(None)
        isabet[i] = oranlar
        beceri[i] = float(np.mean(beceriler)) if beceriler else 0.0

    print("Nihai modeller (3 adet) tum veriyle egitiliyor...")
    modeller = [egit(X, Y, tohum=t) for t in (11, 22, 33)]

    print("Haberler okunuyor...")
    haber = haber_duygusu(varliklar)

    sirali = [i for i in range(len(varliklar)) if i in son_pencere]
    tahmin_son = tahmin_et(modeller, [son_pencere[i] for i in sirali])
    z = tahmin_son @ np.array([0.2, 0.3, 0.5])           # ufuklarin agirlikli birlesimi
    guven = [float(np.clip(0.5 + beceri[i] / 10, 0.2, 1.0)) for i in sirali]
    duygu = np.array([haber[varliklar[i]["kod"]]["skor"] for i in sirali])
    skor = 0.75 * standart(z) * np.array(guven) + 0.25 * standart(duygu)

    kayitlar = []
    for j, i in enumerate(sirali):
        v = varliklar[i]
        s = fiyatlar[v["kod"]]
        beklenen = [(math.exp(tahmin_son[j, h] * son_vol[i] * math.sqrt(u)) - 1) * 100
                    for h, u in enumerate(UFUKLAR)]
        sinyal = "olumlu" if skor[j] > 0.5 else "olumsuz" if skor[j] < -0.5 else "notr"
        kayitlar.append({
            "kod": v["kod"].replace(".IS", ""), "ad": v["ad"], "kategori": v["kategori"], "birim": v["birim"],
            "fiyat": yuvarla(s.iloc[-1], 4), "tarih": s.index[-1].strftime("%d.%m.%Y"),
            "degisim": {"gun": yuvarla(yuzde_degisim(s, 1)), "hafta": yuvarla(yuzde_degisim(s, 5)),
                        "ay": yuvarla(yuzde_degisim(s, 21))},
            "tahmin": {"gun": yuvarla(beklenen[0]), "hafta": yuvarla(beklenen[1]), "ay": yuvarla(beklenen[2])},
            "isabet": {"gun": yuvarla(isabet[i][0], 0), "hafta": yuvarla(isabet[i][1], 0),
                       "ay": yuvarla(isabet[i][2], 0)},
            "haber": haber[v["kod"]], "skor": yuvarla(skor[j], 3), "sinyal": sinyal,
            "gecmis": [yuvarla(x, 4) for x in s.iloc[-90:].tolist()],
        })
    kayitlar.sort(key=lambda k: k["skor"], reverse=True)

    CIKTI.parent.mkdir(parents=True, exist_ok=True)
    CIKTI.write_text(json.dumps({
        "guncelleme": dt.datetime.now(TR_SAATI).strftime("%d.%m.%Y %H:%M"),
        "varliklar": kayitlar,
    }, ensure_ascii=False), encoding="utf-8")
    print(f"Tamam: {len(kayitlar)} varlik yazildi -> {CIKTI}")


if __name__ == "__main__":
    main()
