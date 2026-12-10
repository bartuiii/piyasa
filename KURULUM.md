# Piyasa Pusulası – Kurulum (yaklaşık 15 dakika)

Bilgisayarına bir şey kurman gerekmez. Her şey GitHub'ın web sitesinden yapılır.

## 1. Hesap ve depo
1. https://github.com adresinden ücretsiz hesap aç (veya giriş yap).
2. Sağ üstteki **+** → **New repository**.
3. Repository name: `piyasa`. Görünürlük **Public** seçili olsun (ücretsiz yayın için gerekli). **Create repository**.

## 2. Dosyaları yükle
1. Açılan sayfada **uploading an existing file** bağlantısına tıkla.
2. Bu klasördeki şunları sürükleyip bırak:
   - `tahmin.py`
   - `requirements.txt`
   - `site` klasörünün tamamı
3. Alttaki yeşil **Commit changes** düğmesine bas.

## 3. Otomatik çalışma dosyasını ekle
(Adı nokta ile başlayan klasörler sürükle-bırakla bazen yüklenmez, bu yüzden elle ekliyoruz.)
1. Depo sayfasında **Add file** → **Create new file**.
2. Dosya adı kutusuna tam olarak şunu yaz: `.github/workflows/guncelle.yml`
3. Bu klasördeki `.github/workflows/guncelle.yml` dosyasını Not Defteri ile aç, tamamını kopyala, GitHub'daki büyük kutuya yapıştır.
4. **Commit changes** → tekrar **Commit changes**.

## 4. Yayını aç
1. Depoda **Settings** → soldaki menüden **Pages**.
2. **Source** kısmında **GitHub Actions** seç.

## 5. İlk çalıştırma
1. Depoda üstteki **Actions** sekmesi.
2. Soldan **Piyasa tahminlerini guncelle** → sağdaki **Run workflow** → **Run workflow**.
3. İlk çalışma 10–20 dakika sürer (model ve haber analizi indirilir). Yeşil tik çıkınca tamamdır.
   Sonraki çalışmalar kendiliğinden yapılır: hafta içi her gün 07:30 ve 18:45.

## 6. Babanın linki
`https://KULLANICI-ADIN.github.io/piyasa/`

Telefonda bu linki açıp tarayıcı menüsünden **Ana ekrana ekle** derse, uygulama gibi simgesi olur.

## Sorun çıkarsa
- **Actions'ta kırmızı çarpı:** üzerine tıkla, hata satırının ekran görüntüsünü Claude'a gönder.
- **"Permission denied" / push hatası:** Settings → Actions → General → en altta **Read and write permissions** seç, kaydet, yeniden çalıştır.
- **Sayfa açılıyor ama "veriler hazır değil" diyor:** ilk çalışma henüz bitmemiştir, biraz bekle.
