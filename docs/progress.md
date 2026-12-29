# İlerleme günlüğü

En yeni en üstte.

## 2026-12-29 — Repo düzenlendi, Sunum II hazır
- Dosyalar klasörlere ayrıldı: ana deney `results/`, ek deneyler `sweeps/`, sunumlar `docs/slides/`.
- README güncellendi: sonuç tabloları, tekrar üretim komutları (`run_all.sh`), klasör yapısı, yapay zekâ kullanım notu.
- Eğitilmiş modeller eklendi; grafikler yeniden eğitim yapmadan çizilebiliyor.
- Final makalesinin taslağı başlandı (İngilizce, 4–6 sayfa).

## 2026-12-24 — Sunum II deneyleri
- Yeni kod: `sunum2.py` (5 deney), `plot_sunum2.py` (grafikler), `run_sunum2.sh`; mekanizma analizi `mechanism.py`, `prune_finetune.py`.
- **Devre:** 1. katmandaki head'ler aynı mıknatısın geçmişine ~×5 dikkat ediyor (sayma). Taşıma dağınık: patching ile seçilen head'leri bırakmak rastgele head'lerle aynı sonucu veriyor.
- **Model boyutu:** 1 katman %41, 2 katman %67, 4 katman %84 hata azalması; 2 katmanlı ve soğuk (β = 0,60) modelde aynı "say → taşı" yapısı.
- **Müdahale gücü (doz–etki):** ana model güç 8'de %45 vs rastgele %30; soğuk sistemde güç 16'da %83 vs %16. Birden çok konuma müdahale farkı artırmadı.
- **Doğrusal olmayan probe:** bağ 0,85 → 0,90 (eğitilmemiş modelde artış yok). Mutlak spin seed'e bağlı: 3 seed'in 1'inde 0,89, diğerlerinde ~0,60.
- **Koşullar:** 3×3 / 4×4 / 5×5 ızgara ve β = 0,20 / 0,35 / 0,60 karşılaştırıldı (`sweeps/`). Sıcakta model iç durumu kullanmıyor, soğukta güçlü kullanıyor.
- **Bozulma:** en çok dönen mıknatıs 4+ kez döndüğünde KL 0,011 → 0,101 (×9); bağ probe doğruluğu 0,91 → 0,82.
- Sunum II slaytları: `docs/slides/Sunum II.pdf`.
- Sıradaki adım: final makalesi (4–6 sayfa).

## 2026-12-16 — Sunum I yapıldı
- Sunum dosyası repoya eklendi.
- Sunum I deneylerinin kodu ve sonuçları eklendi (`ising_world_rep.py`, `results/`).
- Sıradaki adım (Sunum II): head düzeyinde devreyi bulmak, müdahaleyi güçlendirmek, 2 katmanlı model, soğuk sistem analizi.

## 2026-12-08 — Colab'da tekrar üretildi
- Deney Google Colab'da baştan çalıştırıldı; sonuçlar aynı çıktı (KL 0,054).

## 2026-12-07 — İlk sonuçlar
- 4×4 periyodik Ising modeli, Metropolis dinamiği, β = 0,35; 205 bin parametreli transformer.
- Model hatası eşit tahmine göre %84 daha düşük (KL 0,059 / 0,359, 3 seed).
- Probe: komşu ilişkisi (bağ) son katmanda 0,72 → 0,85; mutlak spin 0,60'a düşüyor (başlangıcı kopyalama 0,75).
- Müdahale: tahminlerin %34'ü fiziğin beklediği yöne kayıyor (rastgele değişiklikte %23).
