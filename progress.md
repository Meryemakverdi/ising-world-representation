# İlerleme günlüğü

En yeni en üstte.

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
