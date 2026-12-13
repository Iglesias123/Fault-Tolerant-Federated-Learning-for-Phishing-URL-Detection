# Cara menjalankan (Python 3.10+, tanpa Ray, jalan di Windows)
    python -m venv .venv
    .venv\Scripts\activate          (Linux/macOS: source .venv/bin/activate)
    pip install -r requirements.txt

## A. Wajib sebelum laporan
    python src/verify_dataset.py                 # 1. cocokkan data/phishing_websites.csv dengan UCI id 327
                                                 #    (atau --arff "Training Dataset.arff" bila sudah diunduh manual)
    # simpan hasil lama dulu bila ingin dibandingkan:  rename results -> results_reference
    python src/run_experiments.py                # 2. 280 runs (~10-20 menit)
    python src/run_experiments.py --dedup
    python src/analysis.py --out results
    python src/analysis.py --out results_dedup
    python src/compare_results.py results_reference results   # F1 sama dengan hasil sandbox?
    python src/deploy.py local --rate 0 --failure independent --min-round-seconds 1.5 \
           --crash-client 2 --crash-round 8 --restart-round 14 --log deploy_crash_log.json   # 3. demo crash otomatis

config.json di tiap folder hasil sekarang mencatat OS, CPU, jumlah core, versi numpy dan BLAS: pakai itu untuk
tabel spesifikasi mesin. Waktu training (train_seconds) otomatis dari mesin yang menjalankan.

Soal "angka F1 harus identik": seed tetap membuat hasil deterministik di satu mesin, tetapi mesin lain bisa punya
BLAS/CPU berbeda sehingga penjumlahan float32 berbeda urutan. Di uji ulang di sandbox lain: 256 dari 280 run
bit-identik, selisih terbesar F1 akhir 0.005, rata-rata per kondisi berbeda <0.0005, dan hasil dedup 280/280
identik. Itu bukan bug. Tetapi p-value ANOVA di sekitar 0.05 ikut bergeser di digit ke-3 (bursty: 0.0484 -> 0.0489),
jadi tulis angka dari mesin kalian di main.tex (analysis.py mencetak "CHECK of the p-values ..." untuk ini).
compare_results.py menandai masalah sungguhan (selisih > 0.01, run hilang).

## B. Eksperimen tambahan
    python src/run_experiments.py --sweep gamma  # gamma {0.25,0.5,0.75,1.0}, non-IID alpha=0.1, dropout 40% (20 runs)
    python src/run_experiments.py --sweep k      # K {10,20}, non-IID alpha=0.5, dropout 40% (K=5 diambil dari results/)
    python src/analysis.py --sweep results_sweep_gamma
    python src/analysis.py --sweep results_sweep_k
Dua target kecepatan konvergensi sekarang dilaporkan berdampingan: `rounds` (val F1 >= 0.92, Config.target_f1) dan
`rounds_t90` (val F1 >= 0.90, Config.target_f1_loose); juga n_reached / n_reached_t90 di summary.csv.

## Analisis statistik (analysis.py)
- Utama: ANOVA dua arah (dropout x distribusi) per model kegagalan. Keterbatasan: seed yang sama dipakai di semua sel
  (observasi berpasangan, asumsi independensi dilanggar), varians tidak sama (Levene) dan residual tidak normal
  (Shapiro), `rounds` tersensor. Diagnostik disimpan di anova_assumptions.csv.
- Pengecekan berbasis rank/pasangan: Friedman (blok = seed; pooled: blok = distribusi x seed) untuk efek dropout dan
  efek distribusi -> friedman_dropout_dist.csv; Wilcoxon berpasangan antar level dropout dengan koreksi Holm
  -> wilcoxon_dropout_pairs.csv. Baca keduanya bersama: bila ANOVA dan Friedman berbeda kesimpulan, laporkan keduanya.

Laporan: upload folder report/ ke Overleaf, compile main.tex.
Demo crash manual: jalankan `python src/deploy.py local --min-round-seconds 1.5`, tekan Ctrl+C pada SATU client
(terminal terpisah: lihat docstring src/deploy.py). Log JSON berisi `events` (connected/disconnected + nomor ronde) dan
`received_ids` per ronde; ambil screenshot terminal.
