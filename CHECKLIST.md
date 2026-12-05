# CHECKLIST — Undervisited Radar R3 (u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

## Bounty facts
- $500, gratis, 15 paid places (1st $151). Deadline 2026-12-06T20:00:00Z (7 Des 03:00 WIB).
- Blind rounds; round 2 closes 2026-12-05T22:12:48Z (6 Des 05:12 WIB).
- Program offline, Python 3.13, `main.py` di root repo. Input `/input/<id>.in` (JSON:
  snapshot_date + games[]: id, name, creator, visits, favorites, avg_session_min,
  days_since_release, daily_visits[14]). Output `/output/<id>.out` =
  `{"ranked":[...ids...]}`. Honors `$MAKEFUN_INPUT_DIR` / `$MAKEFUN_OUTPUT_DIR`
  (the process driver sets them); falls back to /input /output.
- Hanya game visits < 25.000 boleh masuk output. Maks 10 pick. Deterministik
  (byte-identical antar run). Cap 2 detik/kasus, 1 CPU, 1024 MB, tanpa network.
  File teks saja.
- Skor per tes: pick rank i yang breakout dapat 1/log2(i+1); skor = perolehan /
  jumlah 1/log2(i+1) untuk i=1..max(#picks, #breakouts≤10). List kosong skor 1
  HANYA bila tidak ada breakout, 0 bila ada. Bar hidden 0.2/0.4/0.6;
  practice ≥0.4.
- Hidden: 17 tes (15 minggu breakout: 6 quiet 2–4, 3 normal 4–8, 6 viral 11–18;
  + 2 minggu tanpa breakout). Practice: 12 snapshot (3 quiet p01–p03, 3 normal
  p04–p06, 3 viral p07–p09, 3 tanpa breakout p10–p12) + ex1 (jawaban harus
  persis {"ranked":["g114"]}).

## Desain (R3 — re-author penuh dari spesifikasi desain, 5 Des 2026)
- Ridge regression pada log(visits akhir 30 hari) dari 12 practice snapshot
  (target kontinu, ~2.300 game eligible), l2=0.25, shrink_c=8, 46 fitur
  (20 fitur game + 6 fitur nol/umur + 4 fitur proyeksi + 7 fitur
  interaksi/post-peak + 8 fitur minggu + `accel_slope` — slope log
  paruh-kedua minus paruh-pertama). Fitur dipilih dari spesifikasi desain;
  subset dapat diuji lewat fit script (weights.json menamai subset yang
  dipakai; entry hanya memakai fitur yang terdaftar di weights).
- P(breakout) = sigmoid(Platt a=1.101, b=−0.303) atas z=(prediksi − ln 100000) /
  sigma_kelompok; sigma dari residual OOF: launch (nnz≤4) 0.871, mapan 0.449,
  dihaluskan di nnz=5 (rata-rata geometrik), dikali weak_mult=1.000 untuk game
  dengan dukungan terbaru lemah (nnz7≤2 atau ≥3 trailing zeros — terukur 1.000
  pada fit ini, jadi pengali tidak aktif). Ranking memakai logit terkalibrasi
  (bukan sigmoid yang bisa saturasi ke 1.0); id hanya tie-break. Model count
  (Poisson-binomial + conditional Bernoulli) bekerja pada LOGIT terkalibrasi
  dalam log-space.
- Klasifikasi jenis minggu dari indeks kekuatan S = 100*(rate_p50 + est_p50)
  + 100*med_logchg (median perubahan log per game; bobot med_logchg 100,
  bukan 25 — dengan 25, minggu p10 (none) jatuh ke quiet dan memilih k=3
  yang salah; dengan 100, klasifikasi LOOWO 12/12). Pusat: none −15.80,
  quiet −5.86, normal 8.91, viral 30.31; likelihood Gaussian, sigma 0.50
  (dipilih grid LOOWO log-prob); prior komposisi hidden 2:6:3:6 → distribusi
  N per jenis minggu (quiet 2–3, normal 4–7, viral 14–16, none 0) digabung
  dengan distribusi Poisson-binomial dari LOGIT kandidat via tuned
  logarithmic pooling (prior^1 · PB^1, dinormalisasi ulang) + fallback
  uniform fb_w=0.01, dibatasi jumlah eligible, prior DISENSOR di cap =
  min(18, #kandidat) (massa di atas cap menumpuk di cap — BUKAN 10; 10 hanya
  maks pick dan pemangkas denominator skor; N aktual dipertahankan di
  conditional Bernoulli).
- Pilih panjang list k (termasuk 0 = list kosong) yang memaksimalkan rata-rata
  P(lolos) pada bar 0.2/0.4/0.6, dihitung dari model bersama: bersyarat N=n,
  himpunan breakout mengikuti distribusi conditional-Bernoulli dari odds
  kandidat (enumerasi pola hit 2^10 + DP symmetric sums log-space untuk
  breakout di luar top-10) — hit dan jumlah breakout konsisten.
- Proyeksi 30 hari: level hari positif terakhir dari fit tren (bukan last3
  mentah), jam proyeksi mulai di hari positif terakhir (offset h = trailing
  zeros — ekor mati meluruh lewat gap, bukan baseline penuh), laju log-slope
  7 hari di-shrink ke prior terkondisi keadaan minggu (alpha dari dukungan
  dalam window 7 hari: nnz7; nol pra-rilis di-mask dari fit slope),
  skenario tumbuh (floor 0)/ tren bertanda tak-terbatas saat negatif /
  plateau / decay (decay 0.10) ditimbang stay/post-peak/tren/trailing zeros;
  game mati (≥3 trailing zeros + r7 observasional ≤0, atau ≥5 trailing zeros)
  tanpa bobot grow/plateau, dan laju skenario tren-nya dijepit ≤ −decay
  (tak bisa tumbuh) — gate kematian memakai slope OBSERVASIONAL sebelum
  shrinkage ke prior minggu. Level proyeksi di-shrink ke median log level
  kohort (alpha = nnz/(nnz+shrink_c)).
- R3 FIX — cap laju skenario: laju skenario dijepit di cap_rate=0.15 dan
  fitur slope (slope7/slope14/growth7) di-winsorize di 0.20. Empirik
  growth-multiple (increment 30 hari / (30×level)) per slope 7-hari
  observasional: r 0.1–0.2 = sweet spot (median mult ~2.4–3.1, breakout
  14.4%); r>0.35 = spike-mati (median mult 0.20–0.23, breakout 1.3%).
  Tanpa winsorize, LOOWO jatuh ke 0.27–0.40 (grid); dengan winsorize
  0.20, LOOWO 0.590. Cap proyeksi sendiri hampir tidak berpengaruh setelah
  winsorize (0.590 vs 0.582 tanpa cap) — winsorize-lah yang bekerja.
- n_dist EMPIRIS dengan nol eksak (tanpa Laplace smoothing): smoothing
  membiarkan ekor Poisson-binomial mengalahkan prior kelas dan memilih k=6
  di minggu tanpa breakout. weak_mult diukur dalam kelompok sigma, disusutkan
  50% ke 1, dibatasi [1, 1.10].
- Seri campuran 7/14 hari: fitur diselaraskan ke hari terakhir dengan mask
  hari tersedia + mask nol pra-rilis (via days_since_release, satu aturan
  `_post_release_start = max(0, len − age)` di semua fitur/proyeksi);
  growth7 dari dua paruh seri pasca-rilis (None bila <2 observasi
  pasca-rilis); slope log hanya bila ≥3 titik positif (slope tak
  terestimasi dikeluarkan dari rate_p50/rate_p90/est_p50/denominator
  growers); accel memakai window [-7:-3] yang dibatasi hari pasca-rilis;
  drift kohort = rerata perubahan log per game pada interval sebanding
  (syarat ≥4 observasi pasca-rilis).

## Catatan data (temuan R3)
- Data practice TIDAK mengandung satu pun nol pasca-rilis (3.608 game, 0 nol):
  trail_zeros = 0 dan dead = 0 untuk semua game practice, dan
  active_span + prelaunch_zeros = 14 persis. Gate kematian / fitur nol
  tidak pernah aktif di practice; logikanya dipertahankan sebagai
  perlindungan bila snapshot hidden mengandung nol (aturan membolehkan 0).
- Korelasi antar fitur tinggi (level r>0.92, slope r>0.89, fitur minggu
  r>0.98): koefisien ridge terbelah sewenang-wenang antar fitur berkorelasi
  (slope7 −0.428, slope14 +0.544) — pasangan itu bersama mengkode
  deselerasi/spike-fade, dan membuang salah satunya MERUGIKAN LOOWO
  (tanpa slope7: 0.545; tanpa slope14: 0.475; tanpa keduanya: 0.485;
  lengkap: 0.590). Jangan "perbaiki" tanda koefisien dengan membuang fitur.

## Metrik validasi (leave-one-week-out BERSARANG PENUH — hiperparameter
(l2, shrink_c) dipilih per outer fold hanya dari 11 minggu inner via 3-fold
CV; kalibrasi dari inner-OOF 11 minggu, combiner count dipilih di inner
folds, tanpa bocor dari minggu uji)
- LOOWO bersarang penuh (CV-selected): mean 0.573, 10/12 @0.4, 12/12 @0.2,
  3/12 @0.6. LOOWO pada pasangan shipped (l2=0.25, shrink_c=8): mean 0.590,
  10/12 @0.4, 12/12 @0.2, 3/12 @0.6
  (p01 0.469, p02 0.531, p03 0.296, p04 0.410, p05 0.420, p06 0.393,
   p07 0.536, p08 0.583, p09 0.445, p10–p12 1.000 kosong).
  Klasifikasi minggu LOOWO 12/12.
- In-sample (dilatih 12 minggu, bobot shipped): ex1 persis ["g114"] skor
  1.000; grade-local 76/100, 10/13 lolos (result_sha256 3c1dbdbe…,
  L1 byte-identical). Gagal: p03, p04, p06 — minggu quiet/normal dengan
  breakout flat-riser yang tak terlihat di snapshot (p04 g11256 rank 119,
  p06 g43886 rank 45); oracle-k pun tidak meloloskan p04 (0.367) / p06
  (0.388), jadi ranking — bukan kebijakan-k — adalah pembatas.
- Grid hiperparameter (LOOWO, skor resmi): (l2, shrink_c) datar 0.56–0.59
  di seluruh grid; (cap, winsor) datar di cap 0.12–0.25 + winsor 0.20–0.25
  (0.58–0.59); winsor=999 (tanpa winsorize) runtuh ke 0.27–0.40.
- Eksperimen yang ditolak berbasis bukti: fitur 25 (lean) LOOWO 0.502
  (viral p08 0.68→0.28, p09 0.52→0.29 — fitur level-terbaru membawa sinyal
  viral); fitur 13 minimal 0.420; target terpotong di ln 100000: 0.564
  (p03 0.0); buang slope7/slope14: 0.545/0.475.
- `makefun check --worktree`: 5 passed, 0 failed, 16 skipped,
  5 submission-phase (repo harus public + owner saat submit — langkah
  parent, bukan build).
- Waktu: ~0.13–0.26 dtk/kasus (cap 2 dtk); deterministik 2x (L1 regrade
  grade-local byte-identical).

## Status build
- [x] Re-author penuh main.py (948 baris) + weights.json dari spesifikasi
      desain, di bawah recording R3 (PID 5033)
- [x] Fit + LOOWO bersarang + grid hiperparameter + eksperimen fitur/target
- [x] grade-local --driver process --worktree: 76/100, 10/13
- [x] README.md, TEST_RESULTS.md, LICENSE MIT
- [ ] Push + submit — langkah parent (jangan dari sesi build)

## Kelemahan jujur
- Minggu quiet (2–4 breakout) paling rapuh: butuh presisi top-1/top-2; satu
  pick salah di posisi 1 bisa menjatuhkan skor di bawah 0.4 (p03: 0.296).
- Breakout "flat lalu naik" tidak terlihat di snapshot — mustahil diprediksi,
  dan ada 1–3 game seperti ini per minggu (p04 g11256, p07 g75162).
- New launch 1–2 hari data tetap noisy: fav/sess hanya sinyal lemah.
- Klasifikasi minggu bertumpu pada indeks S dari 12 sampel practice; minggu
  hidden di dekat batas (mis. S ≈ −10 antara quiet dan none) berisiko salah
  kosong / salah pick. Bobot med_logchg 100 dipilih dari LOOWO 12 minggu —
  margin none-vs-quiet ~4.6 satuan S.
