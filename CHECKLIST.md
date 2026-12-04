# CHECKLIST — Undervisited Radar (u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

## Bounty facts
- $500, gratis, 15 paid places (1st $151). Deadline 2026-12-06T20:00:00Z (7 Des 03:00 WIB).
- Blind round 1 cutoff 2026-12-05T00:25:37Z (5 Des 07:25 WIB) — target paket-siap sebelum itu.
- Program offline, Python 3.13, `main.py` di root repo. Input `/input/<id>.in` (JSON:
  snapshot_date + games[]: id, name, creator, visits, favorites, avg_session_min,
  days_since_release, daily_visits[14]). Output `/output/<id>.out` =
  `{"ranked":[...ids...]}`.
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

## Desain (R6 — direvisi 4 Des 2026, tervalidasi LOOWO BERSARANG PENUH)
- Ridge regression pada log(visits akhir 30 hari) dari 12 practice snapshot
  (target kontinu, ~2.300 game eligible), l2=0,5, shrink_c=4, 46 fitur
  (20 fitur game + 6 fitur nol/umur + 4 fitur proyeksi + 7 fitur
  interaksi/post-peak + 8 fitur minggu + `accel_slope` — slope log
  paruh-kedua minus paruh-pertama; 5 kandidat transisi R5 dan 3 kandidat
  interaksi trajectory × staying-power R6 (`rate7_x_fav`,
  `growth7_x_sess`, `spike_x_stay`) diuji LOOWO dan ditolak — interaksi
  R6 MERUGIKAN: spike_x_stay menjatuhkan p02 0.469→0.296, growth7_x_sess
  menjatuhkan p04 0.433→0.303). Fitur redundan {stay, last_vs_prev,
  peak_frac, days_since_peak} dibuang setelah ablasi LOOWO.
- P(breakout) = sigmoid(Platt a=1.065, b=−0.320) atas z=(prediksi − ln 100000) /
  sigma_kelompok; sigma dari residual OOF: launch (nnz≤4) 0.861, mapan 0.377,
  dihaluskan di nnz=5 (rata-rata geometrik 0.570), dikali 1.025 untuk game
  dengan dukungan terbaru lemah (nnz7≤2 atau ≥3 trailing zeros, dari 131
  baris OOF). Ranking memakai logit terkalibrasi (bukan sigmoid yang bisa
  saturasi ke 1.0); id hanya tie-break. Model count (Poisson-binomial +
  conditional Bernoulli) bekerja pada LOGIT terkalibrasi dalam log-space —
  logit 50 vs 40 tidak lagi runtuh jadi p=1 (P(menang|N=1) = 0.999955,
  bukan 0.5).
- Klasifikasi jenis minggu dari indeks kekuatan S = 100*(rate_p50 + est_p50)
  + 25*med_logchg (median perubahan log per game, tahan outlier; pusat:
  none −7.55, quiet −2.91, normal 1.42, viral 10.87; likelihood Gaussian,
  sigma 0.50 — grid LOOWO log-prob kelas kini memilih 0.5;
  prior komposisi hidden 2:6:3:6) → distribusi N per jenis minggu
  (quiet 1–4, normal 4–8, viral 11–18, none 0) digabung dengan distribusi
  Poisson-binomial dari LOGIT kandidat via tuned logarithmic pooling
  (prior^1 · PB^1, dinormalisasi ulang) + fallback uniform fb_w=0.01,
  dibatasi jumlah eligible, prior DISENSOR di cap = min(18, #kandidat)
  (massa di atas cap menumpuk di cap — BUKAN 10; 10 hanya maks pick dan
  pemangkas denominator skor; N aktual dipertahankan di conditional
  Bernoulli: 20 kandidat odds sama + 18 breakout → hit 18/20).
- Pilih panjang list k (termasuk 0 = list kosong) yang memaksimalkan rata-rata
  P(lolos) pada bar 0.2/0.4/0.6, dihitung dari model bersama: bersyarat N=n,
  himpunan breakout mengikuti distribusi conditional-Bernoulli dari odds
  kandidat (enumerasi pola hit 2^10 + DP symmetric sums log-space untuk
  breakout di luar top-10) — hit dan jumlah breakout konsisten.
- Proyeksi 30 hari: level hari positif terakhir dari fit tren (bukan last3
  mentah), jam proyeksi mulai di hari positif terakhir (offset h = trailing
  zeros — ekor mati meluruh lewat gap, bukan baseline penuh), laju log-slope
  7 hari di-shrink ke prior terkondisi keadaan minggu (alpha dari dukungan
  dalam window 7 hari: nnz7 + span; nol pra-rilis di-mask dari fit slope),
  skenario tumbuh (floor 0)/ tren bertanda tak-terbatas saat negatif /
  plateau / decay (decay 0.10) ditimbang stay/post-peak/tren/trailing zeros;
  game mati (≥3 trailing zeros + r7 observasional ≤0, atau ≥5 trailing zeros)
  tanpa bobot grow/plateau, dan laju skenario tren-nya dijepit ≤ −decay
  (tak bisa tumbuh) — gate kematian memakai slope OBSERVASIONAL sebelum
  shrinkage ke prior minggu (dulu memakai r setelah shrinkage, sehingga
  spike-lalu-padam masih tumbuh dari prior).
- Seri campuran 7/14 hari: fitur diselaraskan ke hari terakhir dengan mask
  hari tersedia + mask nol pra-rilis (via days_since_release, satu aturan
  `_post_release_start = max(0, len − age)` di semua fitur/proyeksi);
  growth7 dari dua paruh seri pasca-rilis (None bila <2 observasi
  pasca-rilis — perubahan tak-terestimasi dikeluarkan dari median);
  slope log hanya bila ≥3 titik positif (log_slope_or_none; slope tak
  terestimasi dikeluarkan dari rate_p50/rate_p90/est_p50/denominator
  growers); accel memakai window [-7:-3] yang dibatasi hari pasca-rilis
  (game baru datar kini accel 0, bukan ~1.36 dari nol pra-rilis);
  drift kohort = rerata perubahan log per game
  pada interval sebanding (syarat ≥4 observasi pasca-rilis); median kelompok
  di-shrink ke median keseluruhan (pseudo-count 5, bobot = jumlah perubahan
  TER ESTIMASI, bukan ukuran kelompok).

## Metrik validasi (leave-one-week-out BERSARANG PENUH — hiperparameter
(l2, shrink_c) dipilih per outer fold hanya dari 11 minggu inner via 3-fold
CV; kalibrasi dari inner-OOF 11 minggu, combiner count dipilih di inner
folds, tanpa bocor dari minggu uji)
- 12/12 practice lolos pada bar 0.4 (p01 0.469, p02 0.469, p03 0.765,
  p04 0.433, p05 0.494, p06 0.496, p07 0.724, p08 0.797, p09 0.606,
  p10–p12 1.000 kosong); 12/12 pada bar 0.2, 7/12 pada bar 0.6, mean 0.688,
  agregat berbobot hidden 0.652. Klasifikasi minggu 12/12. (R5: mean 0.686,
  whidden 0.651 — satu-satunya perubahan nested adalah p04 0.410→0.433.)
- Gagal di bar 0.6: p01, p02, p04, p05, p06 (ranking flat-riser/viral
  parsial — dekomposisi oracle: oracle-k +0.040, oracle-ranking +0.238;
  ranking adalah pembatas, bukan kebijakan-k).
- In-sample (dilatih 12 minggu): ex1 persis ["g114"] skor 1.000; grade-local
  100/100, 13/13 lolos (result_sha256 9aa8089a…, L1 byte-identical, kit
  level 103). In-sample identik dengan R5 di semua 13 kasus.
- Estimasi hidden (dari skor LOOWO bersarang penuh): lolos ~semua tes bar 0.2,
  ~12/12 minggu breakout pada 0.4 (LOOWO), ~7/12 pada 0.6, 2/2 no-breakout.
  Batas bawah exact binomial satu sisi 95% untuk pass@0.4: 0.779 (bukan
  klaim [12,12] — 0.779 berasal dari LOOWO bersarang 12/12, BUKAN dari
  sintetis 48/51); per kelas 3/3 → 0.368. Bootstrap mean 95% CI [0.567, 0.807]
  hanya deskriptif. Validasi sintetis (51 minggu, komposisi hidden):
  mean 0.680, per kelas none 1.000 / quiet 0.653 / normal 0.507 /
  viral 0.687 — konsisten dengan LOOWO.
- Kalibrasi P(N=0) outer-OOF: Brier **0.0000** (R5: 0.0202 — regresi
  teratasi: inner folds kini memilih geo, dan PB logit-space tidak lagi
  menggelembungkan P(N>0)); P(N=0) ≈ 0.000–0.002 di minggu breakout,
  1.000 di minggu kosong; k=0 tepat 3/3. Uji minggu ambigu (S=−5.23,
  P(none)=0.24, P(quiet)=0.76, dikalibrasi ulang per-20 frac 0.45) +
  kandidat kuat → tidak kosong, kandidat kuat pertama (P(N=0)=0.015);
  kontrol firmly-none (P(none)≈1.00) → tetap kosong. Uji ketahanan
  list-kosong (drop 20% game ×5 seed, buang semua age≤4, noise lognormal
  σ=0.1 ×3 seed; class_sigma 0.5/0.75/1.0): false-empty 0/90,
  false-nonempty 0/30 untuk ketiganya — class_sigma 0.50 dipertahankan.

## Perbaikan kritik R3 (sesi finisher ronde 4, 4 Des 2026 — SEMUA 13 temuan ditangani)
- [x] 1. Seleksi hiperparameter nested penuh: (l2, shrink_c) dipilih per
      outer fold via 3-fold CV inner (bukan grid LOOWO global). Modal:
      c=4 (10/12 fold), l2=0.5 (7/12) → shipped (0.5, 4). Angka LOOWO
      kini estimasi nested penuh (mean 0.693), bukan CV pasca-seleksi.
- [x] 2. Bootstrap [12,12] diganti batas bawah exact binomial satu sisi
      95% (Clopper-Pearson): pass@0.4 12/12 → 0.779; per kelas 3/3 →
      0.368. Bootstrap hanya deskriptif variasi antar-minggu.
- [x] 3. BUG masking nol pra-rilis di proj_total: slope 7-hari hanya dari
      hari ≥ rilis. Counterexample kritik: proj_r 0.33 → 0.016, total
      3020 (visits 300). Nol pasca-rilis tetap observasi. Re-fit penuh.
- [x] 4. BUG basis waktu proyeksi: jam proyeksi mulai di hari positif
      terakhir (offset h = trailing zeros). Peak-then-zero total 4641 →
      2147; dying tail 1976 → 1438.
- [x] 5. Fading tanpa revival: grow floor 0 (dulu +0.02 saat r<0); tren
      negatif meluruh tak-terbatas (dulu membeku setelah dur); grow_w=0
      saat r≤0; game mati (≥3 trailing zeros + r≤0, atau ≥5) tanpa bobot
      grow/plateau. Uji end-to-end spike-lalu-nol.
- [x] 6. Drift: mask nol pra-rilis + shrinkage median kelompok
      (pseudo-count 5). Varian per-day DIUJI (dua skala) dan DITOLAK
      berbasis bukti: tidak mengubah skor practice apa pun tapi merusak
      kontrak ex1 (p(g114) < 0.5, ex1 kosong) — didokumentasikan di
      docstring `_half_log_change`. Total-form dipertahankan.
- [x] 7. Count-combine dinamai jujur "tuned logarithmic pooling" (bukan
      update Bayes atas evidence independen); robustness γ/β tercakup
      perbandingan config inner-fold.
- [x] 8. Dukungan n_dist penuh 0..n_cap via fallback uniform (min
      0.00053, unit test); uji minggu ambigu + kandidat kuat (tidak
      kosong, P(N=0)=0.071) dan kontrol firmly-none (tetap kosong).
- [x] 9. Sigma dukungan terbaru: pengali lemah 1.027 (131 baris OOF,
      disusutkan 50% ke 1); class_sigma=1.00 dikonfirmasi grid LOOWO
      (log-prob terbaik −0.045 di 1.0; pooled mentah 0.968).
- [x] 10. Dekomposisi ranking: oracle-k +0.040, oracle-ranking +0.240;
      capture ternormalisasi 35/53 = 0.660 (R3: 33/53 = 0.623). p06
      tidak dikejar dengan aturan khusus.
- [x] 11. `validate_weights()` lengkap: required keys (tanpa default
      diam-diam), sigma/class_sigma > 0, Platt a > 0, enum rank_variant
      + count_cfg, rentang beta/gamma/mix_w/fb_w, prior/n_dist jumlah 1,
      n_dist kelas cocok. 17 kasus negatif unit-test (semua raise).
- [x] 12. Ranking by logit terkalibrasi (bukan sigmoid yang saturasi);
      id hanya tie-break. Uji id-swap: urutan mengikuti konten game.
- [x] 13. Fitur mati dibersihkan: `stay` dan `last_vs_prev` (duplikat
      `jump`) tidak lagi dikembalikan `game_feats()` (hanya lokal
      diagnostik).
- Hasil: grade-local **100/100, 13/13** (dipertahankan dari R3).
  LOOWO bersarang penuh 12/12 @0.4, 6/12 @0.6, mean 0.693 (R3: 0.697
  pasca-seleksi — seri statistik). Unit test 64/64. Waktu 0.24–0.26
  dtk/kasus, deterministik 2x.
- PAKET SIAP UNTUK KRITIK R4 — belum push, belum submit (sesuai instruksi).

## Perbaikan kritik R4 (sesi finisher ronde 5, 4 Des 2026 — SEMUA 10 temuan ditangani + 1 temuan baru)
- [x] 1. BUG umur 0: satu aturan `_post_release_start = max(0, len − age)`
      di `_half_log_change`/`game_feats`/`proj_total`. Umur 0 → tanpa hari
      pasca-rilis, konsisten dengan `prelaunch_zeros`. Bonus: aturan ini
      memperbaiki bug slice-negatif laten (umur > panjang seri memangkas
      seri diam-diam — ex1 g114). Re-fit penuh. Unit test umur 0.
- [x] 2. BUG game mati masih tumbuh: saat `dead`, laju skenario tren
      dijepit ≤ −decay (dulu `r` positif dari prior minggu bisa menumbuhkan
      game mati). Counterexample ekor-nol + prior minggu positif: total
      tetap di batas decay analitik. Unit test dengan batas analitik.
- [x] 3. Median minggu: `_half_log_change` = None bila <2 observasi
      pasca-rilis (dulu 0.0); median/drift mengeluarkan perubahan tak
      terestimasi; drift syarat ≥4 observasi PASCA-RILIS (dulu 4 hari
      kalender). Re-fit. `chg_support` sebagai fitur diuji, ditolak (netral).
- [x] 4. Fitur transisi nol-ke-positif: 5 kandidat diuji LOOWO — `zjump`
      MERUGIKAN (p02 0.469→0.296), `revive7`/`slope_diff`/`dip_rec`/
      `chg_support` netral → TIDAK diadopsi. Hanya `accel_slope` yang
      dipertahankan (lihat 9).
- [x] 5. Validator dikeraskan: tolak bool sebagai angka di
      `class_centers`/`class_prior`/`n_dist`; nama kelas dibatasi ke
      none/quiet/normal/viral; kunci `n_dist` harus string int polos
      0..18. 6 uji negatif baru (total 23 penolakan validator).
- [x] 6. Per-day drift: perbandingan SETELAH refit penuh + LOOWO bersarang
      + skor resmi (bukan cuma ex1). Per-day kalah (nested 0.664 vs 0.686,
      11/12 @0.4) walau ex1 lolos kali ini → total-form dipertahankan
      dengan bukti LOOWO lengkap.
- [x] 7. Sigma weak-mult: grid 1.0/1.027/1.25 identik (0.688); 2.0 turun
      ke 0.671. Multiplier tak terbedakan di [1.0, 1.25] — nilai fitted
      1.026 dipertahankan TANPA klaim perlindungan.
- [x] 8. Validasi sintetis: 51 minggu rekombinasi per-kelas, komposisi
      hidden — mean 0.679 (none 1.000, quiet 0.643, normal 0.507, viral
      0.693), konsisten dengan LOOWO 0.686. Sampling pool-global pertama
      merusak korelasi minggu (none 0.000) dan didokumentasikan sebagai
      alasan sampling per-kelas.
- [x] 9. Ranking: hanya `accel_slope` diadopsi (LOOWO 0.688 vs 0.686 tanpa
      dia, +1 @0.6). Oracle-ranking gap tetap +0.240 — ranking masih
      pembatas. Tanpa aturan khusus per kasus.
- [x] 10. Count model: kalibrasi gabungan skor + Brier P(N=0) per config
      (shipped geo(1,1,0.01) terbaik bersama: mean 0.688, Brier 0.0000;
      γ=0/pb-only runtuh ke 0.430); tie-break Brier di seleksi count
      inner-fold.
- [x] 11. BARU — prior count disensor di n_cap (ditemukan saat validasi
      R5): prior viral (11..18) diam-diam terbuang bila n_cap < 11 —
      termasuk SEMUA minggu viral (n_cap=10) dan ex1 (n_cap=1), hingga
      ex1 kosong saat p(g114) jatuh ke 0.35. Massa di atas cap kini
      menumpuk di cap; ex1 kembali `["g114"]`; LOOWO tak berubah.
- Hasil: grade-local **100/100, 13/13** (dipertahankan). LOOWO bersarang
  penuh 12/12 @0.4, 7/12 @0.6, mean 0.686 (R4: 0.693 — seri statistik).
  Unit test 89/89. Validasi sintetis 47/51 @0.4. Waktu ~0.19 dtk/kasus,
  deterministik 2x.
- Catatan insiden: restart runtime di tengah R5 menghapus /tmp (semua file
  kerja radar2/radar4/radar5). Pipeline dibangun ulang dari arsip session
  JSONL (work-radar5/recover.py) dan terverifikasi weights.json identik
  byte-per-byte; semua angka validasi di atas di-run ulang pada pipeline
  hasil rebuild. File kerja kini di `~/workspace/makefun-bounty/work-radar5/`
  (durable). Kit lokal level 101; check mencatat situs kini melayani level
  103 — grade-local di-run pada copy level 101 dan lolos 13/13.
- PAKET SIAP UNTUK KRITIK R5 — belum push, belum submit (sesuai instruksi).

## Perbaikan kritik R5 (sesi finisher ronde 6, 4 Des 2026 — SEMUA 11 temuan ditangani)
- [x] 1. BUG count model: `poisson_binomial()` + `_pattern_pass_probs()`
      kini memakai LOGIT terkalibrasi dalam log-space (logaddexp) —
      logit 50 vs 40: P(menang|N=1) = 0.999955 (dulu 0.5 karena sigmoid
      dijepit). Cermin training (`decision_tables`, `case_outputs`,
      `score_games`) ditulis ulang sama. ex1 tetap ["g114"], k=0 tetap
      3/3, grade-local tetap 13/13. Unit test: PB vs brute-force,
      kondisional 50-vs-40, 20 kandidat odds sama + N=18 → E[skor k=10]
      = 0.9 (bukan 0.5).
- [x] 2. BUG shrinkage: bobot median established kini `len(echg)`
      (perubahan TER ESTIMASI), bukan `len(est)`; fallback ke median
      keseluruhan bila echg kosong. Re-fit. Unit test: fallback +
      dukungan parsial (bobot 1, bukan 2).
- [x] 3. Blend konsisten: p = sigmoid(rata-rata logit), rank_key =
      rata-rata logit — ranking dan count sepakat (contoh juri A (10,−2)
      vs B (3,3): blend kini memilih A di keduanya; dulu p memilih B).
      Cabang blend tidak aktif di shipped ridge. Unit test end-to-end
      + catatan: dengan N=1 pasti, choose_k memilih k=2 di KEDUA definisi
      (k=2 pasti lolos bar 0.2) — kuantitas yang membedakan adalah
      probabilitas kondisional, dan itulah yang diuji.
- [x] 4. n_cap didokumentasikan benar (TANPA perubahan perilaku):
      n_cap = min(18, #kandidat), BUKAN 10. Tiga angka dipisah di
      komentar + docstring: jumlah kandidat / maks 10 pick / denominator
      skor yang memangkas di 10. Sensor prior terjadi di atas JUMLAH
      KANDIDAT; prior viral 11–18 TIDAK dibuang bila kandidat ≥18; N
      aktual dipertahankan di conditional Bernoulli.
- [x] 5. BUG laten dead gate: gate kini memakai r7 OBSERVASIONAL
      (sebelum shrinkage): `(trail_zeros ≥ 3 dan r7 ≤ 0) atau trail_zeros
      ≥ 5`. Contoh juri [0,0,0,100,0,0,0] + prior minggu positif: r
      hasil-shrink masih +0.215, tapi total kini di batas decay (769),
      bukan tumbuh. Riser hidup tidak kena gate. Unit test + batas analitik.
- [x] 6. Dukungan slope + window accel: `log_slope_or_none` = None bila
      <3 titik positif (dulu 0.0 yang mengencerkan rate_p50/rate_p90/
      est_p50/denominator growers); accel memakai window [-7:-3] yang
      dibatasi hari pasca-rilis (game baru datar: accel 1.36 → 0.0).
      Re-fit. Unit test: None/0.0, growers 1.0 (bukan 0.5), accel.
- [x] 7. Sigma smoothing: DIBANDINGKAN lalu DITOLAK — sigma kontinu
      log-linear (nnz 4→8, faktor langkah maks ~1.23 vs 1.51) memberi
      skor IDENTIK sampai 4 desimal di cheap LOOWO (0.669/0.633).
      Sigma step dipertahankan; diskontinuitas dicatat sebagai
      keterbatasan. Tidak ada eksperimen lanjutan untuk multiplier yang
      tak teridentifikasi (grid flat sudah diketahui).
- [x] 8. Kalibrasi empty-list: stress test (drop 20% game ×5 seed, buang
      age≤4, noise lognormal σ=0.1 ×3 seed) untuk class_sigma 0.5/0.75/
      1.0: false-empty 0/90, false-nonempty 0/30 untuk KETIGANYA —
      0.50 dipertahankan (juga pilihan inner-fold). Brier P(N=0)
      outer-OOF 0.0202 → **0.0000**. Aturan empty TIDAK diubah untuk
      mempertahankan ex1.
- [x] 9. Ranking: weighted ridge dekat ambang (wnear 2.0/0.5) KALAH
      (−0.008 mean, −1 @0.4); 3 fitur interaksi trajectory × staying
      power MERUGIKAN (spike_x_stay: p02 0.469→0.296; growth7_x_sess:
      p04 0.433→0.303; rate7_x_fav netral tapi dibuang demi parsimoni)
      → SEMUA DITOLAK, 46 fitur R5 dipertahankan. Oracle-ranking gap
      tetap +0.238.
- [x] 10. Dokumen sinkron: docstring 46 fitur; komentar accel_slope
      diperbaiki (kehilangan ~0.002 mean, 1 kelulusan @0.6 — bukan
      0.012/2 @0.4); rata-rata geometrik sigma 0.570 dari bobot final
      (dok R5 0.574 salah; yang benar dari bobot R5 adalah 0.571);
      hash main.py + weights.json di TEST_RESULTS.md; 0.779 dijelaskan
      sebagai batas Clopper-Pearson dari LOOWO bersarang 12/12 (BUKAN
      dari sintetis 48/51); caveat seleksi fitur memakai 12 minggu yang
      sama dinyatakan jujur.
- [x] 11. Kecepatan: rank_games pada snapshot 340 game (maks kontrak):
      **0.132–0.139 dtk** (cap 2 dtk) — ~15× headroom. Denominator di
      `_pattern_pass_probs()` kini di-precompute per (k, n). Tidak ada
      bukti TLE; tidak ada optimasi buta.
- Hasil: grade-local **100/100, 13/13** (dipertahankan, kit level 103,
  result_sha256 9aa8089a…, L1 byte-identical). LOOWO bersarang penuh
  12/12 @0.4, 7/12 @0.6, mean 0.688 (R5: 0.686 — seri statistik; satu-
  satunya perubahan nested: p04 +0.0225). Unit test 118/118 (29 baru
  R6). Validasi sintetis 48/51 @0.4, mean 0.680. Waktu 0.13 dtk/kasus
  (maks kohort), deterministik 2x.
- `makefun check --worktree`: 5 passed, 0 failed, 16 skipped, 5
  submission-phase. Run pertama gagal `entry_source` karena
  `__pycache__/main.cpython-312.pyc` (dari import main.py saat validasi)
  — dihapus, check ulang bersih 5/0. Jangan import main.py dari dir
  paket lagi sebelum submit (atau pakai PYTHONDONTWRITEBYTECODE=1).
- Catatan: shipped (l2=0.5, shrink_c=4) mengikuti modal R5; fold nested
  R6 memilih l2=1.0 di 6/12 — l2 lemah teridentifikasi, skor datar di
  [0.5, 2]; tidak di-refit ke mode yang noisy.
- PAKET SIAP UNTUK KRITIK R6 — belum push, belum submit (sesuai instruksi).

## Status build
- [x] Analisis eksplorasi + pemodelan + validasi LOOWO selesai
- [x] Bobot final ter-fit (12 minggu) — tersimpan di /tmp/radar/weights.json
      (39 fitur, sigma 0.4605) — disalin ke repo sebagai weights.json
- [x] Bobot R2 ter-fit ulang (12 minggu, 45 fitur, l2=1, shrink_c=2,
      decay=0.10, Platt + sigma per kelompok + sigma smoothing nnz=5,
      combiner count geo β=1 γ=1 fb=0.01) — weights.json baru di repo
      (validasi `validate_weights()` lolos)
- [x] main.py (pure stdlib, implementasi desain di atas + weights.json) —
      ditulis di sesi lanjutan 4 Des 2026 lewat tool write (tanpa exec cat
      file kode); port bersih, tanpa exec() seperti fit_final.py
- [x] Uji grade-local --driver process (docker tidak tersedia) — 84/100,
      11/13 kasus lolos (lihat TEST_RESULTS.md)
- [x] README.md, TEST_RESULTS.md, LICENSE MIT
- [x] Arsip session JSONL sesi lanjutan ke sessions-archive/... (98cb4927...jsonl, 291 KB)

## Hasil akhir (sesi lanjutan, 4 Des 2026)
- grade-local --driver process --worktree: **84/100 poin, 11/13 kasus lolos**.
  ex1 1.000 persis ["g114"]; p01 0.469, p03 0.765, p04 0.553, p05 0.637,
  p07 0.581, p08 0.797, p09 0.663, p10–p12 1.000 (list kosong). Gagal: p02
  0.246, p06 0.280 — sama persis dengan kegagalan LOOWO builder (new launch
  4 hari + flat-riser tanpa sinyal). Waktu per kasus 0.05–0.16 dtk (cap 2 dtk);
  determinisme byte-identical 2x per kasus + L1 regrade grade-local.
- Temuan grade-local: run pertama 0/13 karena main.py hard-code /input dan
  /output, padahal process driver memakai MAKEFUN_INPUT_DIR /
  MAKEFUN_OUTPUT_DIR. Diperbaiki: main.py menghormati env var itu, fallback
  ke /input /output (path sandbox asli). Setelah perbaikan: 84/100.
- Catatan: skor di atas in-sample (bobot dilatih 12 minggu); LOOWO lebih
  rendah di p04/p07/p09 — lihat TEST_RESULTS.md. Mesin lokal Python 3.12.3,
  grade-local dijalankan via shim python3.13→3.12.3 (main.py tanpa sintaks
  khusus 3.13; server memakai 3.13.17).
- PAKET SIAP — belum push, belum submit (sesuai instruksi).

## Perbaikan kritik R2 (sesi finisher ronde 3, 4 Des 2026 — SEMUA 9 temuan diterapkan)
- [x] 1. Bug proyeksi t=6.0: level kini di hari positif terakhir window
  (`end_t = pos7[-1][0]`); [100,200,400] → level 400 (dulu 6400). Unit test
  deret eksponensial 3–7 hari: total 14.456 → 293.072, rasio 3-hari/7-hari
  0,049 (buggy ≈ 1).
- [x] 2. Kalibrasi N/P(N=0): 3 model count dibandingkan via inner-OOF
  (kelas saja, PB saja, gabungan geo/mix + fallback uniform); floor 1e-3
  diganti campuran ternormalisasi fb_w=0,01. Counterexample kritik:
  P(N=0) 0,026 → 0,991. Brier P(N=0) outer-OOF 0,000035; k=0 tepat di
  p10–p12 (3/3), tanpa false-empty. Bootstrap per minggu: mean 95% CI
  [0,582, 0,815].
- [x] 3. Drift cohort: drift = rerata perubahan log per game pada interval
  sebanding (bukan total); dua game datar 14 vs 7 obs → drift 0,0000
  (dulu 1,0). Nol teramati dihitung; hari hilang tidak ada di seri.
  Re-fit + re-kalibrasi penuh setelah perubahan (bukan runtime saja).
- [x] 4. Proyeksi fading: skenario tren bertanda (r boleh negatif) +
  bobot tren naik saat r<0 / trailing zeros; level di hari positif
  terakhir (nol akhir tidak diekstrapolasi). Dying [400,300,200,100,0,0,0]
  → r=−0,500, total 1.976 (visits 1.000). Re-fit + kalibrasi ulang.
- [x] 5. Shrinkage: alpha dari dukungan dalam window 7 hari (nnz7 +
  span); prior slope = growers·grower_rate_med + (1−growers)·rate_p50
  (terkondisi keadaan minggu). Sigma dihaluskan di nnz=5 (0,855 → 0,571 →
  0,382). Flag age_le4/age_le7 sertakan umur 0.
- [x] 6. Ranking bar 0,6: regresi logistik berregularisasi (λ=10, fitur
  sama) diuji vs ridge vs blend di outer-OOF — logistik log-loss lebih
  baik (0,0743 vs 0,0814) tapi skor resmi lebih buruk (10/12, mean 0,629
  vs 12/12, 0,697; p01 0,0 karena kosong di minggu quiet). TIDAK diadopsi.
  Capture breakout top-3/6/10 per kelas minggu dilaporkan (16/27/33 dari
  68). p06 TIDAK dipaksa k=9.
- [x] 7. Seleksi model: combiner count dipilih di INNER folds per outer
  fold (nested LOOWO); hiperparameter ridge (l2=1, shrink_c=2, decay=0,10)
  dipilih via grid LOOWO — jujur dicatat di TEST_RESULTS.md sebagai
  cross-validation setelah seleksi (bukan nested penuh). Agregat berbobot
  komposisi hidden 2:6:3:6 = 0,666; per kelas: none 1,000, quiet 0,646,
  normal 0,470, viral 0,672.
- [x] 8. Dokumen + integritas: docstring 49→45 fitur, "Platt-calibrated
  Phi" → sigmoid atas margin z; `norm_cdf()` dihapus; fitur mati
  days_since_peak/peak_frac dihapus dari `extra_feats`. `validate_weights()`
  (nama+urutan fitur, panjang array, sd>0, finite) dipakai `load_weights()`
  dan trainer; prediksi akhir diuji lewat `main.rank_games` yang sama.
- [x] 9. Assert panjang: `validate_weights()` menggagalkan keras bila
  panjang coef/mu/sd/features beda (bukan zip yang memangkas diam-diam).
- Hasil: grade-local **100/100, 13/13** (dari 92/100, 12/13 — p06 lolos
  0,5151 in-sample / 0,4961 LOOWO). LOOWO bersarang 12/12 @0,4, 7/12 @0,6,
  mean 0,697. Unit test 32/32 baru + 20/20 lama. Waktu 0,24–0,26 dtk/kasus,
  deterministik 2x.
- PAKET SIAP UNTUK KRITIK R3 — belum push, belum submit (sesuai instruksi).

## Perbaikan kritik R1 (sesi finisher, 4 Des 2026 — SEMUA 12 temuan diterapkan)
- [x] 1. `class_probs()`: softmax stabil (max-subtraction) + likelihood
  Gaussian; class_probs(±1000, ±10⁶) tanpa error, P(none)>0.999 di −1000.
- [x] 2. `week_feats()`: seri diselaraskan ke hari terakhir + mask hari
  tersedia; `growth7` dari dua paruh seri (seri 7 hari: 1.402, dulu 0).
  Unit test seri campuran 7/14 hari (dua urutan) tanpa IndexError.
- [x] 3. `expected_k()` diganti model bersama (conditional-Bernoulli +
  enumerasi 2^10 + DP): counterexample kritik lolos — E[skor k=2]=0.600
  (dulu 0.36), pilih k=2, bukan kosong.
- [x] 4. Objektif k: maksimalkan rata-rata P(lolos) bar 0.2/0.4/0.6.
  Ablasi LOOWO: kebijakan baru 11/12 vs lama 10/12 (mean 0.671 vs 0.658).
- [x] 5. Kalibrasi OOF: Platt a=1.070 b=−0.265; sigma per kelompok launch
  0.858 vs mapan 0.381 (log-loss 0.0813 vs 0.0831 global).
- [x] 6. Prior kelas hidden 2:6:3:6; pusat S diestimasi ulang; P(none)→1
  saat S sangat negatif (likelihood Gaussian); N_DIST diblend PB kandidat
  (β=1.0), dibatasi eligible, dukung N=1 (ex1 tetap ["g114"]).
- [x] 7. N_DIST diperbarui bukti kandidat (blend PB); N ≤ eligible.
- [x] 8. S pakai median perubahan log per game (med_logchg, bobot 25,
  dipilih via LOOWO log-prob kelas ≈ −0.004, akurasi 12/12); drift total
  tidak lagi dipakai di S.
- [x] 9. Proyeksi: slope negatif diizinkan; level dari fit tren; skenario
  tumbuh/plateau/decay (decay 0.10) ditimbang stay/post-peak; decay +
  shrink_c dipilih via grid LOOWO (c=4, decay=0.10).
- [x] 10. Launch baru: shrinkage kontinu alpha=nnz/(nnz+4) ke laju growers
  minggu itu (tanpa cutoff keras); indikator age≤4/≤7 ditambah sebagai fitur.
- [x] 11. Nol: fitur trail_zeros, active_span, prelaunch_zeros (nol sebelum
  rilis via days_since_release), slope_log1p (nol pasca-rilis dipertahankan).
  Ablasi: membuang kelompok ini menurunkan LOOWO ke 10/12 — dipertahankan.
- [x] 12. Ablasi per kelompok via LOOWO: buang {stay, last_vs_prev,
  peak_frac, days_since_peak} (mean 0.671→0.682, p02 lolos); l2=5 dipertahankan.
- Hasil: grade-local **92/100, 12/13** (hanya p06 0.390, gagal 0.01 —
  diagnosis: k=6 sudah pilihan model terbaik; ranking flat-riser, bukan
  kebijakan-k; tidak dikejar agar tak overfit). LOOWO bersarang 11/12 @0.4.
  Unit test 20/20 lolos. Waktu 0.22–0.26 dtk/kasus, deterministik 2x.
- Catatan: /tmp/radar (common.py/model6.py/fit_final.py builder) sudah tidak
  ada saat sesi ini mulai — fit dibangun ulang dari main.py + weights.json +
  data practice kit (fit.py di /tmp/radar2/, bukan bagian repo).
- PAKET SIAP UNTUK KRITIK R2 — belum push, belum submit (sesuai instruksi).

## BLOKIR — SELESAI di sesi lanjutan
- Hasil exec yang menampilkan kode analisis (/tmp/radar/common.py) gagal
  execution-risk check sistem pada sesi builder. Sesi lanjutan ini
  diotorisasi eksplisit untuk mengimplementasikan main.py dari spesifikasi
  desain (CHECKLIST + file kerja /tmp/radar/). Semua kode entry ditulis
  lewat tool write/edit di sesi ini; tidak ada isi file kode yang ditampilkan
  lewat exec. main.py + grade-local selesai, paket siap.

## Kelemahan jujur
- Minggu quiet (2–4 breakout) paling rapuh: butuh presisi top-1/top-2; satu
  pick salah di posisi 1 bisa menjatuhkan skor di bawah 0.4 (p02: 0.246).
- Breakout "flat lalu naik" (contoh p04 g11256, p07 g75162/g31266) tidak
  terlihat di snapshot — mustahil diprediksi, dan ada 1–3 game seperti ini
  per minggu.
- New launch 1–2 hari data tetap noisy: fav/sess hanya sinyal lemah
  (p01 g46521: 1753 di hari pertama, akhir 81k vs g16897: 798, akhir 612k).
- Klasifikasi minggu bertumpu pada indeks S dari 12 sampel practice; minggu
  hidden di dekat batas (mis. S ≈ −2.5 antara quiet dan none) berisiko salah
  kosong / salah pick.
