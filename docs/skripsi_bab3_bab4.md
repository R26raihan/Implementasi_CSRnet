# Ringkasan & Spesifikasi Teknis Skripsi (BAB III & BAB IV)

- **Judul**: *Aplikasi Penunjuk Jalan untuk Menghindari Kerumunan Massa Menggunakan Algoritma Deep Learning (CSRNet) Studi Kasus CCTV Streaming Patung Kuda*
- **Penulis**: Andya Raihan Setiawan (41522010157) — Teknik Informatika, Universitas Mercu Buana (2026)
- **Cakupan Dokumen**: Ekstraksi lengkap **BAB III (Metode Penelitian)** dan **BAB IV (Hasil dan Pembahasan)** dari `skripsi.pdf`.
- **Catatan**: Sub-bab *3.4.2 Perancangan Deteksi Spasial 3D / Fusi Sensor LiDAR* sengaja **diabaikan** sesuai kebutuhan implementasi sistem berbasis CCTV 2D.

---

## BAB III — METODE PENELITIAN

### 3.1 Pendekatan Penelitian
Penelitian menggunakan pendekatan **mixed-methods**:
1. **Analisis Kuantitatif (Deep Learning)**: pelatihan dan evaluasi model **CSRNet** (*Congested Scene Recognition Network*) berbasis *density map* untuk mengestimasi jumlah orang pada kerumunan padat dari frame CCTV, diukur dengan metrik **MAE** (*Mean Absolute Error*) dan **RMSE** (*Root Mean Squared Error*).
2. **Rekayasa Perangkat Lunak (*Software Engineering*)**: pengembangan backend **FastAPI + PyTorch** untuk inferensi real-time, komunikasi client-server via **REST API** dan **WebSocket**, serta aplikasi mobile **Flutter** dengan prinsip *user-centered design*.

### 3.2 Desain Penelitian
Menggunakan model **Waterfall** yang dibagi ke dalam **8 tahapan utama**:
1. **Studi Literatur**: kajian *crowd counting*, CSRNet, dan navigasi mobile real-time.
2. **Pengumpulan & Persiapan Data Publik**: *ShanghaiTech Crowd Counting Dataset* Part A (kerumunan padat) & Part B (kerumunan sedang) dengan anotasi titik kepala (*head annotation*).
3. **Penyusunan Dataset Kustom (Foto Demo Jakarta)**: pengumpulan foto aksi demonstrasi di Jakarta + anotasi kepala manual untuk menghasilkan *ground truth density map* lokal.
4. **Pelatihan & Fine-Tuning Model CSRNet**: *pre-training* pada ShanghaiTech dilanjutkan *fine-tuning* pada dataset kustom Jakarta menggunakan PyTorch.
5. **Evaluasi Model**: pengukuran akurasi dengan MAE dan MSE/RMSE pada dataset publik maupun kustom.
6. **Pengembangan Backend & API**: backend FastAPI untuk inferensi model, kalkulasi ROI, dan integrasi perutean dinamis **OSRM**.
7. **Integrasi Aplikasi Mobile**: frontend Flutter untuk visualisasi kepadatan dan rute alternatif secara real-time.
8. **Pengujian & Validasi Sistem**: uji fungsional, latensi API, akurasi pada ROI Patung Kuda, dan kestabilan sistem.

---

### 3.3 Tahapan Pemrosesan Citra pada CSRNet

#### 3.3.1 Data Augmentation
- Setiap citra pelatihan berukuran $W \times H$ dipotong (*cropping*) menjadi **9 patches** berukuran $\frac{1}{4}$ resolusi asli:
  - **4 patches** dari keempat sudut citra tanpa tumpang tindih (*non-overlapping*).
  - **5 patches** secara acak dari keseluruhan area citra.
- Seluruh 9 patches dicerminkan secara horizontal (*horizontal mirroring*), menghasilkan **18 sampel pelatihan per frame** untuk mencegah *overfitting* dan meningkatkan generalisasi.

#### 3.3.2 Ekstraksi Fitur 2D (*Front-end Layer CNN*)
- Mengadaptasi **VGG-16** dengan menghilangkan seluruh *fully-connected layers* sehingga menjadi struktur konvolusional murni (*pure convolutional structure*).
- Hanya mempertahankan **10 lapisan konvolusi pertama** dan membatasi *max-pooling* menjadi hanya **3 lapisan** (bukan 5 seperti VGG-16 standar) untuk menekan hilangnya resolusi spasial.
- Output *front-end* berupa *spatial feature map* berdimensi $\frac{W}{8} \times \frac{H}{8}$.

#### 3.3.3 Peta Kepadatan (*Back-end Layer Dilated CNN*)
- Menggantikan operasi *pooling* dan *deconvolution* dengan lapisan **dilated convolution** (kernel $3 \times 3$, *dilation rate* $= 2$) untuk memperluas *receptive field* (setara $5 \times 5$) tanpa menurunkan resolusi spasial maupun menambah jumlah parameter.
- Diakhiri dengan lapisan **konvolusi $1 \times 1$** untuk merangkum seluruh kanal fitur menjadi 1 kanal peta kepadatan (*density map*) berukuran $\frac{W}{8} \times \frac{H}{8}$.

#### 3.3.4 Full Arsitektur CSRNet (*End-to-End*)
1. **Input**: frame citra CCTV asli beresolusi $W \times H$.
2. **Data Augmentation** *(fase pelatihan)*: 9 patches ($\frac{1}{4}$ ukuran) + horizontal mirroring $\rightarrow$ 18 sampel/frame.
3. **Front-end CNN**: modifikasi VGG-16 (10 conv + 3 max-pooling) $\rightarrow$ feature map $\frac{W}{8} \times \frac{H}{8}$.
4. **Back-end Dilated CNN**: conv $3 \times 3$ (*dilation rate* $= 2$) + conv $1 \times 1$ $\rightarrow$ *density map* 1 kanal berukuran $\frac{W}{8} \times \frac{H}{8}$.
5. **Output**: total estimasi jumlah massa dihitung melalui penjumlahan (integral) seluruh piksel pada *density map*:

$$C_i = \sum_{l=1}^{L} \sum_{w=1}^{W} z_{l,w}$$

---

### 3.4 Region of Interest (ROI) & Parameter Kelayakan Jalan (*Road Passability*)

Untuk mengisolasi badan jalan utama dari gangguan latar belakang (trotoar, pepohonan, gedung, monumen), sistem menerapkan **binary polygon masking** (*poligon hijau*) pada area aspal jalan.

#### Rumus Kapasitas Maksimal Area ROI (Persamaan 3.1)
$$C_{\max} = \frac{A_{\text{ROI}}}{\alpha}$$

- $C_{\max}$: kapasitas maksimal penampungan manusia di dalam poligon ROI (orang).
- $A_{\text{ROI}}$: luas total poligon jalan dalam jumlah piksel aktif bernilai 1/255 pada matriks masking biner (piksel).
- $\alpha$: konstanta kalibrasi kebutuhan ruang per individu berdasarkan perspektif kamera, ditetapkan sebesar **$1200\ \text{piksel/orang}$**.

#### Rumus Persentase Kepadatan / Okupansi Jalan (Persamaan 3.2)
$$P = \min\left(100\%,\ \left(\frac{C_{\text{ROI}}}{C_{\max}}\right) \times 100\%\right)$$

- $P$: persentase tingkat kepadatan / okupansi spasial area jalan (%).
- $C_{\text{ROI}}$: estimasi jumlah massa aktual hasil penjumlahan piksel *density map* CSRNet khusus di dalam koordinat masking ROI (orang).

#### Pseudocode Perhitungan Area & Deteksi Kerumunan ROI (Gambar 3.8)
```text
ALGORITMA Perhitungan_Area_Dan_Deteksi_Kerumunan
INPUT  : Frame_Citra (H x W), ROI_Points [[x1,y1], ...], Density_Map (64 x 64)
OUTPUT : Luas_Area_Px, Kapasitas_Cmax, CSR_Count, Okupansi_Persen

1. [Scaling Koordinat Poligon ROI]
   FOR EACH point IN ROI_Points:
       Scaled_Polygon.append([point.x * W, point.y * H])
   END FOR

2. [Membuat Mask Biner ROI]
   ROI_Mask <- Matriks_Nol(Tinggi=H, Lebar=W)
   ROI_Mask <- Fill_Poly(ROI_Mask, Scaled_Polygon, Nilai=255)

3. [Menghitung Luas Area Piksel & Kapasitas Cmax]
   Luas_Area_Px   <- Count_Pixels(ROI_Mask == 255)
   Kapasitas_Cmax <- Luas_Area_Px / 1200.0   // 1200 px melambangkan standar luas 1 orang

4. [Menghitung Jumlah Kerumunan (CSRNet) di Dalam ROI]
   ROI_Mask_64 <- Resize(ROI_Mask, Target=(64, 64)) // Sesuaikan resolusi Density Map
   CSR_Count   <- Sum(Density_Map WHERE ROI_Mask_64 == 255)

5. [Menghitung Persentase Okupansi]
   Okupansi_Persen <- (CSR_Count / Kapasitas_Cmax) * 100

RETURN Luas_Area_Px, Kapasitas_Cmax, CSR_Count, Okupansi_Persen
```

#### Ambang Batas Kritis (*Zone-Based Threshold*)
- Ambang batas kritis kelayakan jalan (*road passability*) ditetapkan sebesar **$P \ge 50\%$**.
- Jika okupansi mencapai $\ge 50\%$, ruas jalan ditetapkan berstatus **tertutup total (*impassable*)**, sistem mengunci segmen jalan tersebut dan memicu OSRM membuat rute pengalihan (*detour*).
- Contoh uji empiris: $C_{\text{ROI}} = 267{,}8\ \text{orang} \Rightarrow P = 63{,}62\% \ge 50\%$ $\rightarrow$ jalur otomatis dikunci.

---

### 3.4.1 Deteksi Objek dan Analisis Aliran Massa (YOLO + DeepSORT)

Untuk melengkapi estimasi kepadatan total CSRNet, sistem menambahkan cabang **analisis mikroskopis** guna mendeteksi dan melacak pergerakan individu (*crowd flow*):

1. **Deteksi Objek (YOLO — 5 Tahap, ~12 ms/frame)**:
   - **Input**: resize frame CCTV ke standar $640 \times 640$ piksel.
   - **Backbone**: ekstraksi fitur menggunakan blok **C2f** dan **SPPF**.
   - **Neck (PANet)**: penggabungan fitur multi-skala (menangani orang dekat/besar hingga jauh/kecil).
   - **Head (*Decoupled Head*)**: memisahkan jalur **Klasifikasi** (kelas objek, mis. *person*) dan **Regresi** (koordinat *bounding box*).
   - **Output**: filter **NMS** (*Non-Maximum Suppression*) menyisakan satu kotak terbaik per objek.
2. **Multi-Object Tracking (DeepSORT — 4 Langkah)**:
   - **Kalman Filter**: memprediksi posisi objek pada frame berikutnya berdasarkan kecepatan dan arah gerak.
   - **Re-Identification (Re-ID / "KTP Visual")**: mengekstraksi fitur penampilan menjadi vektor **128-dimensi** (baju, warna, bentuk tubuh).
   - **Matching Cascade**: pencocokan jarak (*Mahalanobis Distance*) + kemiripan penampilan (*Cosine Similarity*) untuk mencegah *ID switch*.
   - **Manajemen Tracker**: mempertahankan ID saat terjadi *occlusion* sementara (misalnya menunggu hingga **30 frame**) sebelum menghapus ID yang tidak muncul kembali.

---

### 3.4.2 Logika Penentuan Rute Dinamis (Integrasi OSRM)
*(Sub-bab 3.4.3 pada naskah skripsi)*

Alur pengambilan keputusan rute dinamis:
1. **Permintaan Rute & Akuisisi Visual**: pengguna meminta rute dari titik A ke B $\rightarrow$ Backend Server menarik frame CCTV terkini dan menjalankan inferensi CSRNet pada ROI.
2. **Evaluasi Kondisi Kepadatan Berbasis ROI (*Decision Making*)**:
   - **Skenario Normal ($P < 50\%$)**: jalan dapat dilalui $\rightarrow$ OSRM mengembalikan rute standar tercepat/terpendek.
   - **Skenario Waspada & Kritis ($P \ge 50\%$ hingga mendekati $80\%$)**: area dikunci sebagai `blocked area` $\rightarrow$ server menyisipkan parameter restriksi (`exclude`) ke OSRM agar mencari rute alternatif (*detour*) yang sepenuhnya menghindari poligon Patung Kuda.
3. **Penyajian Navigasi**: rute final dikirim ke aplikasi mobile dalam format **Polyline** atau **GeoJSON**.

#### Pseudocode Logika Blokir Rute (Gambar 3.13)
```text
ALGORITMA Pengolahan_Data_Kerumunan_Dan_Rute
INPUT  : Frame_Kamera, ROI_Points, Route_Points, Threshold_Crowd, Threshold_Jarak
OUTPUT : Jumlah_Kerumunan, Status_Rute, Unsafe_Segments

1. [Pra-Pemrosesan ROI]
   ROI_Mask <- Create_Mask_Polygon(ROI_Points)
   C_max    <- Count_Pixels(ROI_Mask) / 1200.0

2. [Estimasi Kerumunan CSRNet]
   Density_Map      <- CSRNet_Infering(Frame_Kamera)
   Jumlah_Kerumunan <- Sum(Density_Map WHERE ROI_Mask == TRUE)
   Persen_Kapasitas <- (Jumlah_Kerumunan / C_max) * 100

3. [Deteksi Area Terblokir]
   IF (Jumlah_Kerumunan >= Threshold_Crowd) OR (Persen_Kapasitas >= 50%) THEN
       Tandai Kamera SEBAGAI Blocked_Area
   END IF

4. [Validasi Jarak Rute (Haversine)]
   FOR EACH Point IN Route_Points:
       FOR EACH Cam IN Blocked_Area:
           Jarak <- Haversine_Distance(Point, Cam.Location)
           IF Jarak <= Threshold_Jarak THEN
               Simpan Point KE Unsafe_Segments
           END IF
       END FOR
   END FOR

5. [Keputusan Rute]
   Status_Rute <- IF (Unsafe_Segments KOSONG) THEN "AMAN" ELSE "TIDAK AMAN"

RETURN Jumlah_Kerumunan, Status_Rute, Unsafe_Segments
```

---

### 3.4.3 Arsitektur Utuh Sistem (*Full System Architecture*)
*(Sub-bab 3.4.4 pada naskah skripsi)*

1. **Blok Masukan (*Input*)**: streaming CCTV area pemantauan $\rightarrow$ ekstraksi frame real-time.
2. **Modul Computer Vision (Pemrosesan Paralel AI)**:
   - **Cabang Atas — Analisis Makroskopis (Kepadatan Total)**:
     `Masking ROI` $\rightarrow$ `CSRNet (VGG-16 + Dilated CNN)` $\rightarrow$ `Density Map` $\rightarrow$ `Kalkulasi Persentase ROI` ($P = \frac{C_{\text{ROI}}}{C_{\max}} \times 100\%$).
   - **Cabang Bawah — Analisis Mikroskopis (Aliran Massa)**:
     `YOLO (C2f + Decoupled Head + NMS)` $\rightarrow$ `Bounding Box & Koordinat` $\rightarrow$ `DeepSORT (Kalman Filter + Re-ID Matching)` $\rightarrow$ `ID Unik & Trajectory (Arah Aliran Massa)`.
3. **Modul Routing & Backend (*Decision Maker*)**:
   - $P \ge 50\%$ (*Padat*) $\rightarrow$ OSRM Engine merancang **Rute Alternatif** dengan parameter `exclude`.
   - $P < 50\%$ (*Lancar*) $\rightarrow$ OSRM Engine memberikan **Rute Standar** tercepat.
4. **Output Final**: peta digital navigasi dinamis pada aplikasi mobile pengguna.

---

### 3.4.4 Skema Peralihan Arus Lalu Lintas Otomatis saat Demo $\ge 50\%$
*(Sub-bab 3.4.5 pada naskah skripsi)*

#### Pseudocode Peralihan Arus Lalu Lintas Otomatis (Gambar 3.15)
```text
ALGORITMA Peralihan_Arus_Lalu_Lintas_Otomatis
INPUT  : Start_Point, End_Point, Active_Cameras, Threshold_Capacity = 50.0%
OUTPUT : Status_Rute, Jalur_Utama, Jalur_Alternatif, Warning_Nodes

1. [Deteksi Kerumunan & Blokir Node Jalan]
   Blocked_Nodes <- Empty_List()
   FOR EACH Cam IN Active_Cameras:
       Capacity_Pct <- (Cam.Crowd_Count / Cam.C_max) * 100
       IF Capacity_Pct >= 50.0 THEN
           Blocked_Nodes.append({
               Cam_ID: Cam.id,
               Location: (Cam.Latitude, Cam.Longitude),
               Status: "TERPADATI_DEMO"
           })
       END IF
   END FOR

2. [Request Rute Awal (OSRM Routing Engine)]
   Primary_Route <- Get_OSRM_Route(Start_Point, End_Point)

3. [Validasi Jarak Rute Terhadap Node Terblokir (Haversine)]
   Unsafe_Segments <- Empty_List()
   FOR EACH Point IN Primary_Route.Points:
       FOR EACH Node IN Blocked_Nodes:
           Dist <- Haversine_Distance(Point, Node.Location)
           IF Dist <= 50.0 Meters THEN
               Unsafe_Segments.append(Point)
           END IF
       END FOR
   END FOR

4. [Skema Eksekusi Peralihan Arus]
   IF Length(Unsafe_Segments) > 0 THEN
       Status_Rute <- "DIBLOKIR_DEMO"

       // Hitung Rute Alternatif Memutar (Avoidance Routing)
       Alternative_Route <- Get_OSRM_Alternative_Route(
           Start_Point,
           End_Point,
           Exclude_Nodes = Blocked_Nodes
       )

       // Visualisasi Peta
       Render_Red_Polyline(Primary_Route)         // Tandai rute utama macet/bahaya
       Render_Green_Polyline(Alternative_Route)   // Rekomendasi jalur dialihkan
       Render_Warning_Circles(Blocked_Nodes)      // Tampilkan radius kerumunan demo

       RETURN Status_Rute, Primary_Route, Alternative_Route, Unsafe_Segments
   ELSE
       Status_Rute <- "AMAN"
       Render_Green_Polyline(Primary_Route)
       RETURN Status_Rute, Primary_Route, NULL, NULL
   END IF
END ALGORITMA
```

**Teknik Inti yang Digunakan**:
- **Spatial Polygon Masking (`cv2.fillPoly`)**: membatasi analisis hanya pada badan jalan/ROI.
- **Capacity Ratio Thresholding ($\ge 50\%$)**: memicu status `blocked node` saat okupansi $\ge 50\%$.
- **Haversine Proximity Checking ($R \le 50\ \text{meter}$)**: menghitung jarak *great-circle* antara titik rute dan koordinat kamera terblokir.
- **Dynamic Route Avoidance**: menandai rute utama merah dan menyajikan rute alternatif hijau yang menghindari node demo.

---

### 3.5 Subjek, Instrumen, Pengumpulan Data, Analisis & Prosedur Penelitian
*(Sub-bab 3.4–3.8 pada naskah skripsi)*

- **Subjek & Data Penelitian**:
  - **Data Sekunder**: *ShanghaiTech Crowd Counting Dataset* (Part A kerumunan padat & Part B kerumunan sedang).
  - **Data Primer**: dataset kustom foto aksi demonstrasi Jakarta (anotasi kepala manual $\rightarrow$ *density map* via Gaussian kernel untuk *fine-tuning*) serta streaming CCTV **Bali Tower** area Patung Kuda Jakarta (RTSP/embed).
- **Instrumen Penelitian**:
  - **Perangkat Lunak**: Python, PyTorch (CSRNet & MSCNN), OpenCV, NumPy, Matplotlib, FastAPI, Flutter, OSRM.
  - **Perangkat Keras Eksperimen Skripsi**: Intel Core i5 Gen-10, RAM 16 GB, GPU NVIDIA GeForce GTX 1650Ti.
- **Teknik Analisis Data**:
  - **Kuantitatif**: evaluasi akurasi dan ketahanan galat menggunakan **MAE**, **MSE**, dan **RMSE**.
  - **Fungsional**: uji capture frame real-time, prediksi pada ROI Patung Kuda, tampilan mobile Flutter, dan responsivitas rute dinamis OSRM.
- **Prosedur Penelitian (5 Tahap)**: Studi Literatur & Persiapan Data $\rightarrow$ Pembuatan Ground Truth Lokal $\rightarrow$ Pre-training & Fine-tuning Model $\rightarrow$ Evaluasi & Pengujian Kontekstual (CCTV + ROI) $\rightarrow$ Integrasi & Validasi Sistem (FastAPI + Flutter).

---

### 3.6 Metode Pembanding (MSCNN) & Evaluasi Hasil
*(Sub-bab 3.9, 3.8.1–3.8.3, 3.9–3.10 pada naskah skripsi)*

- **Arsitektur Pembanding — MSCNN** (*Multi-scale Convolutional Neural Network*, Zeng et al., 2017):
  - Arsitektur jalur tunggal (*single-column*) dengan modul **Multi-Scale Blob** berisi 4 filter konvolusi paralel: $9 \times 9$ (*Large RF*), $7 \times 7$ (*Medium RF*), $5 \times 5$ (*Small RF*), dan $3 \times 3$ (tekstur mikro padat).
  - Fusi fitur multi-skala (Persamaan 3.3):
    $$X_{ms} = \text{Concat}\big(\phi_{3\times 3}(X),\ \phi_{5\times 5}(X),\ \phi_{7\times 7}(X),\ \phi_{9\times 9}(X)\big)$$
  - Regresi peta kepadatan dengan MLP Conv $1 \times 1$ (Persamaan 3.4):
    $$Y_{\text{MSCNN}}(m, n) = \sum_{k=1}^{K} f_k\big(X(m, n);\ \Theta_k\big)$$
  - *Scale-Relevant Density Maps*: $F(x) = \sum_{i=1}^{M} \delta(x - x_i) * G_{\sigma_i}$ dengan $\sigma_i = \beta \overline{d}_i$ ($\beta \approx 0{,}3$).
  - Fungsi loss Euclidean (Persamaan 3.5):
    $$L(\Theta) = \frac{1}{2N} \sum_{i=1}^{N} \|F(X_i; \Theta) - F_i\|_2^2$$
  - Metrik galat (Persamaan 3.6 & 3.7):
    $$\text{MAE} = \frac{1}{N}\sum_{i=1}^{N} |z_i - \hat{z}_i|, \qquad \text{RMSE} = \sqrt{\frac{1}{N}\sum_{i=1}^{N} (z_i - \hat{z}_i)^2}$$
- **Skenario Pengujian Pembanding**: kedua model dilatih pada *ShanghaiTech* dengan skema pembagian data, parameter, dan resolusi citra seragam; khusus CSRNet ditambahkan *fine-tuning* pada dataset kustom foto demo Jakarta.
- **Rencana Waktu Pelaksanaan (Tabel 3.1)**: direncanakan selama **10 bulan** (Bulan 1: studi literatur; Bulan 2–3: pengumpulan data; Bulan 4–5: pra-pemrosesan; Bulan 5–6: pelatihan CSRNet; Bulan 6–7: pengujian model & integrasi mobile; Bulan 8: uji coba & validasi; Bulan 9–10: evaluasi & revisi).

---

## BAB IV — HASIL DAN PEMBAHASAN

### 4.1 Deskripsi Data dan Skenario Pengujian
- **Data Pelatihan**: *ShanghaiTech Crowd Counting Dataset* (ditambah *fine-tuning* dataset kustom demonstrasi Jakarta).
- **Data Pengujian**: frame citra yang diekstraksi dari video streaming CCTV kawasan **Patung Kuda, Jakarta** (mencakup variasi kerumunan rendah, sedang, padat, sudut pandang kamera, dan pencahayaan).
- **Prinsip Uji Adil**: data uji identik, resolusi citra sama, dan lingkungan perangkat keras/lunak seragam untuk CSRNet maupun MSCNN.
- **Alur Pengujian**: Akuisisi video CCTV $\rightarrow$ Ekstraksi frame berkala $\rightarrow$ Pra-pemrosesan (resize & normalisasi) $\rightarrow$ Inferensi CSRNet & MSCNN $\rightarrow$ Integrasi *density map* $\rightarrow$ Evaluasi metrik.

---

### 4.2 Hasil Pengujian Prediksi Kerumunan CSRNet dan MSCNN

#### 4.2.1 Evaluasi Performa Kuantitatif Model (Tabel 4.1)
Pengujian *standalone* pada citra pengujian utuh:

| Arsitektur Model | MAE | RMSE | Peringkat Performa |
| --- | ---: | ---: | :---: |
| **CSRNet (Diusulkan)** | **58,76** | **108,35** | **1** |
| MSCNN | 962,93 | 1275,49 | 2 |

- **Analisis**: CSRNet jauh mengungguli MSCNN baik dalam akurasi rata-rata (**MAE 58,76** vs **962,93**) maupun stabilitas terhadap kesalahan ekstrem (**RMSE 108,35** vs **1275,49**). Galat tinggi pada MSCNN disebabkan hilangnya detail spasial akibat *downsampling/pooling* pada *Multi-Scale Blob*, sedangkan CSRNet menjaga resolusi spasial melalui *dilated convolution*.

#### 4.2.2 Analisis Kualitatif Visualisasi Density Map
- **Perbandingan 5 Prediksi Terbaik (Gambar 4.1)**:
  - **CSRNet**:
    - Top 1: GT `150` vs Pred `149,5`
    - Top 2: GT `168` vs Pred `170,7`
    - Top 3: GT `282` vs Pred `285,0`
    - Top 4: GT `121` vs Pred `116,4`
    - Top 5: GT `313` vs Pred `305,2`
    - Pendaran *heatmap* terlokalisasi tepat di atas massa dan peka mengabaikan latar belakang (spanduk demo, bendera, pepohonan).
  - **MSCNN**:
    - Top 1: GT `523` vs Pred `542,4`
    - Top 2: GT `886` vs Pred `975,6`
    - Top 3: GT `1253` vs Pred `1352,6`
    - Top 4: GT `262` vs Pred `372,3`
    - Top 5: GT `836` vs Pred `994,4`
    - Cenderung *overestimation*, pendaran buram (*blurry*), dan mudah terkecoh tekstur latar belakang (bendera berkibar, asap, kendaraan).
- **Performa Keseluruhan pada Dataset Demo Jakarta (Gambar 4.2)**:
  - **CSRNet**: MAE keseluruhan **`301,8`**, RMSE **`896,3`** — titik prediksi menempel sangat dekat dengan garis *Perfect Prediction* pada rentang `0–2.000` orang.
  - **MSCNN**: MAE keseluruhan **`1.192,2`**, RMSE **`1.533,5`** — muncul *outliers* ekstrem melompat hingga `4.000–5.000` orang pada kepadatan aktual rendah (`0–1.000` orang).

#### 4.2.3 Evaluasi Model Berbasis Region of Interest (ROI)
- Masking poligon ROI berwarna hijau pada badan jalan utama Patung Kuda berhasil membuang *false positive* dari monumen air mancur, pepohonan, trotoar, dan gedung.
- Pada sampel pengujian (Gambar 4.3):
  - Estimasi massa dalam ROI: **$C_{\text{ROI}} = 267{,}8\ \text{orang}$**
  - Persentase kepadatan ROI: **$P = 63{,}62\%$**
- Karena $63{,}62\% \ge 50\%$, segmen jalan otomatis ditandai **padat (*congested*)** dan dikirim sebagai *weight penalty / exclude* ke OSRM.

#### 4.2.4 Evaluasi Pipeline Kompleks Sistem secara Utuh (*Full Architecture*)
- Pengujian sekuensial integrasi **YOLO + DeepSORT + ROI + CSRNet + OSRM** (Gambar 4.4) menunjukkan:
  - **YOLO + DeepSORT** menjaga konsistensi *tracking ID* dan menekan *ID switches* saat oklusi parsial untuk memantau pergerakan lokal.
  - **CSRNet** merekonstruksi akumulasi densitas pada area dengan oklusi berat atau distorsi perspektif di mana *bounding box* individu sulit dibentuk.
  - Sinergi kedua pendekatan menghasilkan estimasi $C_{\text{ROI}}$ yang stabil sebagai pemicu real-time pengalihan rute OSRM saat okupansi melewati $50\%$.

---

### 4.3 Penentuan Batas Maksimal dan Minimal Kerumunan Penutup Jalan Merdeka Barat

Berdasarkan pendekatan *computer vision* berbasis resolusi piksel ROI kamera CCTV Patung Kuda:

1. **Batas Maksimal Kerumunan / Kapasitas Penuh ($C_{\max}$)**:
   $$C_{\max} = \frac{A_{\text{ROI}}}{\alpha} = \mathbf{421\ \text{orang}} \qquad (\alpha = 1200\ \text{piksel/orang})$$
2. **Batas Minimal Penutupan Jalan (Ambang Batas Kritis 50%)**:
   $$C_{\text{kritis}} = 50\% \times C_{\max} = 0{,}5 \times 421 \approx \mathbf{211\ \text{orang}}$$
3. **Implementasi pada Keputusan Sistem**:
   $$P = \left(\frac{267{,}8}{421}\right) \times 100\% = \mathbf{63{,}62\%}$$
   Karena $267{,}8 > 211$ orang ($63{,}62\% > 50\%$), sistem menghentikan rute standar dan menginstruksikan OSRM menghasilkan rute alternatif yang menghindari ruas Jalan Medan Merdeka Barat.

---

### 4.4 Proses Penentuan Region of Interest (ROI) untuk Lokalisasi Area Kerumunan
Dilaksanakan melalui **4 tahapan terukur**:
1. **Analisis Bidang Pandang Kamera (*Field of View Analysis*)**: memisahkan *foreground* relevan (badan jalan utama) dari *background* (gedung, langit, trotoar, monumen).
2. **Pemetaan Koordinat Poligon Spasial $(x, y)$**: menarik titik batas mengikuti kontur aspal (berbentuk trapesium/asimetris akibat perspektif kamera) menjadi poligon tertutup.
3. **Transformasi ke Matriks Masking Biner 2D**: matriks seukuran resolusi citra asli dengan nilai `1` (putih/aktif) di dalam poligon dan `0` (hitam/diabaikan) di luar poligon.
4. **Filterisasi Input pada Model Inferensi**: perkalian *element-wise* antara matriks mask biner dan input/peta fitur sehingga baik CSRNet maupun YOLO hanya menghitung massa di badan jalan.

---

### 4.5 Mekanisme Penentuan Rute Aman Menghindari Kerumunan Massa
Dieksekusi otomatis di sisi *backend* melalui **4 tahapan komputasi spasial**:
1. **Pemetaan Zona Restriksi Dinamis (*Dynamic Geofencing*)**: ketika $P \ge 50\%$, koordinat lintang-bujur ruas Jalan Medan Merdeka Barat (Patung Kuda) dikunci sebagai `blocked area` di memori spasial backend.
2. **Intervensi pada Mesin Perutean (*OSRM Exclude Parameter*)**: backend menyisipkan atribut `exclude` berisi zona restriksi pada permintaan routing ke OSRM untuk memutus graf jalan area terdampak.
3. **Kalkulasi Ulang Rute Alternatif (*Detour Generation*)**: OSRM mengeksplorasi cabang graf jalan lain dan memilih rute pengalihan terpendek/tercepat yang tidak bersinggungan dengan zona restriksi.
4. **Proyeksi Rute Aman ke Antarmuka Pengguna**: geometri rute dienkode ke format **Polyline** atau **GeoJSON** dan ditampilkan langsung pada aplikasi mobile pengguna.
