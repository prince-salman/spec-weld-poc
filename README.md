# SPEC-WELD: Prototipe Simulasi Inspeksi Visual Las Terikat Standar

Prototipe simulasi awal (*Proof of Concept*) untuk **National Welding Essay Competition (NWEC) 2026** (Jurusan Teknik Metalurgi Universitas Sultan Ageng Tirtayasa bekerja sama dengan Asosiasi Pengelasan Indonesia Cabang Banten), Subtema 3: *AI untuk Prediksi Kualitas Hasil Las*.

## Fitur Utama
1. **Simulator Audit VT & Penampang 2,5D (`index.html`)**: Evaluasi deterministik ukuran takik (*undercut* 5011), penguatan las berlebih (*excess weld metal* 502), pori permukaan (2017), dan retak permukaan (100) mengacu pada **ISO 5817:2023** (Level B, C, D) serta **AWS D1.1/D1.1M:2025 Tabel 8.1** (beban statis dan siklik transversal), lengkap dengan zona aman ketidakpastian (*guardband* ±2σm) untuk eskalasi ke *Welding Inspector*.
2. **Skrip Validasi Komputasi (`sim_specweld.py`)**: Simulasi Monte Carlo (*N* = 2.000 sambungan *butt weld*, 500 ulangan *bootstrap* 95% CI) yang membandingkan inspeksi visual manual, AI 2D *black-box* murni, dan kerangka SPEC-WELD termasuk uji stres permukaan kotor (*negative result disclosure*).
3. **Kalkulator Kelayakan Ekonomi**: Model finansial terbuka (Hardware BOM, Full CAPEX, OPEX, B/C Ratio 3 tahun, *payback period*) untuk bengkel fabrikasi baja menengah.

## Catatan Transparansi
Repositori dan aplikasi web ini merupakan **prototipe simulasi awal (Proof of Concept)** dan bukan pengganti kalibrasi perangkat keras lapangan maupun otoritas sertifikasi *Welding Inspector*.
