# Klasifikasi Kondisi Robot

Proyek akhir Artificial Intelligence DTETI 2026 — Bintang Adhitya, 518604. Tugasnya memprediksi satu kondisi dominan robot berdasarkan telemetri simulasi: normal, gangguan motor, selip roda, atau gangguan sensor.

Model 08 mengambil rata-rata probabilitas TabM dan XGBoost dengan bobot 50:50. XGBoost juga memakai selisih suhu motor dan deviasi sembilan pembacaan sensor terhadap perkiraan kondisi normal. Rata-rata macro F1 validasi lima fold adalah 0,8066 dan 0,8085 pada dua pembagian. Skor public Kaggle adalah 0,779130.

## Isi paket

| Keperluan | Berkas |
|---|---|
| Submission Kaggle | [submission_model_08.csv](submission/submission_model_08.csv) |
| Skor dan standing | [LEADERBOARD.md](kaggle/LEADERBOARD.md) |
| Notebook yang bisa dijalankan | [model_08_fix.ipynb](model_08_fix.ipynb) |
| Alternatif Python tanpa notebook | [model_08.py](model_08.py) |
| Materi presentasi lima menit | [Presentasi_Final.pdf](presentasi/Presentasi_Final.pdf) |

## Regenerasi CSV

1. Unduh [data kompetisi](https://www.kaggle.com/competitions/robot-condition-classification-challenge/data) melalui akun yang memiliki akses. Simpan dengan nama `robot-condition-classification-challenge.zip` di folder repo. ZIP harus memuat `train.csv`, `test.csv`, dan `sample_submission.csv` di tingkat teratas. Dataset tidak disertakan dalam paket.
2. Gunakan Python 3.12. Buat lingkungan virtual bila diperlukan, lalu jalankan `python -m pip install -r requirements.txt` dengan interpreter yang sama seperti kernel notebook.
3. Jalankan semua sel `model_08_fix.ipynb` dari atas atau jalankan `python model_08.py` di folder repo. Batas dua thread CPU dan seed tetap mengikuti implementasi final.
4. Hasil baru muncul sebagai `submission_model_08.csv` di folder repo. Bandingkan dengan file yang disertakan di folder `submission/`. CSV harus berisi 4.081 baris dengan dua kolom `Id,fault_type`, label sah, serta urutan ID yang sama dengan template. Skrip memeriksa ID, label, dan kolom sebelum menulis.

## Referensi implementasi

- [TabM](https://github.com/yandex-research/tabm)
- [RTDL numerical embeddings](https://github.com/yandex-research/rtdl-num-embeddings)
- [XGBoost](https://xgboost.readthedocs.io/en/stable/)
