
# YOLO ALGORITHM ANTHRACNOSE DISEASE DETECTION

Proyek ini bertujuan untuk mengembangkan sistem deteksi penyakit antraknosa pada buah pisang menggunakan algoritma deteksi objek canggih, yaitu YOLO (You Only Look Once). Penyakit antraknosa, yang disebabkan oleh jamur Colletotrichum musae, dapat menyebabkan kerugian signifikan dalam produksi pisang, sehingga deteksi dini sangat penting untuk mengurangi dampak kerusakan.

Dalam proyek ini, kami akan mengumpulkan dataset gambar buah pisang yang terinfeksi dan sehat, kemudian melakukan anotasi untuk menandai area yang terpengaruh oleh penyakit. Selanjutnya, model YOLO dilatih menggunakan dataset ini untuk mengenali dan mengklasifikasikan kondisi buah pisang secara otomatis.

Hasil revisi dengan protokol terkoreksi (rata-rata ± SD, 3 seed referensi 42/43/44): Precision 0.871 ± 0.015, Recall 0.937 ± 0.006, F1 0.902 ± 0.005, mAP50 0.932 ± 0.012, mAP50:95 0.629 ± 0.010, latensi 12.19 ± 0.53 ms per gambar. Notebook revisi, keluaran per-run (CSV/JSON), dan tabel ringkasan 20 run tersedia di folder [`revision/`](revision/README.md). Bobot `bestModelYolo.pt` / `modelYolo.pt` dan aplikasi Streamlit di repositori ini adalah artefak demo awal dan belum dilatih ulang dengan protokol revisi.

## Screenshots

### Pisang Tanpa Antraknosa
![App Screenshot](https://github.com/Jaystka/ANTHRACNOSE-YOLO/blob/c7ec5d258049f2916ea8f488c34e6d1481f6cfd3/img/Anthracnose_Detection1.png)

### Pisang Dengan Antraknosa
![App Screenshot](https://github.com/Jaystka/ANTHRACNOSE-YOLO/blob/c7ec5d258049f2916ea8f488c34e6d1481f6cfd3/img/Anthracnose_Detection2.png)


## 🔗 Link Demo
[![Streamlit](https://img.shields.io/badge/-Streamlit-FF4B4B?style=flat&logo=streamlit&logoColor=white)](https://anthracnose-yolo.streamlit.app/)
