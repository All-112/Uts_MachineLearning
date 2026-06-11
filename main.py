import math

# ==========================
# FUNGSI SIGMOID & NORMALISASI
# ==========================7

def sigmoid(z):
    # Clipping agar tidak overflow
    z = max(-500, min(500, z))
    return 1 / (1 + math.exp(-z))

def normalisasi(X):
    """Min-Max Normalization: skalakan setiap fitur ke rentang [0, 1]"""
    n_fitur = len(X[0])
    min_val = [float('inf')] * n_fitur
    max_val = [float('-inf')] * n_fitur

    for baris in X:
        for j in range(n_fitur):
            if baris[j] < min_val[j]:
                min_val[j] = baris[j]
            if baris[j] > max_val[j]:
                max_val[j] = baris[j]

    X_norm = []
    for baris in X:
        baris_norm = []
        for j in range(n_fitur):
            rentang = max_val[j] - min_val[j]
            if rentang == 0:
                baris_norm.append(0.0)
            else:
                baris_norm.append((baris[j] - min_val[j]) / rentang)
        X_norm.append(baris_norm)

    return X_norm, min_val, max_val

def normalisasi_baru(data_baru, min_val, max_val):
    """Normalisasi data baru menggunakan min/max dari traisning"""
    hasil = []
    for j in range(len(data_baru)):
        rentang = max_val[j] - min_val[j]
        if rentang == 0:
            hasil.append(0.0)
        else:
            hasil.append((data_baru[j] - min_val[j]) / rentang)
    return hasil

# ==========================
# MEMBACA DATASET
# ==========================

# Nama kolom dataset (13 fitur + 1 target)
# Kolom: age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal, target
NAMA_FITUR = [
    "age",       # Usia (tahun)
    "sex",       # Jenis kelamin (1=laki, 0=perempuan)
    "cp",        # Tipe nyeri dada (1-4)
    "trestbps",  # Tekanan darah istirahat (mmHg)
    "chol",      # Kolesterol serum (mg/dl)
    "fbs",       # Gula darah puasa > 120 mg/dl (1=ya, 0=tidak)
    "restecg",   # Hasil EKG istirahat (0-2)
    "thalach",   # Detak jantung maksimum
    "exang",     # Nyeri dada akibat olahraga (1=ya, 0=tidak)
    "oldpeak",   # Depresi ST akibat olahraga
    "slope",     # Kemiringan segmen ST puncak (1-3)
    "ca",        # Jumlah pembuluh darah besar (0-3)
    "thal",      # Kondisi Aliran  (3=normal, 6=fixed defect, 7=reversible defect)
]

file = open("processed.cleveland.data", "r")
data = file.readlines()
file.close()

X = []
y = []
data_dilewati = 0

for baris in data:
    kolom = baris.strip().split(",")

    # Lewati baris yang punya nilai '?' (missing value)
    if '?' in kolom:
        data_dilewati += 1
        continue

    try:
        fitur = [float(kolom[i]) for i in range(13)]
        target_asli = int(float(kolom[13]))

        # Konversi ke biner: 0 = tidak sakit, 1 = sakit (semua nilai > 0)
        target = 0 if target_asli == 0 else 1

        X.append(fitur)
        y.append(target)
    except:
        data_dilewati += 1

print("=" * 60)
print("INFO DATASET")
print("=" * 60)
print(f"Total Data     : {len(X)}")
print(f"Data Dilewati  : {data_dilewati} (missing value)")
print(f"Jumlah Fitur   : {len(NAMA_FITUR)}")
print(f"Target 0 (Tidak Sakit): {y.count(0)}")
print(f"Target 1 (Sakit)      : {y.count(1)}")

# ==========================
# PEMBAGIAN DATA
# ==========================

jumlah_training = int(len(X) * 0.8)

X_train_raw = X[:jumlah_training]
y_train     = y[:jumlah_training]
X_test_raw  = X[jumlah_training:]
y_test      = y[jumlah_training:]

print(f"\nTraining Data  : {len(X_train_raw)}")
print(f"Testing Data   : {len(X_test_raw)}")

# ==========================
# NORMALISASI
# ==========================

X_train, min_val, max_val = normalisasi(X_train_raw)
X_test = [normalisasi_baru(baris, min_val, max_val) for baris in X_test_raw]

# ==========================
# INISIALISASI BOBOT
# ==========================

n_fitur = len(NAMA_FITUR)
w = [0.0] * n_fitur
b = 0.0

learning_rate = 0.01
epochs = 500

print("\n" + "=" * 60)
print("TRAINING MODEL (Logistic Regression - 13 Fitur)")
print("=" * 60)

# ==========================
# TRAINING
# ==========================

for epoch in range(epochs):
    total_loss = 0.0
    for i in range(len(X_train)):
        fitur = X_train[i]
        target = y_train[i]

        # Hitung z = w.x + b
        z = sum(w[j] * fitur[j] for j in range(n_fitur)) + b

        prediksi = sigmoid(z)

        # Error
        error = target - prediksi

        # Update bobot dengan gradient descent
        for j in range(n_fitur):
            w[j] = w[j] + (learning_rate * error * fitur[j])
        b = b + (learning_rate * error)

        # Hitung loss (log loss)
        prediksi = max(1e-9, min(1 - 1e-9, prediksi))
        if target == 1:
            total_loss -= math.log(prediksi)
        else:
            total_loss -= math.log(1 - prediksi)

    # Tampilkan progress setiap 100 epoch
    if (epoch + 1) % 100 == 0:
        loss_rata = total_loss / len(X_train)
        print(f"Epoch {epoch+1:4d}/{epochs} | Loss: {loss_rata:.4f}")

print("\nBobot Setelah Training:")
for j in range(n_fitur):
    print(f"  w_{NAMA_FITUR[j]:10s} = {w[j]:.6f}")
print(f"  b = {b:.6f}")

# ==========================
# EVALUASI TESTING
# ==========================

benar = 0
TP = 0
TN = 0
FP = 0
FN = 0

for i in range(len(X_test)):
    fitur = X_test[i]
    z = sum(w[j] * fitur[j] for j in range(n_fitur)) + b
    probabilitas = sigmoid(z)


    prediksi = 1 if probabilitas >= 0.5 else 0
    aktual = y_test[i]


    """][[\\[]\\\][\\\][\]]"""

    if prediksi == aktual:
        benar += 1

    if prediksi == 1 and aktual == 1:
        TP += 1
    elif prediksi == 0 and aktual == 0:
        TN += 1
    elif prediksi == 1 and aktual == 0:
        FP += 1
    elif prediksi == 0 and aktual == 1:
        FN += 1

akurasi = (benar / len(X_test)) * 100

# Hitung Precision, Recall, F1
precision = TP / (TP + FP) if (TP + FP) > 0 else 0
recall    = TP / (TP + FN) if (TP + FN) > 0 else 0
f1        = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

print("\n" + "=" * 60)
print("HASIL EVALUASI")
print("=" * 60)
print(f"Akurasi   : {akurasi:.2f}%")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1-Score  : {f1:.4f}")

print("\nConfusion Matrix:")
print(f"          Prediksi 0  Prediksi 1")
print(f"Aktual 0:     {TN:5d}       {FP:5d}")
print(f"Aktual 1:     {FN:5d}       {TP:5d}")

print(f"\nTotal Testing : {TP + TN + FP + FN}")

# ==========================
# VALIDASI PASIEN BARU
# ==========================
# Format: [age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal, aktual]

data_pasien_baru = [
    # Pasien muda, sehat (tidak sakit)
    [30, 0, 2, 120, 180, 0, 0, 170, 0, 0.5, 1, 0, 3, 0],
    # Perempuan paruh baya, tidak sakit
    [45, 0, 2, 128, 220, 0, 0, 163, 0, 0.6, 2, 0, 3, 0],
    # Laki-laki tua dengan banyak faktor risiko (sakit)
    [60, 1, 4, 160, 286, 0, 2, 108, 1, 1.5, 2, 3, 3, 1],
    # Laki-laki tua, faktor risiko tinggi (sakit)
    [75, 1, 4, 170, 320, 1, 2, 95,  1, 2.5, 3, 2, 7, 1],
    # Laki-laki muda, kolesterol tinggi (sakit)
    [35, 1, 3, 140, 300, 0, 0, 180, 1, 2.0, 2, 1, 7, 1],
]

print("\n" + "=" * 70)
print("VALIDASI PASIEN BARU (13 Fitur)")
print("=" * 70)

benar_pasien = 0
for i in range(len(data_pasien_baru)):
    pasien = data_pasien_baru[i]
    fitur_pasien = pasien[:13]
    aktual = pasien[13]

    fitur_norm = normalisasi_baru(fitur_pasien, min_val, max_val)

    z = sum(w[j] * fitur_norm[j] for j in range(n_fitur)) + b
    probabilitas = sigmoid(z)

    prediksi = 1 if probabilitas >= 0.5 else 0

    aktual_text  = "Sakit Jantung"   if aktual   == 1 else "Tidak Sakit"
    prediksi_text = "Sakit Jantung"  if prediksi == 1 else "Tidak Sakit"
    status = "BENAR ✓" if prediksi == aktual else "SALAH ✗"

    if prediksi == aktual:
        benar_pasien += 1

    print(f"\nPasien {i+1}")
    print(f"  Usia         : {int(fitur_pasien[0])} tahun  |  Jenis Kelamin: {'Laki-laki' if fitur_pasien[1]==1 else 'Perempuan'}")
    print(f"  Tekanan Darah: {int(fitur_pasien[3])} mmHg   |  Kolesterol: {int(fitur_pasien[4])} mg/dl")
    print(f"  Tipe Nyeri   : {int(fitur_pasien[2])}         |  Detak Maks : {int(fitur_pasien[7])} bpm")
    print(f"  Aktual       : {aktual_text}")
    print(f"  Prediksi     : {prediksi_text}")
    print(f"  Probabilitas : {round(probabilitas, 4)}")
    print(f"  Status       : {status}")

akurasi_pasien = (benar_pasien / len(data_pasien_baru)) * 100
print(f"\nAkurasi Validasi Pasien Baru: {akurasi_pasien:.1f}% ({benar_pasien}/{len(data_pasien_baru)} benar)")