import matplotlib.pyplot as plt

file = open("processed.cleveland.data", "r")
data = file.readlines()
file.close()

age_sehat = []
chol_sehat = []

age_sakit = []
chol_sakit = []

for baris in data:

    kolom = baris.strip().split(",")

    age = float(kolom[0])
    chol = float(kolom[4])

    target = int(float(kolom[13]))

    if target == 0:
        age_sehat.append(age)
        chol_sehat.append(chol)
    else:
        age_sakit.append(age)
        chol_sakit.append(chol)

plt.scatter(age_sehat, chol_sehat, label="Tidak Sakit")
plt.scatter(age_sakit, chol_sakit, label="Sakit")

plt.title("Heart Disease Dataset")
plt.xlabel("Age")
plt.ylabel("Cholesterol")

plt.legend()

plt.show()