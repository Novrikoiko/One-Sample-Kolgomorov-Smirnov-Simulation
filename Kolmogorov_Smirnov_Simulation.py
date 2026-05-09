import pandas as pd
import numpy as np
from scipy import stats

df = pd.read_csv(r" ") #Masukin satu kolom dataset di sini 

# 1. Hipotesis
print("H0: Data Berdistribusi Normal")
print("Ha: Data Tidak Berdistribusi Normal")
print("="*50)

# 2. Taraf Signifikansi
alpha = 0.05
print(f"Taraf Signifikansi: {alpha}")
print("="*50)

# 3. Uji Statistik
data = df['curah_hujan_per_bulan'].dropna().sort_values().reset_index(drop=True)
n = len(data)

# a. Data sudah diurutkan dari terkecil ke terbesar
print(f"Jumlah data (n): {n}")

# b. Hitung ECDF - Fn(x)
ecdf = np.arange(1, n+1) / n

# c. Hitung CDF Teoritis - F(x) menggunakan distribusi normal
mean = data.mean()
std = data.std()
cdf_teoritis = stats.norm.cdf(data, loc=mean, scale=std)

# d. Hitung D = max |Fn(x) - F(x)|
selisih = np.abs(ecdf - cdf_teoritis)
D_hitung = selisih.max()

print(f"\nMean: {mean:.4f}")
print(f"Std Dev: {std:.4f}")
print(f"\nD hitung: {D_hitung:.4f}")

# Tabel hasil per data
hasil = pd.DataFrame({
    'Data (x)': data.values,
    'Fn(x) ECDF': ecdf,
    'F(x) CDF Teoritis': cdf_teoritis,
    '|Fn(x) - F(x)|': selisih
})
print("\nTabel KS:")
print(hasil.to_string(index=False))

# 4. Kriteria Pengujian
print("="*50)
_, p_value = stats.kstest(data, 'norm', args=(mean, std))
print(f"P-value: {p_value:.4f}")

# 5. Kesimpulan
print("="*50)
if p_value > alpha:
    print("KESIMPULAN: Terima H0 → Data Berdistribusi Normal")
else:
    print("KESIMPULAN: Tolak H0 → Data Tidak Berdistribusi Normal")