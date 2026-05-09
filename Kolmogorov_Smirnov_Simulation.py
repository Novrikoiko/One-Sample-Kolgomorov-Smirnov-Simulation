import pandas as pd
import numpy as np
from scipy import stats

df = pd.read_csv(r" ") #Buat Dataset


print("H0: Data Berdistribusi Normal")
print("Ha: Data Tidak Berdistribusi Normal")
print("="*50)

#Taraf Signifikansi
alpha = 0.05
print(f"Taraf Signifikansi: {alpha}")
print("="*50)

# Uji Statistik
data = df[''].dropna().sort_values().reset_index(drop=True) #Satu Data Kolom
n = len(data)
print(f"Jumlah data (n): {n}")

# ECDF - Fn(x)
ecdf = np.arange(1, n+1) / n

#CDF Teoritis - F(x) pake distribusi normal
mean = data.mean()
std = data.std()
cdf_teoritis = stats.norm.cdf(data, loc=mean, scale=std)

#D = max |Fn(x) - F(x)|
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

print("="*50)
if p_value > alpha:
    print("KESIMPULAN: Terima H0 → Data Berdistribusi Normal")
else:
    print("KESIMPULAN: Tolak H0 → Data Tidak Berdistribusi Normal")

#Sumber Referensi
#Sianturi, Rektor. (2025). UJI NORMALITAS SEBAGAI SYARAT PENGUJIAN HIPOTESIS. JURNAL PEMBELAJARAN DAN MATEMATIKA SIGMA (JPMS). 11. 1-14. 10.36987/jpms.v11i1.7091