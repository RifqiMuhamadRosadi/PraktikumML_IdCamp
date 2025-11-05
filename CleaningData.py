import pandas as pd
import matplotlib.pyplot as plt

train = pd.read_csv(r"D:\Bootcamp\IdCamp\Machine learning\DataSet\house-prices-advanced-regression-techniques\test.csv")
print(train.head())

# train.info()

print(train.describe(include="all"))

missingValues = train.isnull().sum()
print(missingValues[missingValues > 0])

less = missingValues[missingValues < 1000].index
over = missingValues[missingValues >= 1000].index

print ("kolom dengan nan < 1000")
print(less)
print ("kolom dengan nan => 1000")
print(over)

numeric_features = train[less].select_dtypes(include=['number']).columns

print("print kolom numerik yang akan di isi median")
print (numeric_features)

train[numeric_features] = train[numeric_features].fillna(train[numeric_features].median())
print("sisa NaN setelah diisi median ")
print(train[numeric_features].isnull().sum())


# membuat histogram 

# print("Membuat grafik data kosong...")
# plt.figure(figsize=(15, 8))

# missingValues.plot(kind='bar')

# plt.title('Grafik Jumlah Data Kosong (NaN) per Kolom')
# plt.ylabel('Jumlah Baris Kosong (NaN)')
# plt.xlabel('Nama Kolom')

# plt.xticks(rotation=90)
# plt.tight_layout()
# plt.savefig("grafik_data_kosong.png")

# print("Grafik berhasil disimpan sebagai 'grafik_data_kosong.png'")