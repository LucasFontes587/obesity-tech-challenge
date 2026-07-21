import pandas as pd

df = pd.read_csv('data/raw/Obesity.csv')

print("Formato (linhas, colunas):", df.shape)
print()
print("Tipos de cada coluna:")
print(df.dtypes)
print()
print("Primeiras 5 linhas:")
print(df.head())
print()
print("Valores ausentes por coluna:")
print(df.isnull().sum())
print()
print("Linhas duplicadas:", df.duplicated().sum())
print()
print("Estatísticas das colunas numéricas:")
print(df.describe())

df_sem_duplicadas = df.drop_duplicates()

print("Antes:", df.shape)
print("Depois:", df_sem_duplicadas.shape)

df_sem_duplicadas.to_csv('data/processed/obesity_sem_duplicadas.csv', index=False)
print("Salvo em data/processed/obesity_sem_duplicadas.csv")