import pandas as pd
import numpy as np

# Carrega a base sem duplicatas
df = pd.read_csv('data/processed/obesity_sem_duplicadas.csv')

print("Shape original:", df.shape)
print()

# --- PASSO 1: Arredondar colunas com ruído decimal ---
colunas_arredondar = ['FCVC', 'NCP', 'CH2O', 'FAF', 'TUE']
df[colunas_arredondar] = df[colunas_arredondar].round().astype(int)

print("Valores únicos após arredondamento:")
for col in colunas_arredondar:
    print(f"  {col}: {sorted(df[col].unique())}")
print()

# --- PASSO 2: Label Encoding para variáveis binárias ---
mapa_binario = {'yes': 1, 'no': 0, 'Yes': 1, 'No': 0,
                'Female': 0, 'Male': 1}

colunas_binarias = ['Gender', 'family_history', 'FAVC', 'SMOKE', 'SCC']

for coluna in colunas_binarias:
    df[coluna] = df[coluna].map(mapa_binario)

print("Label Encoding aplicado em:", colunas_binarias)
print()

# --- PASSO 3: One-Hot Encoding para variáveis com múltiplas categorias ---
colunas_onehot = ['CAEC', 'CALC', 'MTRANS']
df = pd.get_dummies(df, columns=colunas_onehot, drop_first=False)

print("Shape após One-Hot Encoding:", df.shape)
print("Colunas novas:", list(df.columns))
print()

# --- PASSO 4: Criar o IMC ---
df['IMC'] = df['Weight'] / (df['Height'] ** 2)
df['IMC'] = df['IMC'].round(2)

print("IMC criado. Primeiros valores:")
print(df['IMC'].head())

# Salva a base tratada
df.to_csv('data/processed/obesity_tratado.csv', index=False)
print("Base tratada salva em data/processed/obesity_tratado.csv")
print("Shape final:", df.shape)

# --- PASSO 5: Categoria de IMC ---
def categorizar_imc(imc):
    if imc < 18.5:
        return 0  # Abaixo do peso
    elif imc < 25.0:
        return 1  # Peso normal
    elif imc < 30.0:
        return 2  # Sobrepeso
    else:
        return 3  # Obesidade

df['IMC_categoria'] = df['IMC'].apply(categorizar_imc)

print("Distribuição das categorias de IMC:")
print(df['IMC_categoria'].value_counts().sort_index())
print()

# Salva novamente com as novas features
df.to_csv('data/processed/obesity_tratado.csv', index=False)
print("Base atualizada salva.")
print("Shape final:", df.shape)