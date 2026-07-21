import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
os.makedirs('assets/graficos', exist_ok=True)

df = pd.read_csv('data/processed/obesity_sem_duplicadas.csv')

traducao_classes = {
    'Insufficient_Weight': 'Abaixo do Peso',
    'Normal_Weight': 'Peso Normal',
    'Overweight_Level_I': 'Sobrepeso I',
    'Overweight_Level_II': 'Sobrepeso II',
    'Obesity_Type_I': 'Obesidade I',
    'Obesity_Type_II': 'Obesidade II',
    'Obesity_Type_III': 'Obesidade III'
}

df['Obesity'] = df['Obesity'].map(traducao_classes)

# Gráfico de barras da quantidade de pacientes por nível de obesidade
plt.figure(figsize=(10, 5))
sns.countplot(data=df, x='Obesity', order=df['Obesity'].value_counts().index)
plt.xticks(rotation=45, ha='right')
plt.title('Quantidade de pacientes por nível de obesidade')
plt.xlabel('Nível de obesidade')
plt.ylabel('Quantidade de pacientes')
plt.tight_layout()
plt.savefig('assets/graficos/countplot_classes.png', dpi=150, bbox_inches='tight')
plt.show()

traducao_colunas = {
    'Age': 'Idade',
    'Height': 'Altura (m)',
    'Weight': 'Peso (kg)',
    'FCVC': 'Consumo de Vegetais',
    'NCP': 'Refeições por Dia',
    'CH2O': 'Consumo de Água',
    'FAF': 'Atividade Física',
    'TUE': 'Uso de Eletrônicos'
}

# Histograma das variáveis numéricas.
colunas_numericas = ['Age', 'Height', 'Weight', 'FCVC', 'NCP', 'CH2O', 'FAF', 'TUE']

df[colunas_numericas].rename(columns=traducao_colunas).hist(
    bins=20,
    figsize=(14, 10),
    edgecolor='black',
    color='steelblue'
)
plt.suptitle('Distribuição das variáveis numéricas', fontsize=14)
plt.tight_layout()
plt.savefig('assets/graficos/histogramas.png', dpi=150, bbox_inches='tight')
plt.show()

# boxplot de Weight por categoria de Obesity.
plt.figure(figsize=(12, 6))
ordem_classes = [
    'Abaixo do Peso',
    'Peso Normal',
    'Sobrepeso I',
    'Sobrepeso II',
    'Obesidade I',
    'Obesidade II',
    'Obesidade III'
]
sns.boxplot(data=df, x='Obesity', y='Weight', order=ordem_classes)
plt.xticks(rotation=45, ha='right')
plt.title('Peso por nível de obesidade')
plt.xlabel('Nível de obesidade')
plt.ylabel('Peso (kg)')
plt.tight_layout()
plt.savefig('assets/graficos/boxplot_weight.png', dpi=150, bbox_inches='tight')
plt.show()

#boxplot: FAF (= frequência de atividade física) por nível de obesidade
plt.figure(figsize=(12, 6))
sns.boxplot(data=df, x='Obesity', y='FAF', order=ordem_classes)
plt.xticks(rotation=45, ha='right')
plt.title('Frequência de Atividade Física (FAF) por nível de obesidade')
plt.xlabel('Nível de obesidade')
plt.ylabel('FAF = Atividade Física (0 = nenhuma, 3 = intensa)')
plt.tight_layout()
plt.savefig('assets/graficos/boxplot_faf.png', dpi=150, bbox_inches='tight')
plt.show()

# Boxplot de Altura por nível de obesidade
plt.figure(figsize=(12, 6))
sns.boxplot(data=df, x='Obesity', y='Height', order=ordem_classes)
plt.xticks(rotation=45, ha='right')
plt.title('Altura por nível de obesidade')
plt.xlabel('Nível de obesidade')
plt.ylabel('Altura (m)')
plt.tight_layout()
plt.savefig('assets/graficos/boxplot_height.png', dpi=150, bbox_inches='tight')
plt.show()

# Boxplot de Idade por nível de obesidade
plt.figure(figsize=(12, 6))
sns.boxplot(data=df, x='Obesity', y='Age', order=ordem_classes)
plt.xticks(rotation=45, ha='right')
plt.title('Idade por nível de obesidade')
plt.xlabel('Nível de obesidade')
plt.ylabel('Idade (anos)')
plt.tight_layout()
plt.savefig('assets/graficos/boxplot_age.png', dpi=150, bbox_inches='tight')
plt.show()

# Mapa de correlação (heatmap) entre as variáveis numéricas
plt.figure(figsize=(10, 8))

correlacao = df[colunas_numericas].corr()

sns.heatmap(
    correlacao,
    annot=True,
    fmt='.2f',
    cmap='coolwarm',
    center=0,
    linewidths=0.5
)

plt.title('Mapa de correlação entre variáveis numéricas')
plt.tight_layout()
plt.savefig('assets/graficos/heatmap_correlacao.png', dpi=150, bbox_inches='tight')
plt.show()


fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Histórico familiar de obesidade
family_pct = df.groupby('Obesity')['family_history'].value_counts(normalize=True).unstack()
family_pct.plot(kind='bar', ax=axes[0], color=['steelblue', 'tomato'])
axes[0].set_title('Histórico familiar por nível de obesidade')
axes[0].set_xlabel('Nível de obesidade')
axes[0].set_ylabel('Proporção')
axes[0].tick_params(axis='x', rotation=45)
axes[0].legend(title='Histórico familiar', labels=['Não', 'Sim'])

# Consumo frequente de alimentos calóricos (FAVC)
favc_pct = df.groupby('Obesity')['FAVC'].value_counts(normalize=True).unstack()
favc_pct.plot(kind='bar', ax=axes[1], color=['steelblue', 'tomato'])
axes[1].set_title('Consumo de alimentos calóricos (FAVC) por nível de obesidade')
axes[1].set_xlabel('Nível de obesidade')
axes[1].set_ylabel('Proporção')
axes[1].tick_params(axis='x', rotation=45)
axes[1].legend(title='Come calórico?', labels=['Não', 'Sim'])

plt.tight_layout()
plt.savefig('assets/graficos/categoricas_family_favc.png', dpi=150, bbox_inches='tight')
plt.show()