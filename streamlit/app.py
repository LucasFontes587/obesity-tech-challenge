import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

import warnings
warnings.filterwarnings('ignore')

# --- Configuração da página ---
st.set_page_config(
    page_title="Obesidade — Sistema Preditivo",
    layout="wide"
)

# --- Carregar modelo e artefatos ---
@st.cache_resource
def carregar_modelo():
    pipeline = joblib.load('models/modelo_final.pkl')
    le = joblib.load('models/label_encoder.pkl')
    colunas = joblib.load('models/colunas_modelo.pkl')
    return pipeline, le, colunas

@st.cache_data
def carregar_dados():
    return pd.read_csv('data/processed/obesity_tratado.csv')

pipeline, le, colunas_modelo = carregar_modelo()
df = carregar_dados()

# --- Menu lateral ---
st.sidebar.title("Sistema de Obesidade")
st.sidebar.markdown("---")

menu = st.sidebar.radio(
    "Navegacao",
    [
        "Inicio",
        "Analise dos Dados",
        "Fazer Predicao",
        "Importancia das Variaveis",
        "Sobre o Projeto"
    ]
)

# =========================================================
# PAGINA: INICIO
# =========================================================
if menu == "Inicio":
    st.markdown("## Sistema Preditivo de Obesidade")

    st.markdown("""
    ### Bem-vindo ao sistema de apoio a decisao clinica

    Este sistema foi desenvolvido para auxiliar a equipe medica a
    identificar o nivel de obesidade de pacientes com base em seus
    **habitos comportamentais** — sem depender apenas de medidas fisicas.
    """)

    st.markdown("---")
    st.subheader("Como usar este sistema")

    col1, col2 = st.columns(2)

    with col1:
        st.info("**Analise dos Dados**\n\nExplore os padroes da populacao estudada")
        st.success("**Fazer Predicao**\n\nInsira os dados de um paciente e obtenha a previsao")

    with col2:
        st.warning("**Importancia das Variaveis**\n\nEntenda quais habitos mais influenciam o diagnostico")
        st.info("**Sobre o Projeto**\n\nDetalhes tecnicos da metodologia utilizada")

    st.markdown("---")
    st.subheader("Sobre o modelo")

    col3, col4, col5 = st.columns(3)
    col3.metric("Pacientes treinados", "2.087")
    col4.metric("Acuracia (CV)", "80,89%")
    col5.metric("Modelo", "XGBoost")

    st.markdown("""
    > Este sistema e uma ferramenta de apoio a decisao clinica
    > e nao substitui o julgamento do profissional de saude.
    """)

# =========================================================
# PAGINA: ANALISE DOS DADOS
# =========================================================
elif menu == "Analise dos Dados":
    st.markdown("## Analise Exploratoria dos Dados")
    st.markdown("Explore os padroes encontrados na base de dados.")

    st.markdown("---")

    # Distribuicao das classes
    st.subheader("Distribuicao dos niveis de obesidade")

    traducao_classes = {
        'Insufficient_Weight': 'Abaixo do Peso',
        'Normal_Weight': 'Peso Normal',
        'Overweight_Level_I': 'Sobrepeso I',
        'Overweight_Level_II': 'Sobrepeso II',
        'Obesity_Type_I': 'Obesidade I',
        'Obesity_Type_II': 'Obesidade II',
        'Obesity_Type_III': 'Obesidade III'
    }

    df_plot = df.copy()
    df_plot['Obesity'] = df_plot['Obesity'].map(traducao_classes)

    ordem_classes = [
        'Abaixo do Peso', 'Peso Normal', 'Sobrepeso I',
        'Sobrepeso II', 'Obesidade I', 'Obesidade II', 'Obesidade III'
    ]

    fig1, ax1 = plt.subplots(figsize=(10, 4))
    sns.countplot(data=df_plot, x='Obesity', order=ordem_classes, ax=ax1, color='steelblue')
    ax1.set_xlabel("Nivel de obesidade")
    ax1.set_ylabel("Quantidade de pacientes")
    ax1.set_title("Quantidade de pacientes por nivel de obesidade")
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    st.pyplot(fig1)
    plt.close()

    st.markdown("---")

    # Boxplot peso por classe
    st.subheader("Peso por nivel de obesidade")

    fig2, ax2 = plt.subplots(figsize=(10, 4))
    sns.boxplot(data=df_plot, x='Obesity', y='Weight', order=ordem_classes, ax=ax2)
    ax2.set_xlabel("Nivel de obesidade")
    ax2.set_ylabel("Peso (kg)")
    ax2.set_title("Peso por nivel de obesidade")
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    st.pyplot(fig2)
    plt.close()

    st.markdown("---")

    # Historico familiar
    st.subheader("Historico familiar por nivel de obesidade")
    st.markdown("""
    Observou-se uma associacao marcante entre historico familiar de obesidade
    e maior gravidade da obesidade, com quase todos os individuos classificados
    como Obesidade II e III relatando historico familiar positivo.
    """)

    fig3, ax3 = plt.subplots(figsize=(10, 4))
    family_pct = df_plot.groupby('Obesity')['family_history'].value_counts(
        normalize=True).unstack()
    family_pct = family_pct.reindex(ordem_classes)
    family_pct.plot(kind='bar', ax=ax3, color=['steelblue', 'tomato'])
    ax3.set_xlabel("Nivel de obesidade")
    ax3.set_ylabel("Proporcao")
    ax3.set_title("Historico familiar por nivel de obesidade")
    ax3.legend(title="Historico familiar", labels=["Nao", "Sim"])
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    st.pyplot(fig3)
    plt.close()

# =========================================================
# PAGINA: FAZER PREDICAO
# =========================================================
elif menu == "Fazer Predicao":
    st.markdown("## Previsao de Nivel de Obesidade")
    st.markdown("Preencha os dados do paciente para obter a previsao do modelo.")

    st.markdown("---")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("### Dados pessoais")
        gender = st.selectbox("Genero", ["Masculino", "Feminino"])
        age = st.slider("Idade (anos)", 14, 61, 25)
        family_history = st.selectbox("Historico familiar de obesidade?", ["Sim", "Nao"])
        smoke = st.selectbox("Fumante?", ["Nao", "Sim"])

    with col2:
        st.markdown("### Habitos alimentares")
        favc = st.selectbox("Consome alimentos caloricos frequentemente?", ["Sim", "Nao"])
        fcvc = st.slider("FCVC = Consumo de vegetais (1=raramente, 3=sempre)", 1, 3, 2)
        ncp = st.slider("NCP = Refeicoes principais por dia (1 a 4)", 1, 4, 3)
        caec = st.selectbox("CAEC = Come entre as refeicoes?",
                    ["Nao", "As vezes", "Frequentemente", "Sempre"])
        calc = st.selectbox("CALC = Consome alcool?",
                    ["Nao", "As vezes", "Frequentemente", "Sempre"])

    with col3:
        st.markdown("### Estilo de vida")
        ch2o = st.slider("CH2O = Consumo de agua por dia (1=pouco, 3=muito)", 1, 3, 2)
        faf = st.slider("FAF = Frequencia de atividade fisica (0=nenhuma, 3=intensa)", 0, 3, 1)
        tue = st.slider("TUE = Uso de eletronicos por dia (0=pouco, 2=muito)", 0, 2, 1)
        scc = st.selectbox("Monitora calorias ingeridas?", ["Nao", "Sim"])
        mtrans = st.selectbox("Meio de transporte habitual?",
                      ["Transporte publico", "Caminhada",
                       "Automovel", "Moto", "Bicicleta"])

    st.markdown("---")

    if st.button("Prever nivel de obesidade", type="primary"):

        # Converter inputs pra formato do modelo
        gender_enc = 1 if gender == "Masculino" else 0
        family_enc = 1 if family_history == "Sim" else 0
        favc_enc = 1 if favc == "Sim" else 0
        smoke_enc = 1 if smoke == "Sim" else 0
        scc_enc = 1 if scc == "Sim" else 0

        # One-Hot CAEC
        caec_always = 1 if caec == "Sempre" else 0
        caec_freq = 1 if caec == "Frequentemente" else 0
        caec_sometimes = 1 if caec == "As vezes" else 0
        caec_no = 1 if caec == "Nao" else 0

        # One-Hot CALC
        calc_always = 1 if calc == "Sempre" else 0
        calc_freq = 1 if calc == "Frequentemente" else 0
        calc_sometimes = 1 if calc == "As vezes" else 0
        calc_no = 1 if calc == "Nao" else 0

        # One-Hot MTRANS
        mtrans_auto = 1 if mtrans == "Automovel" else 0
        mtrans_bike = 1 if mtrans == "Bicicleta" else 0
        mtrans_moto = 1 if mtrans == "Moto" else 0
        mtrans_pub = 1 if mtrans == "Transporte publico" else 0
        mtrans_walk = 1 if mtrans == "Caminhada" else 0

        # Montar DataFrame de entrada
        entrada = pd.DataFrame([{
            'Gender': gender_enc,
            'Age': age,
            'family_history': family_enc,
            'FAVC': favc_enc,
            'FCVC': fcvc,
            'NCP': ncp,
            'SMOKE': smoke_enc,
            'CH2O': ch2o,
            'SCC': scc_enc,
            'FAF': faf,
            'TUE': tue,
            'CAEC_Always': caec_always,
            'CAEC_Frequently': caec_freq,
            'CAEC_Sometimes': caec_sometimes,
            'CAEC_no': caec_no,
            'CALC_Always': calc_always,
            'CALC_Frequently': calc_freq,
            'CALC_Sometimes': calc_sometimes,
            'CALC_no': calc_no,
            'MTRANS_Automobile': mtrans_auto,
            'MTRANS_Bike': mtrans_bike,
            'MTRANS_Motorbike': mtrans_moto,
            'MTRANS_Public_Transportation': mtrans_pub,
            'MTRANS_Walking': mtrans_walk
        }])

        # Garantir ordem das colunas
        entrada = entrada[colunas_modelo]

        # Prever
        pred_num = pipeline.predict(entrada)[0]
        pred_classe = le.inverse_transform([pred_num])[0]
        pred_proba = pipeline.predict_proba(entrada)[0]

        # Traducao do resultado
        traducao_resultado = {
            'Insufficient_Weight': 'Abaixo do Peso',
            'Normal_Weight': 'Peso Normal',
            'Overweight_Level_I': 'Sobrepeso I',
            'Overweight_Level_II': 'Sobrepeso II',
            'Obesity_Type_I': 'Obesidade I',
            'Obesity_Type_II': 'Obesidade II',
            'Obesity_Type_III': 'Obesidade III'
        }

        resultado_pt = traducao_resultado.get(pred_classe, pred_classe)

        st.success(f"Diagnostico previsto: **{resultado_pt}**")

        # Probabilidades por classe
        st.subheader("Probabilidade por classe")
        prob_df = pd.DataFrame({
            'Classe': [traducao_resultado.get(c, c) for c in le.classes_],
            'Probabilidade': pred_proba
        }).sort_values('Probabilidade', ascending=False)

        fig_prob, ax_prob = plt.subplots(figsize=(8, 4))
        sns.barplot(data=prob_df, x='Probabilidade', y='Classe',
                    ax=ax_prob, color='steelblue')
        ax_prob.set_title("Probabilidade por classe de obesidade")
        ax_prob.set_xlabel("Probabilidade")
        ax_prob.set_ylabel("")
        plt.tight_layout()
        st.pyplot(fig_prob)
        plt.close()

# =========================================================
# PAGINA: IMPORTANCIA DAS VARIAVEIS
# =========================================================
elif menu == "Importancia das Variaveis":
    st.markdown("## Importancia das Variaveis")
    st.markdown("""
    Este grafico mostra quais habitos o modelo XGBoost considerou
    mais relevantes para prever o nivel de obesidade.
    """)

    modelo_xgb = pipeline.named_steps['modelo']

    importancias = pd.Series(
        modelo_xgb.feature_importances_,
        index=colunas_modelo
    ).sort_values(ascending=True)

    fig_imp, ax_imp = plt.subplots(figsize=(10, 8))
    importancias.plot(kind='barh', ax=ax_imp, color='steelblue')
    ax_imp.set_title("Importancia das variaveis — XGBoost")
    ax_imp.set_xlabel("Importancia")
    ax_imp.set_ylabel("Variavel")
    plt.tight_layout()
    st.pyplot(fig_imp)
    plt.close()

    st.markdown("---")
    st.subheader("Principais insights")
    st.markdown("""
    - **Historico familiar** e o fator mais relevante — confirma associacao genetica com obesidade
    - **CAEC** (padrao de lanches) domina o Top 5 em multiplas categorias
    - **Genero** aparece em terceiro — possivelmente como proxy de diferencas fisicas
    - **FAF** (atividade fisica) tem importancia baixa isoladamente
    """)

# =========================================================
# PAGINA: SOBRE O PROJETO
# =========================================================
elif menu == "Sobre o Projeto":
    st.markdown("## Sobre o Projeto")

    st.markdown("""
    ### Contexto
    Projeto desenvolvido como Tech Challenge — Fase 4 da POSTECH/FIAP.
    O objetivo e auxiliar medicos a prever o nivel de obesidade de pacientes
    com base em habitos comportamentais.

    ---

    ### Metodologia
    - Base de dados: 2.111 registros (2.087 apos remocao de duplicatas)
    - 77% dos dados sao sinteticos (gerados via SMOTE)
    - Modelo final: **XGBoost** treinado apenas com variaveis comportamentais
    - Acuracia (Cross Validation 5 folds): **80,89%**
    - Desvio padrao: **1,27%**

    ---

    ### Por que excluimos peso e altura do modelo?
    O nivel de obesidade foi originalmente calculado a partir do IMC
    (peso / altura²). Manter essas variaveis criaria um vazamento de informacao,
    pois o modelo reproduziria a formula em vez de aprender padroes clinicos reais.

    ---

    ### Tecnologias utilizadas
    - Python 3.12
    - pandas, numpy, matplotlib, seaborn
    - scikit-learn, XGBoost
    - Streamlit
    """)

    col1, col2, col3 = st.columns(3)
    col1.metric("Acuracia (CV)", "80,89%")
    col2.metric("Desvio Padrao", "1,27%")
    col3.metric("Modelo", "XGBoost")

    