# 🏥 Sistema Preditivo de Obesidade

Projeto desenvolvido para o **Tech Challenge — Fase 04** da POSTECH/FIAP (pós-graduação em Data Analytics).

> Sistema de apoio à decisão clínica que prevê o nível de obesidade de um paciente com base em **hábitos comportamentais**, sem depender de medidas físicas como peso e altura.

🔗 **App publicado:** (https://obesity-tech-challenge-ct5v2rfvawbquzw7spldwj.streamlit.app/)

---

## 📋 Contexto do desafio

O projeto simula o papel de cientista de dados de um hospital fictício, com o objetivo de desenvolver um modelo de Machine Learning que auxilie médicos a prever o nível de obesidade de um paciente, a partir de dados coletados em consulta.

**Requisitos do desafio:**
- ✅ Pipeline de ML completo (feature engineering + treinamento)
- ✅ Modelo com acurácia acima de 75%
- ✅ Deploy de aplicação preditiva no Streamlit
- ✅ Painel analítico com insights para a equipe médica
- ✅ Repositório documentado no GitHub
- ✅ Vídeo de apresentação (4–10 min)

---

## 🗂️ Sobre os dados

- **Fonte:** [Estimation of Obesity Levels Based On Eating Habits and Physical Condition](https://archive.ics.uci.edu/dataset/544/estimation+of+obesity+levels+based+on+eating+habits+and+physical+condition) (Palechor & De la Hoz Manotas, 2019 — UCI Machine Learning Repository)
- **Tamanho:** 2.111 registros originais → **2.087** após remoção de 24 duplicatas exatas
- **17 variáveis:** dados demográficos, medidas físicas e hábitos comportamentais (alimentação, atividade física, água, eletrônicos, transporte, histórico familiar)
- **Alvo (`Obesity`):** 7 classes, de `Insufficient_Weight` até `Obesity_Type_III`
- **Particularidade importante:** 77% da base é sintética, gerada via SMOTE para equilibrar as 7 classes; apenas 23% vem de coleta direta via formulário. Isso explica os valores decimais encontrados em colunas de escala ordinal (FCVC, NCP, CH2O, FAF, TUE), tratados na etapa de limpeza.

---

## 🔍 Descoberta principal: vazamento de dados (data leakage)

Como o nível de obesidade do dataset original foi calculado a partir do IMC (peso ÷ altura²), um primeiro modelo treinado **com** Peso, Altura e IMC atingiu **98,33%** de acurácia — alto demais para ser confiável.

Um experimento controlado confirmou a suspeita:

| Versão do modelo | Acurácia (holdout) |
|---|---|
| Com Peso, Altura e IMC | 98,33% |
| Sem variáveis físicas (só hábitos) | 79,67% |

A diferença de ~19 pontos percentuais mostra o quanto essas variáveis "entregavam" a resposta. Optou-se por seguir **sem** Peso, Altura e IMC no modelo final — o objetivo não é reproduzir uma fórmula que o médico já sabe calcular, mas revelar quais hábitos explicam o nível de obesidade.

---

## 🤖 Modelagem

**Modelos testados:** Random Forest e XGBoost, ambos dentro de um Pipeline com `StandardScaler`.

**Validação cruzada (5 folds) — métrica de decisão:**

| Modelo | Acurácia média | Desvio padrão |
|---|---|---|
| Random Forest | 79,57% | 2,05% |
| **XGBoost (escolhido)** | **80,89%** | **1,27%** |

O XGBoost foi escolhido por ter média maior **e** desvio padrão menor — desempenho melhor e mais estável entre diferentes divisões dos dados.

**Variáveis mais importantes para o modelo:**
1. Histórico familiar de obesidade
2. Padrão de lanches entre refeições (CAEC)
3. Gênero
4. Consumo de vegetais (FCVC)
5. Meio de transporte

---

## 📊 Principais insights para a equipe médica

- **Histórico familiar** é o fator isolado mais associado à obesidade: quase 100% dos pacientes com Obesidade Tipo II e III relatam histórico familiar positivo, contra menos de 50% entre os abaixo do peso.
- **Peso sobe progressivamente** com o nível de obesidade e é a variável física com maior poder discriminativo — mas, sozinho, não explica *por quê*.
- **Atividade física isolada** tem baixo poder discriminativo — a maioria da amostra é sedentária, independente da classe de obesidade.
- **Consumo de alimentos calóricos (FAVC)** é alto (>70%) em quase todas as classes, incluindo abaixo do peso — não diferencia bem os grupos sozinho.

---

## 🗺️ Pipeline do projeto

1. Entendimento do problema e da base
2. Análise exploratória (distribuições, boxplots, correlação)
3. Limpeza e tratamento (duplicatas, arredondamento de escalas, encoding)
4. Feature Engineering (criação e avaliação do IMC)
5. Separação treino/teste estratificada (80/20)
6. Treinamento e comparação de modelos (Random Forest vs. XGBoost)
7. Avaliação com métricas e validação cruzada
8. Análise de importância das variáveis
9. Deploy da aplicação preditiva e do painel analítico em Streamlit

---

## 📁 Estrutura do projeto
obesity-tech-challenge/
├── data/
│ ├── raw/ → Obesity.csv original
│ └── processed/ → base sem duplicatas e base tratada
├── notebooks/
│ ├── entendimento_base.py
│ ├── analise_exploratoria.py
│ ├── limpeza_tratamento.py
│ └── treinamento.py
├── models/ → modelo final, label encoder e colunas
├── streamlit/
│ └── app.py → aplicação preditiva + dashboard
├── assets/graficos/ → gráficos gerados na análise
├── requirements.txt
└── README.md
---

## ▶️ Como rodar localmente

```bash
git clone https://github.com/LucasFontes587/obesity-tech-challenge.git
cd obesity-tech-challenge
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run streamlit/app.py
```

---

## 🛠️ Tecnologias utilizadas

Python 3.12 · pandas · numpy · matplotlib · seaborn · scikit-learn · XGBoost · Streamlit

---

## 👤 Autor

Lucas Fontes — Tech Challenge Fase 04, POSTECH/FIAP