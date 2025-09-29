import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import joblib
from io import StringIO

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Projeto Previsão de Renda",
    page_icon="🤖"
)

# --- CACHED DATA LOADING ---
@st.cache_data
def load_data(filepath):
    """Caches the data loading for better performance."""
    try:
        df = pd.read_csv(filepath)
        return df
    except FileNotFoundError:
        st.error(f"Error: The file '{filepath}' was not found. Please ensure it's in the correct directory.")
        return None

# --- PREDICTION FUNCTION ---
def prever_renda(dados_cliente):
    """Loads model artifacts and predicts income for new client data."""
    try:
        modelo = joblib.load('modelo_random_forest.joblib')
        mediana = joblib.load('mediana_tempo_emprego.joblib')
        colunas = joblib.load('colunas_modelo.joblib')
    except FileNotFoundError:
        st.error("Model artifacts not found! Please ensure the .joblib files are in the root directory.")
        return None

    df_cliente = pd.DataFrame([dados_cliente])

    if 'tempo_emprego' not in df_cliente.columns or pd.isna(df_cliente['tempo_emprego'].iloc[0]):
        df_cliente['tempo_emprego'] = mediana

    df_cliente_encoded = pd.get_dummies(df_cliente)
    df_cliente_final = df_cliente_encoded.reindex(columns=colunas, fill_value=0)

    log_renda_pred = modelo.predict(df_cliente_final)
    renda_pred = np.expm1(log_renda_pred)
    return renda_pred[0]

# --- MAIN APP ---

# --- HEADER AND INTRODUCTION ---
st.title('🤖 Projeto Previsão de Renda')
st.markdown("""
#### Esta aplicação apresenta um projeto de ciência de dados para predição da renda de clientes, seguindo a metodologia CRISP-DM.
Navegue pelas abas para entender os dados, o desempenho do modelo e interagir com a ferramenta final de predição.
""")

# Load and prepare dataframes
df_raw = load_data('./input/previsao_de_renda.csv')

# Create tabs
tab1, tab2, tab3, tab4 = st.tabs(["Projeto Overview", " Análise Exploratória de Dados", "Modelagem", "Previsor de Renda"])

# --- TAB 1: PROJECT OVERVIEW ---
with tab1:
    st.header('Objetivo do Projeto e Dados')
    st.markdown("""
    O objetivo deste projeto é construir um modelo de machine learning (aprendizado de máquina) capaz de prever com precisão a renda de uma pessoa com base em diversos atributos pessoais, profissionais e financeiros. Esta aplicação apresenta todo o processo, desde o entendimento dos dados até o modelo interativo final.
    """)
    if df_raw is not None:
        st.subheader('Amostra dos Dados')
        st.markdown("Aqui estão as primeiras linhas do conjunto de dados (dataset) utilizado para o treinamento do modelo.")
        st.dataframe(df_raw.head())
        with st.expander("Exibir detalhes completos dos dados"):
            st.subheader('Informação dos dados')
            buffer = StringIO()
            df_raw.info(buf=buffer)
            st.text(buffer.getvalue())
            st.subheader('Estatística Descritiva')
            st.write(df_raw.describe())
    else:
        st.warning("Could not load data. Please check the file path.")

# --- TAB 2: EXPLORATORY DATA ANALYSIS ---
with tab2:
    st.header('Análise Exploratória de Dados')
    if df_raw is not None:
        df_plot = df_raw.drop(columns=['Unnamed: 0', 'data_ref', 'id_cliente'], errors='ignore')
        df_plot['log_renda'] = np.log1p(df_plot['renda'])
        
        # Univariate Analysis
        st.subheader('Análise Univariada')
        st.markdown("### Selecione uma variável para ver sua distribuição.")
        numeric_vars = df_plot.select_dtypes(include=np.number).columns.tolist()
        categorical_vars = df_plot.select_dtypes(include=['object', 'bool']).columns.tolist()

        numeric_choice = st.selectbox("### Escolha uma variável númerica:", options=numeric_vars)
        if numeric_choice:
            fig_num, axes_num = plt.subplots(1, 2, figsize=(12, 4))
            sns.histplot(df_plot[numeric_choice], kde=True, ax=axes_num[0])
            axes_num[0].set_title(f'Histogram of {numeric_choice}')
            sns.boxplot(x=df_plot[numeric_choice], ax=axes_num[1])
            axes_num[1].set_title(f'Boxplot of {numeric_choice}')
            st.pyplot(fig_num)

        
        categorical_choice = st.selectbox("Escolha uma variável categórica:", options=categorical_vars)
        if categorical_choice:
            fig_cat, ax_cat = plt.subplots(figsize=(7, 5))
            sns.countplot(y=df_plot[categorical_choice], order=df_plot[categorical_choice].value_counts().index, ax=ax_cat)
            ax_cat.set_title(f'Count of {categorical_choice}')
            st.pyplot(fig_cat)

        st.markdown("---")

        # Bivariate & Correlation Analysis
        st.subheader('Análise Bivariada e de Correlação')
        st.markdown("O mapa de calor de correlação mostra a relação linear entre as variáveis numéricas. Podemos ver que `renda` apresenta a correlação positiva mais forte com `tempo_emprego`.")
        
        fig_corr, ax_corr = plt.subplots(figsize=(10, 8))
        numeric_df_for_corr = df_raw.select_dtypes(include=np.number).drop(columns=['Unnamed: 0', 'id_cliente'], errors='ignore')
        correlation_matrix = numeric_df_for_corr.corr()
        sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt=".2f", ax=ax_corr)
        ax_corr.set_title('Correlation Heatmap of Numeric Variables')
        st.pyplot(fig_corr)

# --- TAB 3: MODELING ---
with tab3:
    st.header("Criação e Avaliação do Modelo")
    st.subheader("Model Performance Comparison")
    st.markdown("""
    Dois modelos foram treinados: uma **Regressão Linear simples** como modelo de referência (baseline) e um **Random Forest** (Floresta Aleatória) mais complexo para melhorar o desempenho. Os resultados são comparados abaixo.
    """)
   
    
    st.subheader("Regressão Linear (Baseline)")
    st.metric("R² (Poder Explicativo)", "35.11%")
    st.metric("Acurácia por Faixa de Renda", "38.77%")
    st.info("Este modelo serve como nosso ponto de partida, capturando apenas relações lineares.")
    
    st.subheader("Random Forest (Chosen Model)")
    st.metric("R² (Poder Explicativo)", "42.12%", delta="7.01 p.p.")
    st.metric("Acurácia por Faixa de Renda", "47.15%", delta="8.38 p.p.")
    st.success("O Random Forest apresentou uma melhora significativa em relação ao baseline, tornando-se o modelo escolhido.")

    st.subheader("Coeficientes da Regressão Linear")
    st.markdown("Os coeficientes mostram a influência direcional de cada variável na predição de renda. Aqui podemos ver que a variável `sexo_M` tem valor alto, indicando alta correlação.")
    coef_data = {'Coeficiente': [0.793378, 0.239276, 0.233556, 0.215355, 0.199097, 0.174868, 0.170296, 0.164169, 0.131078, 0.087889, 0.069732, 0.061278, 0.060009, 0.051310, 0.047772, 0.036455, 0.013286, 0.004682, -0.017123, -0.051589, -0.073313, -0.075509, -0.133738, -0.177539]}
    coef_index = ['sexo_M', 'estado_civil_Viúvo', 'tipo_renda_Bolsista', 'estado_civil_Separado', 'qt_pessoas_residencia', 'tipo_residencia_Estúdio', 'estado_civil_Solteiro', 'tipo_renda_Empresário', 'educacao_Pós graduação', 'posse_de_imovel', 'tipo_residencia_Governamental', 'tempo_emprego', 'tipo_renda_Servidor público', 'tipo_residencia_Com os pais', 'educacao_Superior completo', 'posse_de_veiculo', 'tipo_residencia_Casa', 'idade', 'estado_civil_União', 'tipo_residencia_Comunitário', 'tipo_renda_Pensionista', 'educacao_Secundário', 'educacao_Superior incompleto', 'qtd_filhos']
    df_coef = pd.DataFrame(coef_data, index=coef_index)
    st.dataframe(df_coef)

    st.subheader('Random Forest: Importância dos Atributos (Feature Importance)')
    st.markdown("A importância dos atributos mostra quais variáveis foram mais influentes para o modelo Random Forest. Estes valores são sempre positivos e a soma deles é igual a 1.")
    feature_importance_data_full = {'feature': ['tempo_emprego', 'sexo_M', 'idade', 'qt_pessoas_residencia', 'posse_de_veiculo', 'posse_de_imovel', 'qtd_filhos', 'tipo_renda_Empresário', 'educacao_Superior completo', 'educacao_Secundário', 'estado_civil_União', 'tipo_renda_Servidor público', 'estado_civil_Solteiro', 'estado_civil_Separado', 'tipo_residencia_Casa', 'tipo_residencia_Com os pais', 'tipo_residencia_Governamental', 'estado_civil_Viúvo', 'educacao_Superior incompleto', 'tipo_renda_Pensionista', 'tipo_residencia_Estúdio', 'tipo_residencia_Comunitário', 'educacao_Pós graduação', 'tipo_renda_Bolsista'], 'importance': [0.465006, 0.177809, 0.144993, 0.028853, 0.022198, 0.019542, 0.018959, 0.017513, 0.014882, 0.013384, 0.012913, 0.011876, 0.011463, 0.008446, 0.008366, 0.004857, 0.004848, 0.004593, 0.004589, 0.002498, 0.001362, 0.000931, 0.000084, 0.000033]}
    df_importancias_full = pd.DataFrame(feature_importance_data_full)
    fig_imp_full, ax_imp_full = plt.subplots(figsize=(10, 8))
    sns.barplot(x='importance', y='feature', data=df_importancias_full, ax=ax_imp_full, palette='viridis')
    ax_imp_full.set_title('Full Feature Importance for Random Forest Model')
    st.pyplot(fig_imp_full)
    st.markdown("**Análise:** Análise: As decisões do modelo são fortemente dominadas por um 'trio principal': **Tempo de Emprego, Sexo e Idade.**")


# --- TAB 4: INCOME PREDICTOR ---
with tab4:
    st.header('Ferramenta de Predição Interativa')
    st.markdown("Use os campos abaixo para inserir as informações de um cliente e clique em 'Prever Renda' para obter uma estimativa do modelo.")
    with st.form("prediction_form"):
        col_form_1, col_form_2 = st.columns(2)
        with col_form_1:
            st.subheader("Informações Pessoais")
            sexo = st.selectbox('Sexo', ['M', 'F'], key='sim_sexo')
            idade = st.number_input('Idade', min_value=18, max_value=100, value=45, key='sim_idade')
            estado_civil = st.selectbox('Estado Civil', ['Solteiro', 'Casado', 'União', 'Separado', 'Viúvo'], key='sim_ec')
            qtd_filhos = st.number_input('Quantidade de Filhos', min_value=0, max_value=20, value=1, key='sim_filhos')
            qt_pessoas_residencia = st.number_input('Pessoas na Residência', min_value=1, max_value=20, value=3, key='sim_res')
        with col_form_2:
            st.subheader("Informações Profissionais e Patrimoniais")
            tipo_renda = st.selectbox('Tipo de Renda', ['Assalariado', 'Empresário', 'Servidor público', 'Pensionista', 'Bolsista'], key='sim_tr')
            educacao = st.selectbox('Escolaridade', ['Superior completo', 'Secundário', 'Superior incompleto', 'Primário', 'Pós graduação'], key='sim_ed')
            tempo_emprego = st.number_input('Tempo de Emprego (em anos)', min_value=0.0, max_value=50.0, value=15.5, step=0.5, key='sim_te')
            posse_de_veiculo = st.radio('Possui Veículo?', [True, False], key='sim_pv')
            posse_de_imovel = st.radio('Possui Imóvel?', [True, False], key='sim_pi')
            tipo_residencia = st.selectbox('Tipo de Residência', ['Casa', 'Apartamento', 'Governamental', 'Com os pais', 'Estúdio', 'Comunitário'], key='sim_tres')
        
        submitted = st.form_submit_button("Prever Renda")

        if submitted:
            dados_cliente = {
                'sexo': sexo, 'posse_de_veiculo': posse_de_veiculo, 'posse_de_imovel': posse_de_imovel,
                'qtd_filhos': qtd_filhos, 'tipo_renda': tipo_renda, 'educacao': educacao,
                'estado_civil': estado_civil, 'tipo_residencia': tipo_residencia, 'idade': idade,
                'tempo_emprego': tempo_emprego, 'qt_pessoas_residencia': float(qt_pessoas_residencia)
            }
            with st.spinner('Calculating prediction...'):
                renda_prevista = prever_renda(dados_cliente)
                if renda_prevista is not None:
                    st.success(f'**Predicted Income for the Client: R$ {renda_prevista:,.2f}**')

