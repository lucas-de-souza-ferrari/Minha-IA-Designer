import streamlit as st
import pandas as pd
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
import matplotlib.pyplot as plt

# Configuração da página
st.set_page_config(
    page_title="EngageAI - Previsão de Resultados",
    page_icon="❤️",
    layout="wide"
)

# Título e descrição
st.title("❤️ EngageAI - Previsão de Resultados em Posts")
st.markdown("""
Esta aplicação utiliza Machine Learning para prever o resultado que um post pode alcançar 
com base em suas características visuais e de conteúdo.
""")

# Função para treinar e salvar o modelo
@st.cache_resource
def treinar_modelo():
    """Treina o modelo se ele não existir"""
    modelo_path = "modelo_random_forest.joblib"
    
    if not os.path.exists(modelo_path):
        st.info("Treinando o modelo pela primeira vez... Isso pode levar alguns segundos.")
        
        # Carregar dados
        df = pd.read_csv("dataset csv.csv", sep=";", encoding='latin-1')
        
        # Separar features e target
        X = df.drop("resultados", axis=1)
        y = df["resultados"]
        
        # Dividir em treino e teste
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Criar e treinar modelo
        modelo = RandomForestRegressor(n_estimators=200, random_state=42)
        modelo.fit(X_train, y_train)
        
        # Salvar modelo
        joblib.dump(modelo, modelo_path)
        st.success("Modelo treinado e salvo com sucesso!")
        
        return modelo, X.columns.tolist()
    else:
        # Carregar modelo existente
        modelo = joblib.load(modelo_path)
        
        # Carregar dados para obter as colunas
        df = pd.read_csv("dataset csv.csv", sep=";", encoding='latin-1')
        X = df.drop("resultados", axis=1)
        
        return modelo, X.columns.tolist()

# Carregar modelo
modelo, colunas_features = treinar_modelo()

# Criar duas colunas para organizar os inputs
col1, col2 = st.columns(2)

with col1:
    st.subheader("📝 Características Visuais")
    
    tem_muito_texto = st.selectbox(
        "Tem muito texto?",
        options=[0, 1],
        format_func=lambda x: "Não" if x == 0 else "Sim",
        help="O post contém muito texto?"
    )
    
    paleta_cores = st.selectbox(
        "Paleta de cores",
        options=[0, 1, 2],
        format_func=lambda x: ["Sem paleta", "Cores neutras", "Vibrante"][x],
        help="Tipo de paleta de cores utilizada"
    )
    
    tem_rosto = st.selectbox(
        "Tem rosto?",
        options=[0, 1],
        format_func=lambda x: "Não" if x == 0 else "Sim",
        help="O post contém rosto de pessoa?"
    )
    
    tipo_rosto = st.selectbox(
        "Tipo de rosto",
        options=[0, 1, 2],
        format_func=lambda x: ["Nenhum", "Pessoa comum", "Celebridade"][x],
        help="Tipo de rosto presente no post"
    )
    
    quantidade_fontes = st.slider(
        "Quantidade de fontes",
        min_value=0,
        max_value=5,
        value=2,
        help="Número de fontes diferentes utilizadas"
    )
    
    proporcao_post = st.selectbox(
        "Proporção do post",
        options=[0, 1, 2],
        format_func=lambda x: ["Quadrado", "Retrato", "Paisagem"][x],
        help="Formato/proporção do post"
    )
    
    tem_logo = st.selectbox(
        "Tem logo?",
        options=[0, 1],
        format_func=lambda x: "Não" if x == 0 else "Sim",
        help="O post contém logo de marca?"
    )

with col2:
    st.subheader("🎯 Características de Conteúdo")
    
    tipo_post = st.selectbox(
        "Tipo de post",
        options=[0, 1],
        format_func=lambda x: ["Card único", "Carrossel"][x],
        help="Categoria do conteúdo do post"
    )
    
    e_patrocinado = st.selectbox(
        "É patrocinado?",
        options=[0, 1],
        format_func=lambda x: "Não" if x == 0 else "Sim",
        help="O post é um anúncio pago?"
    )
    
    conteudo = st.selectbox(
        "Conteúdo",
        options=[0, 1, 2],
        format_func=lambda x: ["Informativo", "Não informativo", "Promocional"][x],
        help="Tipo de conteúdo apresentado"
    )
    
    publico = st.selectbox(
        "Público",
        options=[0, 1, 2],
        format_func=lambda x: ["Nicho", "Geral", "Amplo"][x],
        help="Tipo de público-alvo"
    )
    
    # Campo para verificar se o perfil é conhecido
    e_conhecido = st.selectbox(
        "Conhecido?",
        options=[0, 1],
        format_func=lambda x: "Não" if x == 0 else "Sim",
        help="O perfil é conhecido/verificado?"
    )
    
    # Campo para quantidade de seguidores do perfil
    quantidade_seguidores = st.number_input(
        "Seguidores",
        min_value=0,
        max_value=10000000,
        value=50000,
        step=1000,
        help="Quantidade de seguidores do perfil"
    )

# Botão de previsão
st.markdown("---")
if st.button("🔮 Prever Resultado", type="primary", use_container_width=True):
    # Criar DataFrame com os dados de entrada
    novo_post = pd.DataFrame({
        "tem muito texto": [tem_muito_texto],
        "paleta de cores": [paleta_cores],
        "tem rosto": [tem_rosto],
        "Tipo de rosto": [tipo_rosto],
        "quantidade de fontes": [quantidade_fontes],
        "proporcao post": [proporcao_post],
        "tem logo": [tem_logo],
        "tipo de post": [tipo_post],
        " e patrocinado?": [e_patrocinado],
        "conteudo": [conteudo],
        "publico ": [publico],
        "e conhecido?": [e_conhecido],
        "quantidade de seguidores": [quantidade_seguidores]
    })
    
    # Garantir que as colunas estão na ordem correta
    novo_post = novo_post[colunas_features]
    
    # Fazer previsão
    previsao = modelo.predict(novo_post)[0]
    
    # Exibir resultado
    st.success("### 🎉 Previsão Concluída!")
    
    # Criar três colunas para exibir métricas
    metric_col1, metric_col2, metric_col3 = st.columns(3)
    
    with metric_col1:
        # Mapear resultado numérico para categoria
        resultado_map = {0: "Baixo", 1: "Médio", 2: "Alto"}
        resultado_categoria = resultado_map.get(round(previsao), "Desconhecido")
        st.metric(
            label="Resultado Previsto",
            value=resultado_categoria
        )
    
    with metric_col2:
        # Calcular engajamento estimado (resultado / seguidores * 100)
        if quantidade_seguidores > 0:
            taxa_engajamento = (previsao / quantidade_seguidores) * 100
            st.metric(
                label="Taxa de Engajamento",
                value=f"{taxa_engajamento:.2f}%"
            )
        else:
            st.metric(
                label="Taxa de Engajamento",
                value="N/A"
            )
    
    with metric_col3:
        # Classificar a confiança
        resultado_round = round(previsao)
        confianca = 100 - abs(previsao - resultado_round) * 100
        
        st.metric(
            label="Confiança da Previsão",
            value=f"{confianca:.1f}%"
        )
    
    # Exibir gráfico de comparação
    st.markdown("### 📊 Distribuição de Probabilidades")
    
    # Criar gráfico de barras para as probabilidades
    fig, ax = plt.subplots(figsize=(10, 4))
    
    categorias = ['Baixo (0)', 'Médio (1)', 'Alto (2)']
    
    # Calcular probabilidades baseadas na distância da previsão
    probs = []
    for i in range(3):
        dist = abs(previsao - i)
        prob = max(0, 1 - dist)
        probs.append(prob * 100)
    
    cores = ['#ff6b6b', '#ffd93d', '#6bcf7f']
    bars = ax.bar(categorias, probs, color=cores, alpha=0.7, edgecolor='black')
    
    # Destacar a categoria prevista
    resultado_idx = round(previsao)
    if 0 <= resultado_idx <= 2:
        bars[resultado_idx].set_alpha(1.0)
        bars[resultado_idx].set_linewidth(3)
    
    ax.set_ylabel('Probabilidade (%)', fontsize=12)
    ax.set_title('Distribuição de Probabilidades por Categoria', fontsize=14, fontweight='bold')
    ax.set_ylim(0, 100)
    ax.grid(axis='y', alpha=0.3)
    
    st.pyplot(fig)
    
    # Dicas para melhorar o engajamento
    st.markdown("### 💡 Dicas para Melhorar o Engajamento")
    
    dicas = []
    
    if tem_rosto == 0:
        dicas.append("✅ Considere adicionar rostos humanos ao post - isso tende a aumentar o engajamento")
    
    if e_patrocinado == 1:
        dicas.append("⚠️ Posts patrocinados geralmente têm menor engajamento orgânico")
    
    if quantidade_seguidores < 10000:
        dicas.append("📈 Trabalhe para aumentar sua base de seguidores para ampliar o alcance")
    
    if quantidade_fontes > 3:
        dicas.append("🎨 Considere reduzir o número de fontes para melhorar a legibilidade")
    
    if not dicas:
        dicas.append("🎯 Suas configurações estão otimizadas! Continue assim!")
    
    for dica in dicas:
        st.info(dica)

# Sidebar com informações adicionais
with st.sidebar:
    st.header("ℹ️ Sobre o Modelo")
    st.markdown("""
    **Algoritmo:** Random Forest Regressor
    
    **Features utilizadas:**
    - Características visuais (texto, cores, rostos)
    - Tipo de conteúdo
    - Métricas do perfil
    - Engajamento inicial
    
    **Objetivo:** Classificar o resultado de um post em três categorias: Baixo (0), Médio (1) ou Alto (2)
    """)
    
    st.markdown("---")
    st.markdown("**Desenvolvido com:**")
    st.markdown("- Python 🐍")
    st.markdown("- Streamlit 🎈")
    st.markdown("- Scikit-learn 🤖")
