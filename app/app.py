"""
Protótipo de apoio à decisão: risco de disglicemia nas próximas 24 h em pacientes de UTI.

Executar (dentro da pasta app/):
    streamlit run app.py

Arquivos necessários na mesma pasta (gerados pelos notebooks 5 e 6):
    modelo_app.joblib  — melhor modelo otimizado (XGBoost com os atributos selecionados)
    config_app.json    — descrição dos atributos, pacientes fictícios, importância global e métricas
"""
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st

PASTA = Path(__file__).parent
LIMIAR = 0.5

st.set_page_config(page_title="Risco de disglicemia na UTI", page_icon="🩺", layout="wide")


@st.cache_resource
def carregar():
    modelo = joblib.load(PASTA / "modelo_app.joblib")
    with open(PASTA / "config_app.json", encoding="utf-8") as f:
        config = json.load(f)
    explainer = shap.TreeExplainer(modelo)
    return modelo, explainer, config


modelo, explainer, config = carregar()
info = {a["nome"]: a for a in config["atributos"]}
nomes = [a["nome"] for a in config["atributos"]]   
pacientes = config["pacientes"]


ROTULOS = {
    "GLICEMIA": "Glicemia atual (mg/dL)",
    "GLIC_MEDIA_24H": "Glicemia média nas últimas 24 h (mg/dL)",
    "GLIC_DP_24H": "Desvio-padrão da glicemia nas últimas 24 h (mg/dL)",
    "GLIC_MIN_24H": "Menor glicemia nas últimas 24 h (mg/dL)",
    "GLIC_MAX_24H": "Maior glicemia nas últimas 24 h (mg/dL)",
    "GLIC_N_24H": "Nº de medições de glicemia nas últimas 24 h",
    "GLIC_HIPO_24H": "Nº de hipoglicemias (<70) nas últimas 24 h",
    "GLIC_HIPER_24H": "Nº de hiperglicemias (>180) nas últimas 24 h",
    "FREQ_CARDICA": "Frequência cardíaca (bpm)",
    "FREQ_RESPIRATORIA": "Frequência respiratória (irpm)",
    "PRESSAO_ARTERIAL": "Pressão arterial (mmHg)",
    "TEMPERATURA": "Temperatura (°C)",
    "SATURACAO_O2": "Saturação de O₂ (%)",
    "PESO": "Peso (kg)",
    "ALTURA": "Altura (cm)",
    "IDADE": "Idade (anos)",
    "SEXO": "Sexo masculino",
}


def rotulo(nome: str) -> str:
    if nome.endswith("_is_na"):
        return f"{rotulo(nome[:-6])}: não medido(a)"
    return ROTULOS.get(nome, nome.strip())


def abreviar(texto: str, tam: int = 45) -> str:
    return texto if len(texto) <= tam else texto[: tam - 3] + "..."


def chave(nome: str) -> str:
    return f"campo_{nomes.index(nome)}"


def carregar_paciente():
    valores = pacientes[st.session_state["paciente"]]
    for nome in nomes:
        v = valores[nome]
        st.session_state[chave(nome)] = bool(v) if info[nome]["binario"] else float(v)


if "paciente" not in st.session_state:
    st.session_state["paciente"] = list(pacientes)[0]
    carregar_paciente()


def montar_entrada() -> pd.DataFrame:
    linha = {}
    for nome in nomes:
        v = st.session_state[chave(nome)]
        linha[nome] = int(v) if info[nome]["binario"] else float(v)
    # Se o profissional marcou "não medido", o valor numérico vira o valor típico do treino
    # (o modelo foi treinado com valores imputados + indicador de ausência)
    for nome in nomes:
        na = f"{nome}_is_na"
        if na in info and linha[na] == 1:
            linha[nome] = info[nome]["mediana"]
    return pd.DataFrame([linha], columns=nomes)


def explicar(X: pd.DataFrame):
    exp = explainer(X, check_additivity=False)
    valores, bases = np.array(exp.values), np.ravel(exp.base_values)
    if valores.ndim == 3:               # modelos com uma explicação por classe → classe 1
        return valores[0, :, 1], float(bases[1])
    return valores[0], float(bases[0])  # XGBoost: uma explicação, em log-odds


def descrever_valor(nome: str, valor: float) -> str:
    if info[nome]["binario"]:
        return "sim" if valor == 1 else "não"
    na = f"{nome}_is_na"
    if na in info and st.session_state[chave(na)]:
        return "não medido"
    return f"{valor:.1f}" if nome == "TEMPERATURA" else f"{valor:.0f}"



# Cabeçalho

st.title("🩺 Risco de disglicemia nas próximas 24 horas")
st.caption(
    "Protótipo - Estima a probabilidade de alguma glicemia fora da faixa-alvo "
    "(70–180 mg/dL) nas próximas 24 h, a partir dos dados do prontuário no momento atual. "
)

c1, c2 = st.columns([3, 1])
c1.radio("Paciente de exemplo (dados fictícios)", list(pacientes), key="paciente",
         on_change=carregar_paciente, horizontal=True)
c2.button("↺ Restaurar valores do exemplo", on_click=carregar_paciente, use_container_width=True)

st.divider()
col_entrada, col_resultado = st.columns([3, 2], gap="large")


# Coluna da esquerda, os atributos do modelo

grupo_glic = [n for n in nomes if n.startswith("GLIC")]
# Sinais vitais e dados do paciente: numéricos, sexo e indicadores "não medido" dos sinais vitais
numericos = [n for n in nomes if n not in grupo_glic
             and (not info[n]["binario"] or n.endswith("_is_na") or n == "SEXO")]
binarios = [n for n in nomes if n not in grupo_glic and n not in numericos]


def desenhar_campo(nome: str, container):
    a = info[nome]
    if a["binario"]:
        container.checkbox(rotulo(nome), key=chave(nome), help=f"Variável no modelo: {nome}")
    else:
        na = f"{nome}_is_na"
        nao_medido = na in info and st.session_state.get(chave(na), False)
        container.number_input(
            rotulo(nome), min_value=float(a["min"]), max_value=float(a["max"]),
            step=float(a["passo"]), format="%.1f" if a["passo"] < 1 else "%.0f",
            key=chave(nome), disabled=nao_medido, help=f"Variável no modelo: {nome}",
        )


def desenhar_grupo(titulo: str, lista: list):
    if not lista:
        return
    st.markdown(f"**{titulo}**")
    cols = st.columns(2)
    for i, nome in enumerate(lista):
        desenhar_campo(nome, cols[i % 2])


with col_entrada:
    st.subheader("Dados do paciente")
    desenhar_grupo("Glicemia (atual e últimas 24 h)", grupo_glic)
    desenhar_grupo("Sinais vitais e dados do paciente", numericos)
    desenhar_grupo("Medicamentos, soluções, dieta, dispositivos e diagnósticos", binarios)


# Coluna da direita, previsão e explicabilidade

X = montar_entrada()
prob = float(modelo.predict_proba(X)[0, 1])
valores_shap, base = explicar(X)

with col_resultado:
    st.subheader("Resultado")
    st.metric("Probabilidade de disglicemia nas próximas 24 h", f"{prob:.0%}")
    st.progress(prob)
    if prob >= LIMIAR:
        st.error(f"**Risco alto**: o modelo prevê disglicemia (limiar de {LIMIAR:.0%}).")
    else:
        st.success(f"**Risco baixo**: o modelo não prevê disglicemia (limiar de {LIMIAR:.0%}).")

    st.markdown("**Principais fatores para este paciente**")
    ordem = np.argsort(-np.abs(valores_shap))[:5]
    for i in ordem:
        nome, v = nomes[i], valores_shap[i]
        seta, efeito = ("🔺", "aumentou") if v > 0 else ("🔻", "reduziu")
        st.markdown(
            f"{seta} **{abreviar(rotulo(nome), 60)}** = {descrever_valor(nome, X.iloc[0, i])}: "
            f"{efeito} o risco (impacto {abs(v):.2f})"
        )
    prob_base = 1 / (1 + np.exp(-base))
    st.caption(f"Ponto de partida (risco médio no treino): {prob_base:.0%}. "
               "O impacto é o valor SHAP: quanto maior, mais o fator pesou na previsão.")

    # Waterfall SHAP do paciente
    with st.expander("📊 Explicação detalhada (gráfico SHAP do paciente)", expanded=True):
        exp_paciente = shap.Explanation(
            values=valores_shap, base_values=base, data=X.iloc[0].values,
            feature_names=[abreviar(rotulo(n)) for n in nomes],
        )
        shap.plots.waterfall(exp_paciente, max_display=10, show=False)
        fig = plt.gcf()
        fig.set_size_inches(8, 5.5)
        st.pyplot(fig, clear_figure=True)
        st.caption("Barras vermelhas aumentam o risco e azuis reduzem")

    # Importância global (pré-calculada no notebook 6 sobre o conjunto de teste)
    if "importancia_global" in config:
        with st.expander("🌐 O que mais pesa no modelo, em geral"):
            imp = pd.DataFrame(config["importancia_global"]).sort_values("valor").tail(15)
            fig, ax = plt.subplots(figsize=(8, 6))
            ax.barh([abreviar(rotulo(n)) for n in imp["nome"]], imp["valor"], color="#1f77b4")
            ax.set_xlabel("Impacto médio na previsão (|SHAP| médio, em log-odds)")
            ax.grid(axis="x", alpha=0.3)
            plt.tight_layout()
            st.pyplot(fig, clear_figure=True)

    # Informações do modelo
    with st.expander("ℹ️ Sobre o modelo"):
        m = config["metricas_teste"]
        st.markdown(
            f"- **Modelo:** {config['modelo']}, com atributos escolhidos por SelectKBest\n"
            f"- **Alvo:** alguma glicemia fora de 70–180 mg/dL nas 24 h seguintes ao registro\n"
            f"({config['n_internacoes_teste']} internações)\n"
            f"- **Desempenho no teste:** ROC-AUC {m['ROC_AUC']:.3f} · F1 {m['F1']:.3f} · "
            f"sensibilidade {m['Recall']:.3f} · especificidade {m['Especificidade']:.3f}\n"
        )