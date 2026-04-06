import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests

st.set_page_config(
    page_title="ETF para Imigrantes Brasileiros",
    page_icon="📈",
    layout="wide",
)

# ─── Referências históricas (médias ~15 anos, 2010-2024) ─────────────────────

CDI_HIST_AVG  =  9.5   # CDI médio 2010-2024 (variou de 2% a 14%)
FX_HIST_AVG   =  3.5   # Depreciação média R$/€ 2010-2024
IBOV_HIST_AVG = 10.0   # IBOVESPA retorno total nominal em R$ (preço + dividendos)

WHT_IE = 0.15
WHT_NI = 0.30

# ─── Dados ───────────────────────────────────────────────────────────────────

COUNTRIES = {
    "Portugal (regime geral)":  {"cgt": 0.28,  "wt": 0.0,   "notes": "28% sobre mais-valias"},
    "Portugal — NHR / IFICI":   {"cgt": 0.00,  "wt": 0.0,   "notes": "Rendimentos de fonte estrangeira podem ser isentos por 10 anos", "nhr": True},
    "Alemanha":                 {"cgt": 0.264, "wt": 0.0,   "notes": "25% + Solidaritätszuschlag ≈ 26,4%"},
    "França":                   {"cgt": 0.30,  "wt": 0.0,   "notes": "30% Prélèvement Forfaitaire Unique"},
    "Espanha":                  {"cgt": 0.21,  "wt": 0.0,   "notes": "19–21% sobre ganhos de capital"},
    "Itália":                   {"cgt": 0.26,  "wt": 0.0,   "notes": "26% imposta sostitutiva"},
    "Reino Unido":              {"cgt": 0.20,  "wt": 0.0,   "notes": "20% CGT"},
    "Irlanda":                  {"cgt": 0.41,  "wt": 0.0,   "notes": "41% exit tax sobre ETFs acumulativos"},
    "Países Baixos":            {"cgt": 0.0,   "wt": 0.036, "notes": "Box 3: ~3,6%/ano sobre patrimônio"},
    "Bélgica":                  {"cgt": 0.00,  "wt": 0.0,   "notes": "Sem CGT sobre ETFs acumulativos; TOB na transação"},
    "Suíça":                    {"cgt": 0.00,  "wt": 0.0,   "notes": "Sem CGT federal; imposto cantonal sobre patrimônio"},
    "Noruega":                  {"cgt": 0.378, "wt": 0.0,   "notes": "37,8% incluindo taxa de acumulação"},
    "Brasil":                   {"cgt": 0.15,  "wt": 0.0,   "notes": "15% sobre ganhos no exterior"},
}

FACTORS = {
    # Retornos brutos estimados com base nos índices MSCI World Factor (~20 anos)
    # Value: laggard da última década mas histórico 20a ~9-10%
    # Momentum: 20a ~11-12%; Quality: 20a ~10-11%; Size: 20a ~9%; MinVol: 20a ~8-9%
    "Value":          {"gross": 0.096, "ter": 0.0025, "div": 0.030, "etf": "IWVL"},
    "Momentum":       {"gross": 0.115, "ter": 0.0030, "div": 0.015, "etf": "IMTM"},
    "Quality":        {"gross": 0.105, "ter": 0.0020, "div": 0.020, "etf": "IWQU"},
    "Size":           {"gross": 0.097, "ter": 0.0025, "div": 0.025, "etf": "IUSN"},
    "Min Volatility": {"gross": 0.085, "ter": 0.0020, "div": 0.025, "etf": "MVOL"},
}

# MSCI World 20-year annualized ~9.8% USD; TER real do IWDA = 0.20%
ALL_WORLD = {"gross": 0.095, "ter": 0.0020, "div": 0.020, "etf": "IWDA / VWCE"}

# Tabela estática de ETFs reais para referência do usuário
ETF_EXAMPLES = pd.DataFrame([
    {"Ticker": "IWDA",  "Nome":        "iShares Core MSCI World",        "Domicílio": "🇮🇪 Irlanda",    "WHT": "15%", "TER": "0.20%", "Índice": "MSCI World",       "Acumulação": "✅"},
    {"Ticker": "VWCE",  "Nome":        "Vanguard FTSE All-World Acc",     "Domicílio": "🇮🇪 Irlanda",    "WHT": "15%", "TER": "0.22%", "Índice": "FTSE All-World",   "Acumulação": "✅"},
    {"Ticker": "CSPX",  "Nome":        "iShares Core S&P 500",            "Domicílio": "🇮🇪 Irlanda",    "WHT": "15%", "TER": "0.07%", "Índice": "S&P 500",          "Acumulação": "✅"},
    {"Ticker": "MEUD",  "Nome":        "Amundi MSCI Europe",              "Domicílio": "🇮🇪 Irlanda",    "WHT": "15%", "TER": "0.15%", "Índice": "MSCI Europe",      "Acumulação": "✅"},
    {"Ticker": "XDWD",  "Nome":        "Xtrackers MSCI World Swap",       "Domicílio": "🇱🇺 Luxemburgo", "WHT": "30%", "TER": "0.19%", "Índice": "MSCI World",       "Acumulação": "✅"},
    {"Ticker": "DBXW",  "Nome":        "Xtrackers MSCI World (dist.)",    "Domicílio": "🇱🇺 Luxemburgo", "WHT": "30%", "TER": "0.19%", "Índice": "MSCI World",       "Acumulação": "❌"},
    {"Ticker": "LU0392494562", "Nome": "Amundi MSCI World (antigo)",      "Domicílio": "🇱🇺 Luxemburgo", "WHT": "30%", "TER": "0.38%", "Índice": "MSCI World",       "Acumulação": "✅"},
])

# Pré-computa retornos médios de cada estratégia (para exibição informativa)
_n   = len(FACTORS)
_g_f = sum(f["gross"] for f in FACTORS.values()) / _n
_t_f = sum(f["ter"]   for f in FACTORS.values()) / _n
_d_f = sum(f["div"]   for f in FACTORS.values()) / _n
_r_f_ie = _g_f - _d_f * WHT_IE - _t_f
_r_f_ni = _g_f - _d_f * WHT_NI - _t_f

_g_w  = ALL_WORLD["gross"]
_t_w  = ALL_WORLD["ter"]
_d_w  = ALL_WORLD["div"]
_r_w_ie = _g_w - _d_w * WHT_IE - _t_w
_r_w_ni = _g_w - _d_w * WHT_NI - _t_w


# ─── Câmbio automático (BCE via frankfurter.app) ─────────────────────────────

@st.cache_data(ttl=3600)
def fetch_eur_brl() -> tuple[float, str]:
    """Busca EUR/BRL do BCE (atualizado diariamente). Cache de 1 hora."""
    try:
        r = requests.get("https://api.frankfurter.app/latest?from=EUR&to=BRL", timeout=5)
        data = r.json()
        return float(data["rates"]["BRL"]), data["date"]
    except Exception:
        return 5.85, "indisponível"


# ─── Funções ─────────────────────────────────────────────────────────────────

def net_fund_return(gross, ter, div, ireland: bool) -> float:
    """
    Retorno líquido anual do fundo, já descontada a WHT sobre dividendos e o TER.
    A WHT incide sobre os dividendos recebidos pelo fundo antes de reinvestir.
    """
    wht = WHT_IE if ireland else WHT_NI
    return gross - div * wht - ter


def simulate(initial: float, r: float, years: int,
             monthly: float = 0.0, annual_wt: float = 0.0) -> np.ndarray:
    """
    Simula o crescimento do patrimônio ano a ano.

    CORREÇÃO vs versão anterior:
    - Aportes mensais entram distribuídos ao longo do ano (não todos no início).
    - Aproximação: aportes anuais rendem metade da taxa anual (equivalente a
      entrar uniformemente ao longo dos 12 meses).
    - Fórmula: v[i] = (v[i-1] * (1+r) + monthly*12 * (1 + r/2)) * (1 - annual_wt)

    annual_wt: imposto anual sobre patrimônio (ex: Box 3 nos Países Baixos).
    """
    v = np.zeros(years + 1)
    v[0] = initial
    for i in range(1, years + 1):
        # Patrimônio anterior cresce à taxa r
        # Aportes do ano entram ao longo do período → rendem r/2 em média
        v[i] = (v[i - 1] * (1 + r) + monthly * 12 * (1 + r / 2)) * (1 - annual_wt)
    return v


def net_progression(gross_v: np.ndarray, initial: float, monthly: float, cgt: float) -> np.ndarray:
    """
    Valor líquido por ano, simulando venda total naquele momento e pagamento de CGT
    sobre o ganho de capital (patrimônio bruto − total investido).

    Limitação documentada: assume custo médio de aquisição uniforme (todos os
    aportes mensais tratados como se tivessem o mesmo preço de entrada). Em
    carteiras reais, o custo médio pode ser otimizado. Para fins comparativos,
    essa simplificação é adequada.
    """
    result = np.zeros(len(gross_v))
    for i in range(len(gross_v)):
        invested = initial + monthly * 12 * i
        gain = gross_v[i] - invested
        result[i] = gross_v[i] - max(0.0, gain * cgt)
    return result


def strategy_params(strategy: str):
    if strategy.startswith("Factor"):
        return _g_f, _t_f, _d_f, "Factor Investing"
    return _g_w, _t_w, _d_w, "ETF All World"


# ─── Interface ────────────────────────────────────────────────────────────────

st.title("📈 Calculadora ETF para Imigrantes Brasileiros na Europa")
st.markdown(
    "Simule o crescimento do patrimônio com ETFs europeus e compare com CDI e IBOVESPA. "
    "**Todos os valores já líquidos de impostos.**"
)
st.divider()

# ── Inputs ────────────────────────────────────────────────────────────────────

col_a, col_b, col_c = st.columns([1.2, 1.1, 1.2])

with col_a:
    st.markdown("##### Perfil do investimento")
    country = st.selectbox("🌍 País de Residência", list(COUNTRIES.keys()))
    cdata   = COUNTRIES[country]
    st.caption(f"ℹ️ {cdata['notes']}")
    if cdata.get("nhr"):
        st.info("💡 NHR/IFICI: ganhos de fonte estrangeira podem ser isentos por 10 anos.")

    inv     = st.number_input("💰 Capital Inicial (€)", min_value=0, max_value=10_000_000,
                               value=10_000, step=500, format="%d")
    monthly = st.number_input("➕ Aporte Mensal (€)", min_value=0, max_value=50_000,
                               value=300, step=100, format="%d")
    years   = st.slider("📅 Horizonte (anos)", 1, 40, 20)

with col_b:
    st.markdown("##### Estratégia ETF")

    strategy = st.radio(
        "📊 Estratégia de Investimento",
        ["Factor Investing (5 fatores × 20%)", "ETF All World"],
    )

    if strategy.startswith("Factor"):
        st.info(
            f"**Retorno bruto anual estimado: {_g_f*100:.1f}%**  \n"
            f"🔹 {_r_f_ie*100:.2f}%/ano líq. — ETF Irlanda  \n"
            f"🔹 {_r_f_ni*100:.2f}%/ano líq. — ETF Não-Irlanda  \n\n"
            f"*Referência MSCI (fev/2026):*  \n"
            f"Momentum 31a: 11,7% · Quality 10a: 12,5%  \n"
            f"Small Cap 25a: 9,7% · Min Vol 10a: 8,2-8,7%  \n"
            f"*Modelo usa médias conservadoras de longo prazo.*"
        )
    else:
        st.info(
            f"**Retorno bruto anual estimado: {_g_w*100:.1f}%**  \n"
            f"🔹 {_r_w_ie*100:.2f}%/ano líq. — ETF Irlanda  \n"
            f"🔹 {_r_w_ni*100:.2f}%/ano líq. — ETF Não-Irlanda  \n\n"
            f"*Referência MSCI World (fev/2026):*  \n"
            f"10 anos: 13,85% bruto · 20+ anos: ~7-8% net  \n"
            f"*Modelo usa 9,5% — entre os dois, prudente para 20-30a.*"
        )

    st.markdown("")
    _eur_brl_auto, _eur_brl_date = fetch_eur_brl()
    st.caption(f"💱 **Câmbio EUR/BRL** — taxa BCE de {_eur_brl_date}: **{_eur_brl_auto:.4f}**")
    eur_brl = st.number_input(
        "Ajustar câmbio manualmente (opcional)",
        min_value=3.0, max_value=20.0,
        value=float(round(_eur_brl_auto, 2)),
        step=0.05, format="%.2f",
        help="Pré-preenchido automaticamente com a taxa do BCE. Edite se quiser simular outro cenário.",
    )

with col_c:
    st.markdown("##### Comparação Brasil 🇧🇷")

    ir_br = st.slider("Alíquota IR sobre ganhos (%)", 10.0, 22.5, 15.0, step=0.5) / 100

    cdi_rate = st.slider(
        "CDI / Selic bruto anual esperado (%)",
        min_value=2.0, max_value=18.0, value=float(CDI_HIST_AVG), step=0.5,
        help="Histórico 2010-2024: variou de 2% (2020) a 14% (2016). Média ~9,5%.",
    ) / 100
    st.caption(f"📌 Média histórica ~15 anos: **{CDI_HIST_AVG}%** a.a.")

    ibov_rate = st.slider(
        "IBOVESPA retorno bruto anual esperado (%)",
        min_value=2.0, max_value=25.0, value=float(IBOV_HIST_AVG), step=0.5,
        help="Retorno total (preço + dividendos) em R$ nominal. Histórico 2010-2024: ~10% a.a.",
    ) / 100
    st.caption(f"📌 Média histórica ~15 anos: **{IBOV_HIST_AVG}%** a.a. (retorno total em R$)")

    fx_dep = st.slider(
        "Depreciação do R$ vs € ao ano (%)",
        min_value=-5.0, max_value=15.0, value=float(FX_HIST_AVG), step=0.5,
        help="Histórico 2010-2024: média ~3,5%/ano.",
    ) / 100
    st.caption(f"📌 Média histórica ~15 anos: **{FX_HIST_AVG}%** a.a.")

st.divider()

# ── Cálculos ──────────────────────────────────────────────────────────────────

cgt       = cdata["cgt"]
annual_wt = cdata["wt"]

g, t, d, strat_label = strategy_params(strategy)

r_ie = net_fund_return(g, t, d, ireland=True)
r_ni = net_fund_return(g, t, d, ireland=False)

v_ie = simulate(inv, r_ie, years, monthly, annual_wt)
v_ni = simulate(inv, r_ni, years, monthly, annual_wt)

nl_ie = net_progression(v_ie, inv, monthly, cgt)
nl_ni = net_progression(v_ni, inv, monthly, cgt)

# CDI convertido para € usando paridade de poder de compra ajustada por câmbio
cdi_net_brl  = cdi_rate * (1 - ir_br)
cdi_net_eur  = (1 + cdi_net_brl) / (1 + fx_dep) - 1
v_cdi        = simulate(inv, cdi_net_eur, years, monthly)

# IBOVESPA convertido para €
ibov_net_brl = ibov_rate * (1 - ir_br)
ibov_net_eur = (1 + ibov_net_brl) / (1 + fx_dep) - 1
v_ibov       = simulate(inv, ibov_net_eur, years, monthly)

total_inv    = inv + monthly * 12 * years
capital_line = np.array([inv + monthly * 12 * i for i in range(years + 1)])
yr           = list(range(years + 1))

# ── Gráfico ───────────────────────────────────────────────────────────────────

fig = go.Figure()

fig.add_trace(go.Scatter(
    x=yr, y=nl_ie,
    name=f"ETF Irlanda — líquido · {r_ie*100:.2f}%/ano (CGT {cgt*100:.1f}%)",
    line=dict(color="#27ae60", width=3),
    hovertemplate="Ano %{x} | <b>€ %{y:,.0f}</b><extra>ETF Irlanda</extra>",
))
fig.add_trace(go.Scatter(
    x=yr, y=nl_ni,
    name=f"ETF Não-Irlanda — líquido · {r_ni*100:.2f}%/ano (CGT {cgt*100:.1f}%)",
    line=dict(color="#16a085", width=2, dash="dash"),
    hovertemplate="Ano %{x} | <b>€ %{y:,.0f}</b><extra>ETF Não-Irlanda</extra>",
))
fig.add_trace(go.Scatter(
    x=yr, y=v_cdi,
    name=f"CDI Brasil — líquido em € · {cdi_net_eur*100:.2f}%/ano",
    line=dict(color="#e67e22", width=2.5, dash="dot"),
    hovertemplate="Ano %{x} | <b>€ %{y:,.0f}</b><extra>CDI em €</extra>",
))
fig.add_trace(go.Scatter(
    x=yr, y=v_ibov,
    name=f"IBOVESPA — líquido em € · {ibov_net_eur*100:.2f}%/ano",
    line=dict(color="#8e44ad", width=2.5, dash="dashdot"),
    hovertemplate="Ano %{x} | <b>€ %{y:,.0f}</b><extra>IBOVESPA em €</extra>",
))
fig.add_trace(go.Scatter(
    x=yr, y=capital_line,
    name="Capital investido",
    line=dict(color="#bdc3c7", width=1.5, dash="dot"),
    hovertemplate="Ano %{x} | € %{y:,.0f}<extra>Capital investido</extra>",
))

fig.update_layout(
    title=f"{strat_label} · {country} · {years} anos — <b>Valor líquido após impostos</b>",
    xaxis_title="Anos",
    yaxis_title="Valor Líquido (€)",
    hovermode="x unified",
    height=540,
    plot_bgcolor="white",
    yaxis=dict(gridcolor="#eeeeee", tickformat=",.0f"),
    xaxis=dict(gridcolor="#eeeeee"),
    legend=dict(orientation="h", yanchor="bottom", y=-0.35, xanchor="center", x=0.5),
)

st.plotly_chart(fig, use_container_width=True)

# ── Resultados ────────────────────────────────────────────────────────────────

st.subheader(f"Resultados ao final de {years} anos")

r1, r2, r3, r4, r5 = st.columns(5)

def metric_brl(col, label, eur_val: float, rate: float, invested: float):
    gain = eur_val - invested
    col.metric(label, f"€ {eur_val:,.0f}", f"+€ {gain:,.0f}" if gain >= 0 else f"-€ {abs(gain):,.0f}")
    col.markdown(
        f"<p style='font-size:0.78rem;color:#888;margin-top:-8px;'>≈ R$ {eur_val*rate:,.0f}</p>",
        unsafe_allow_html=True,
    )

metric_brl(r1, "ETF Irlanda — Líquido",       nl_ie[-1],   eur_brl, total_inv)
metric_brl(r2, "ETF Não-Irlanda — Líquido",   nl_ni[-1],   eur_brl, total_inv)
metric_brl(r3, "CDI Brasil — em €",           v_cdi[-1],   eur_brl, total_inv)
metric_brl(r4, "IBOVESPA — em €",             v_ibov[-1],  eur_brl, total_inv)

r5.metric("💰 Total Investido", f"€ {total_inv:,.0f}")
r5.markdown(
    f"<p style='font-size:0.78rem;color:#888;margin-top:-8px;'>≈ R$ {total_inv*eur_brl:,.0f}</p>",
    unsafe_allow_html=True,
)

# ── Destaques ─────────────────────────────────────────────────────────────────

st.divider()
d1, d2 = st.columns(2)

melhor_etf   = max(nl_ie[-1], nl_ni[-1])
nome_etf     = "ETF Irlanda" if nl_ie[-1] >= nl_ni[-1] else "ETF Não-Irlanda"
melhor_br    = max(v_cdi[-1], v_ibov[-1])
nome_br      = "IBOVESPA" if v_ibov[-1] >= v_cdi[-1] else "CDI"
diff_etf_ni  = nl_ie[-1] - nl_ni[-1]
diff_etf_br  = melhor_etf - melhor_br

with d1:
    if diff_etf_ni > 0:
        st.success(
            f"✅ ETF **Irlanda** supera Não-Irlanda em **€ {diff_etf_ni:,.0f}** "
            f"(≈ R$ {diff_etf_ni*eur_brl:,.0f}) após {years} anos."
        )
    elif diff_etf_ni < 0:
        st.warning(
            f"⚠️ ETF **Não-Irlanda** supera Irlanda em **€ {abs(diff_etf_ni):,.0f}** "
            f"(≈ R$ {abs(diff_etf_ni)*eur_brl:,.0f}) após {years} anos."
        )
    else:
        st.info("Irlanda e Não-Irlanda produzem resultado idêntico.")

with d2:
    if diff_etf_br > 0:
        st.success(
            f"✅ **{nome_etf}** supera o melhor brasileiro ({nome_br}) em "
            f"**€ {diff_etf_br:,.0f}** (≈ R$ {diff_etf_br*eur_brl:,.0f}) após {years} anos."
        )
    else:
        st.warning(
            f"⚠️ **{nome_br}** (em €) supera {nome_etf} em "
            f"**€ {abs(diff_etf_br):,.0f}** (≈ R$ {abs(diff_etf_br)*eur_brl:,.0f}) após {years} anos."
        )

st.caption(
    f"CDI: {cdi_rate*100:.1f}% bruto → {cdi_net_brl*100:.2f}% líq. R$ → **{cdi_net_eur*100:.2f}%/ano em €**   |   "
    f"IBOV: {ibov_rate*100:.1f}% bruto → {ibov_net_brl*100:.2f}% líq. R$ → **{ibov_net_eur*100:.2f}%/ano em €**   "
    f"(após IR {ir_br*100:.1f}% e depreciação cambial {fx_dep*100:.1f}%/ano)"
)

# ── Custo invisível ───────────────────────────────────────────────────────────
# Mostra quanto % do patrimônio final o investidor perde por escolher o ETF errado

st.divider()
st.subheader("🔍 O custo invisível da WHT")

if nl_ie[-1] > 0 and diff_etf_ni != 0:
    custo_pct = abs(diff_etf_ni) / nl_ie[-1] * 100
    if diff_etf_ni > 0:
        st.error(
            f"**Ao escolher um ETF domiciliado fora da Irlanda, você deixa de acumular "
            f"€ {diff_etf_ni:,.0f} em {years} anos.**  \n"
            f"Isso representa **{custo_pct:.1f}% do patrimônio final** que você teria com o ETF irlandês — "
            f"perdidos silenciosamente por withholding tax mais alto, sem aparecer em nenhum extrato."
        )
    else:
        st.info(
            f"Nos parâmetros atuais, o ETF não-irlandês supera o irlandês em € {abs(diff_etf_ni):,.0f}. "
            f"Isso pode ocorrer quando o dividend yield configurado é muito baixo, reduzindo o impacto da WHT."
        )

col_ci1, col_ci2, col_ci3 = st.columns(3)
col_ci1.metric("WHT Irlanda (tratado IE-EUA)",   "15%",  help="Retida pelo fundo antes de reinvestir dividendos")
col_ci2.metric("WHT Não-Irlanda (ex: Luxemburgo)", "30%", help="O dobro — impacto cresce exponencialmente")
col_ci3.metric(
    "Diferença de retorno anual",
    f"{abs(r_ie - r_ni)*100:.2f}%/ano",
    help="Parece pouco, mas composta por décadas gera diferença enorme"
)

# ── Tabela ano a ano ──────────────────────────────────────────────────────────

st.divider()
st.subheader("📊 Evolução ano a ano")

df_tabela = pd.DataFrame({
    "Ano":                     yr,
    "ETF Irlanda (€)":         nl_ie.astype(int),
    "ETF Não-Irlanda (€)":     nl_ni.astype(int),
    "Diferença (€)":           (nl_ie - nl_ni).astype(int),
    "CDI em € (€)":            v_cdi.astype(int),
    "IBOVESPA em € (€)":       v_ibov.astype(int),
    "Capital Investido (€)":   capital_line.astype(int),
})

# Formata colunas monetárias com separador de milhar
def fmt_eur(val):
    return f"€ {val:,}"

st.dataframe(
    df_tabela.style.format({
        "ETF Irlanda (€)":       fmt_eur,
        "ETF Não-Irlanda (€)":   fmt_eur,
        "Diferença (€)":         fmt_eur,
        "CDI em € (€)":          fmt_eur,
        "IBOVESPA em € (€)":     fmt_eur,
        "Capital Investido (€)": fmt_eur,
    }),
    hide_index=True,
    use_container_width=True,
    height=400,
)

# ── Premissas ─────────────────────────────────────────────────────────────────

with st.expander("📋 Premissas e parâmetros utilizados"):
    pa, pb = st.columns(2)

    with pa:
        if strategy.startswith("Factor"):
            rows = [
                (k, f"{v['gross']*100:.1f}%", f"{v['div']*100:.1f}%", f"{v['ter']*100:.3f}%", v["etf"])
                for k, v in FACTORS.items()
            ]
            df_fac = pd.DataFrame(rows, columns=["Fator", "Retorno bruto", "Div. yield", "TER", "ETF ex."])
            st.dataframe(df_fac, hide_index=True, use_container_width=True)
            st.caption(
                f"Média ponderada (20% em cada): {g*100:.2f}% bruto · {d*100:.2f}% yield · TER {t*100:.3f}%"
            )
        else:
            st.markdown(
                f"**All World ({ALL_WORLD['etf']}):** "
                f"{g*100:.1f}% bruto · {d*100:.1f}% yield · TER {t*100:.3f}%"
            )

    with pb:
        rows_p = [
            ("WHT Irlanda (tratado IE-EUA)", "15%"),
            ("WHT Não-Irlanda", "30%"),
            ("Retorno líq. ETF Irlanda", f"{r_ie*100:.2f}%/ano"),
            ("Retorno líq. ETF Não-Irlanda", f"{r_ni*100:.2f}%/ano"),
            (f"CGT em {country}", f"{cgt*100:.1f}%"),
            ("CDI líquido em €", f"{cdi_net_eur*100:.2f}%/ano"),
            ("IBOV líquido em €", f"{ibov_net_eur*100:.2f}%/ano"),
            ("EUR/BRL", f"{eur_brl:.2f}"),
            ("Modelo de aportes", "Distribuídos ao longo do ano (r/2 sobre aportes)"),
            ("CGT — base de cálculo", "Custo médio de aquisição uniforme (simplificação)"),
        ]
        if annual_wt > 0:
            rows_p.insert(5, ("Imposto anual sobre patrimônio", f"{annual_wt*100:.1f}%/ano"))
        st.dataframe(
            pd.DataFrame(rows_p, columns=["Parâmetro", "Valor"]),
            hide_index=True, use_container_width=True,
        )

    # Tabela de ETFs reais
    st.markdown("#### 📌 Exemplos de ETFs reais — Irlanda vs Luxemburgo")
    st.dataframe(ETF_EXAMPLES, hide_index=True, use_container_width=True)
    st.caption(
        "Fonte: dados públicos dos emissores (iShares, Vanguard, Xtrackers, Amundi). "
        "TER e domicílio podem mudar — verifique sempre no KIID do ETF antes de investir."
    )

    st.warning(
        "⚠️ Calculadora exclusivamente educativa. Rentabilidades passadas não garantem resultados futuros. "
        "Consulte um assessor financeiro e fiscal qualificado antes de investir."
    )
