import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

# Configuración de la página
st.set_page_config(
    page_title="Estimador Salarial PEA · Yopal",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Constantes
MODEL_PATH = Path(__file__).parent / "models" / "model_OLS"
GITHUB_NOTEBOOK_URL = (
    "https://github.com/antoniomedina99/Tesis_Yopal_PEA_Statsmodels/"
    "blob/main/notebooks/Reporte.ipynb"
)
FEATURE_COLUMNS = ["const", "q", "f", "x1", "x2", "g", "w", "z"]
EDUCATION_OPTIONS = [
    "Primaria o Bachillerato",
    "Técnico o Tecnólogo",
    "Profesional o Posgrado",
]


def format_cop(amount: float) -> str:
    """Formatea un valor numérico en pesos colombianos (COP)."""
    sign = "-" if amount < 0 else ""
    return f"{sign}${int(round(abs(amount))):,}".replace(",", ".")


def format_cop_md(amount: float) -> str:
    """Formatea en COP escapando '$' para evitar que Markdown lo interprete como LaTeX."""
    return format_cop(amount).replace("$", r"\$")


@st.cache_resource(show_spinner="Cargando modelo...")
def load_model():
    with open(MODEL_PATH, "rb") as file:
        return pickle.load(file)


def build_feature_df(
    recomendacion: str,
    estudio_fuera: str,
    nivel_educativo: str,
    genero: str,
    edad: int,
    experiencia: int,
) -> pd.DataFrame:
    q_val = 1 if recomendacion == "Con recomendación" else 0
    f_val = 1 if estudio_fuera == "Sí" else 0
    x1_val = 1 if nivel_educativo == "Primaria o Bachillerato" else 0
    x2_val = 1 if nivel_educativo == "Técnico o Tecnólogo" else 0
    g_val = 1 if genero == "Masculino" else 0

    row = [1, q_val, f_val, x1_val, x2_val, g_val, edad, experiencia]
    return pd.DataFrame([row], columns=FEATURE_COLUMNS)


def predict_income(x_df: pd.DataFrame, model) -> dict:
    """Devuelve ingreso estimado, intervalo de confianza del 95% y log-ingreso."""
    summary = model.get_prediction(x_df).summary_frame(alpha=0.05).iloc[0]
    log_mean = float(summary["mean"])
    return {
        "log_income": log_mean,
        "income": float(np.exp(log_mean)),
        "ci_lower": float(np.exp(float(summary["mean_ci_lower"]))),
        "ci_upper": float(np.exp(float(summary["mean_ci_upper"]))),
    }


def apply_minimal_styles():
    st.html(
        """
        <style>
        .block-container,
        [data-testid="stMainBlockContainer"] {
            max-width: 1080px;
            padding-top: 2rem;
            padding-bottom: 3rem;
        }
        [data-testid="stMetricValue"] {
            color: #1E3A8A;
            font-weight: 700;
            font-size: 1.55rem;
            line-height: 1.15;
            white-space: normal;
            overflow: visible;
            text-overflow: clip;
        }
        [data-testid="stMetricValue"] > div {
            white-space: normal;
            overflow: visible;
            text-overflow: clip;
        }
        [data-testid="stMetricLabel"] {
            min-height: auto !important;
        }
        [data-testid="stMetricLabel"] p,
        [data-testid="stCaptionContainer"] p {
            margin: 0 !important;
            line-height: 1.35 !important;
        }
        /* Perfil del trabajador (izquierda): bien espaciado ocupando todo el recuadro */
        [data-testid="column"] [data-testid="stVerticalBlock"] [data-testid="stVerticalBlock"]:has([data-testid="stSelectbox"]),
        [data-testid="stColumn"] [data-testid="stVerticalBlock"] [data-testid="stVerticalBlock"]:has([data-testid="stSelectbox"]) {
            gap: 1.2rem !important;
            min-height: 100%;
            justify-content: space-between;
        }
        [data-testid="column"] [data-testid="stVerticalBlock"]:has([data-testid="stSelectbox"]) h3,
        [data-testid="stColumn"] [data-testid="stVerticalBlock"]:has([data-testid="stSelectbox"]) h3 {
            padding-bottom: 0.2rem !important;
        }
        [data-testid="column"] [data-testid="stVerticalBlock"]:has([data-testid="stSelectbox"]) [data-testid="stCaptionContainer"],
        [data-testid="stColumn"] [data-testid="stVerticalBlock"]:has([data-testid="stSelectbox"]) [data-testid="stCaptionContainer"] {
            margin-bottom: 0.35rem !important;
        }
        /* Resultado de la estimación (derecha arriba): distribuido y con aire */
        [data-testid="column"] [data-testid="stVerticalBlock"] [data-testid="stVerticalBlock"]:has(hr),
        [data-testid="stColumn"] [data-testid="stVerticalBlock"] [data-testid="stVerticalBlock"]:has(hr) {
            gap: 0.7rem !important;
            min-height: 100%;
            justify-content: space-between;
        }
        [data-testid="column"] [data-testid="stVerticalBlock"]:has(hr) h3,
        [data-testid="stColumn"] [data-testid="stVerticalBlock"]:has(hr) h3 {
            padding-bottom: 0.35rem !important;
        }
        [data-testid="column"] [data-testid="stVerticalBlock"]:has(hr) [data-testid="stCaptionContainer"],
        [data-testid="stColumn"] [data-testid="stVerticalBlock"]:has(hr) [data-testid="stCaptionContainer"] {
            margin-top: 0.15rem !important;
            margin-bottom: 0.25rem !important;
        }
        /* Comparativa por nivel educativo (derecha abajo): aireado y distribuido */
        [data-testid="column"] [data-testid="stVerticalBlock"] [data-testid="stVerticalBlock"]:has([data-testid="stProgress"]),
        [data-testid="stColumn"] [data-testid="stVerticalBlock"] [data-testid="stVerticalBlock"]:has([data-testid="stProgress"]) {
            gap: 1.05rem !important;
            min-height: 100%;
            justify-content: space-between;
        }
        [data-testid="column"] [data-testid="stVerticalBlock"]:has([data-testid="stProgress"]) [data-testid="stCaptionContainer"],
        [data-testid="stColumn"] [data-testid="stVerticalBlock"]:has([data-testid="stProgress"]) [data-testid="stCaptionContainer"] {
            margin-bottom: 0.35rem !important;
        }
        [data-testid="stProgress"] {
            padding-top: 0.15rem;
            padding-bottom: 0.1rem;
        }
        [data-testid="column"] h3,
        [data-testid="stColumn"] h3 {
            font-size: 1.45rem !important;
            padding: 0 !important;
            margin: 0 !important;
        }
        hr {
            margin-top: 0.45rem !important;
            margin-bottom: 0.45rem !important;
        }
        </style>
        """
    )


def render_simulator_tab(model):
    col_form, col_result = st.columns([1, 1.15], gap="large")

    with col_form:
        with st.container(border=True, height=520):
            st.subheader("Perfil del trabajador")
            st.caption("Completa tu perfil para estimar el ingreso mensual.")

            nivel_educativo = st.selectbox(
                "Nivel de escolaridad culminado",
                options=EDUCATION_OPTIONS,
                index=2,
            )

            estudio_fuera = st.radio(
                "¿Estudió fuera del departamento de Casanare?",
                options=["Sí", "No"],
                index=0,
                horizontal=True,
            )

            recomendacion = st.radio(
                "¿Consiguió su trabajo actual con recomendación?",
                options=["Sin recomendación", "Con recomendación"],
                index=0,
                horizontal=True,
            )

            genero = st.radio(
                "Género",
                options=["Masculino", "Femenino"],
                index=0,
                horizontal=True,
            )

            c_edad, c_exp = st.columns(2)
            with c_edad:
                edad = st.number_input("Edad (años)", min_value=14, max_value=80, value=28, step=1)
            with c_exp:
                experiencia = st.number_input(
                    "Experiencia laboral (años)", min_value=0, max_value=60, value=4, step=1
                )

            if experiencia > max(0, edad - 14):
                st.warning("La experiencia ingresada es muy alta en relación con la edad.")

    x_df = build_feature_df(
        recomendacion=recomendacion,
        estudio_fuera=estudio_fuera,
        nivel_educativo=nivel_educativo,
        genero=genero,
        edad=int(edad),
        experiencia=int(experiencia),
    )
    result = predict_income(x_df, model)

    # Comparativa por nivel educativo manteniendo constantes las demás variables
    edu_results = []
    for edu in reversed(EDUCATION_OPTIONS):
        df_edu = build_feature_df(
            recomendacion=recomendacion,
            estudio_fuera=estudio_fuera,
            nivel_educativo=edu,
            genero=genero,
            edad=int(edad),
            experiencia=int(experiencia),
        )
        edu_results.append((edu, predict_income(df_edu, model)["income"]))

    max_income = max(inc for _, inc in edu_results)
    prof_income = edu_results[0][1]

    with col_result:
        with st.container(border=True, height=252):
            st.subheader("Resultado de la estimación")

            delta_text = None
            if nivel_educativo != "Profesional o Posgrado":
                diff_pct = ((result["income"] - prof_income) / prof_income) * 100
                delta_text = f"{diff_pct:.1f}% frente a nivel Profesional"

            st.metric(
                label="Ingreso mensual promedio estimado",
                value=f"{format_cop(result['income'])} COP",
                delta=delta_text,
            )
            st.caption(
                f"Intervalo de confianza (95%): **[{format_cop_md(result['ci_lower'])} – "
                f"{format_cop_md(result['ci_upper'])}] COP**"
            )

            st.divider()

            m1, m2 = st.columns([1.4, 1])
            m1.metric("Proyección anual (12 meses)", f"{format_cop(result['income'] * 12)} COP")
            m2.metric("Logaritmo estimado ln(Ŷ)", f"{result['log_income']:.4f}")

        with st.container(border=True, height=252):
            st.markdown("**Comparativa por nivel educativo**")
            st.caption("Manteniendo constantes las demás características ingresadas.")

            for edu, inc in edu_results:
                ratio = min(1.0, max(0.0, inc / max_income))
                tag = " (tu perfil)" if edu == nivel_educativo else ""
                st.progress(ratio, text=f"**{edu}{tag}** — {format_cop_md(inc)} COP")

    # Sección siempre visible a ancho completo: cálculo paso a paso
    row = x_df.iloc[0]
    p = model.params
    income_latex = format_cop(result["income"]).replace("$", r"\$")

    def fmt_term(coef: float, val: int) -> str:
        sign = "+" if coef >= 0 else "-"
        return rf"{sign}\ {abs(coef):.4f} \cdot {val}"

    with st.container(border=True):
        st.subheader("Cálculo paso a paso de la estimación")

        st.markdown("**Paso 1 · Sustitución en la ecuación estimada**")
        st.latex(
            rf"\begin{{aligned}}"
            rf"\widehat{{\ln(Y)}} &= {p['const']:.4f}\ "
            rf"{fmt_term(float(p['q']), int(row['q']))}\ "
            rf"{fmt_term(float(p['f']), int(row['f']))}\ "
            rf"{fmt_term(float(p['x1']), int(row['x1']))} \\[4pt] "
            rf"&\quad {fmt_term(float(p['x2']), int(row['x2']))}\ "
            rf"{fmt_term(float(p['g']), int(row['g']))}\ "
            rf"{fmt_term(float(p['w']), int(row['w']))}\ "
            rf"{fmt_term(float(p['z']), int(row['z']))} \\[8pt] "
            rf"\widehat{{\ln(Y)}} &= {result['log_income']:.4f}"
            rf"\end{{aligned}}"
        )

        st.divider()

        st.markdown("**Paso 2 · Conversión a pesos colombianos**")
        st.latex(
            rf"\hat{{Y}} = e^{{\widehat{{\ln(Y)}}}} = e^{{{result['log_income']:.4f}}} "
            rf"\approx {income_latex}\text{{ COP}}"
        )


def render_model_tab(model):
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("R²", f"{model.rsquared:.3f}", f"Ajustado: {model.rsquared_adj:.3f}", delta_color="off")
        st.caption("Porcentaje de variación del salario explicado por las variables del modelo.")
    with c2:
        st.metric("Observaciones (n)", f"{int(model.nobs)}")
        st.caption("Cantidad de encuestas válidas recolectadas a la PEA urbana de Yopal en 2021.")
    with c3:
        st.metric("Prueba F", f"{model.fvalue:.2f}", "p < 0.001", delta_color="off")
        st.caption(
            "Se realizó para evaluar la significancia global del modelo y confirmar que, en conjunto, "
            "las variables explican de forma estadísticamente válida el salario."
        )
    with c4:
        st.metric("Errores estándar", "Robustos (HC3)")
        st.caption(
            "Se aplicaron para corregir la heterocedasticidad detectada (prueba de Breusch-Pagan) "
            "y asegurar pruebas de significancia e intervalos confiables."
        )

    with st.container(border=True):
        st.subheader("Ecuaciones del modelo")
        st.markdown("El modelo estima el logaritmo del ingreso mensual mediante Mínimos Cuadrados Ordinarios (MCO) con errores robustos HC3:")

        st.latex(
            r"\ln(Y) = \beta_0 + \beta_1 Q + \beta_2 F + \beta_3 X_1 + \beta_4 X_2 + \beta_5 G + \beta_6 W + \beta_7 Z + \varepsilon_t"
        )

        p = model.params
        st.latex(
            rf"\begin{{aligned}}"
            rf"\widehat{{\ln(Y)}} &= {p['const']:.4f} "
            rf"{p['q']:+.4f}\,Q "
            rf"{p['f']:+.4f}\,F "
            rf"{p['x1']:+.4f}\,X_1 \\ "
            rf"&\quad {p['x2']:+.4f}\,X_2 "
            rf"{p['g']:+.4f}\,G "
            rf"{p['w']:+.4f}\,W "
            rf"{p['z']:+.4f}\,Z"
            rf"\end{{aligned}}"
        )
        st.latex(r"\hat{Y} = e^{\widehat{\ln(Y)}}")
        st.caption("Categoría de referencia en escolaridad: Profesional o Posgrado (X₁ = 0, X₂ = 0).")

    with st.container(border=True):
        st.subheader("Resumen de variables y coeficientes")
        var_meta = [
            ("const", "β₀", "Constante (intercepto)"),
            ("q", "Q", "Canal de búsqueda (1 = Con recomendación)"),
            ("f", "F", "Estudios fuera de Casanare (1 = Sí)"),
            ("x1", "X₁", "Primaria o Bachillerato (vs. Profesional)"),
            ("x2", "X₂", "Técnico o Tecnólogo (vs. Profesional)"),
            ("g", "G", "Género (1 = Masculino, 0 = Femenino)"),
            ("w", "W", "Edad (años)"),
            ("z", "Z", "Experiencia laboral (años)"),
        ]

        lines = [
            "| Variable | Descripción | Coeficiente (β̂) | Efecto aprox. | Error Est. | p-valor |",
            "|:---:|---|---:|---:|---:|---:|",
        ]
        for key, sym, desc in var_meta:
            coef = float(model.params[key])
            se = float(model.bse[key])
            pval = float(model.pvalues[key])
            sig = "***" if pval < 0.01 else ("**" if pval < 0.05 else ("*" if pval < 0.1 else ""))
            eff = "—" if key == "const" else f"{coef * 100:+.2f}%"
            lines.append(f"| **{sym}** | {desc} | `{coef:+.4f}` | {eff} | `{se:.4f}` | `{pval:.4f}` {sig} |")

        st.markdown("\n".join(lines))
        st.caption("Significancia estadística: *** p < 0.01 · ** p < 0.05 · * p < 0.10.")


def render_findings_tab():
    st.subheader("Principales hallazgos del estudio")

    col1, col2 = st.columns(2, gap="medium")
    with col1:
        with st.container(border=True):
            st.markdown("**Nivel de escolaridad**")
            st.write(
                "Respecto a un profesional, un técnico o tecnólogo percibe en promedio un 37,2% menos "
                "(en puntos logarítmicos) y alguien con primaria o bachillerato un 51,8% menos."
            )
        with st.container(border=True):
            st.markdown("**Brecha salarial por género (+15,6%)**")
            st.write(
                "Manteniendo constantes las demás variables, el género masculino percibe en promedio "
                "un 15,6% más de ingresos respecto al femenino."
            )
        with st.container(border=True):
            st.markdown("**Edad y experiencia laboral**")
            st.write(
                "Ambas variables tienen un efecto positivo y gradual: +0,92% por año de edad "
                "y +0,81% por año de experiencia laboral."
            )

    with col2:
        with st.container(border=True):
            st.markdown("**Estudios fuera de Casanare (+24,9%)**")
            st.write(
                "Haber cursado estudios fuera del departamento se asocia con un aumento aproximado "
                "del 24,9% en el ingreso mensual promedio."
            )
        with st.container(border=True):
            st.markdown("**Empleo por recomendación (-12,6%)**")
            st.write(
                "Conseguir empleo por recomendación presenta un efecto negativo del 12,6%, lo cual puede "
                "explicarse porque los cargos de mayor remuneración suelen priorizar procesos formales."
            )

    st.info(
        "**Nota sobre vigencia de los datos:** Los datos del estudio son estáticos y fueron recolectados "
        "entre noviembre y diciembre de 2021 en el área urbana de Yopal, Casanare (n = 391). Por ello, "
        "la estimación refleja las condiciones salariales de ese periodo."
    )

    with st.container(border=True):
        st.markdown("**Código fuente y análisis econométrico**")
        st.write(
            "Puedes consultar el cuaderno completo con la limpieza de datos, pruebas de supuestos y "
            "estimación del modelo en el repositorio de GitHub."
        )
        st.link_button("Ver Notebook en GitHub", GITHUB_NOTEBOOK_URL, type="primary")


def main():
    apply_minimal_styles()
    model = load_model()

    st.title("Estimación del Ingreso Promedio · PEA Ocupada en Yopal")
    st.caption(
        "Simulador basado en un modelo econométrico de regresión múltiple (MCO con errores robustos HC3) "
        "para la Población Económicamente Activa urbana de Yopal, Casanare. Esta estimación se construyó "
        "con datos recolectados entre noviembre y diciembre de 2021; dado que el estudio es estático y no "
        "incorpora la inflación ni los cambios posteriores del mercado laboral, los valores proyectados "
        "deben interpretarse como referencia de ese periodo y pueden diferir de los salarios actuales."
    )

    tab_sim, tab_model, tab_findings = st.tabs(
        ["Simulador", "Modelo Econométrico", "Hallazgos y Proyecto"]
    )

    with tab_sim:
        render_simulator_tab(model)

    with tab_model:
        render_model_tab(model)

    with tab_findings:
        render_findings_tab()


if __name__ == "__main__":
    main()
