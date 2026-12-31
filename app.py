"""Steel Property Predictor. Run with:  python -m streamlit run app.py"""
import pandas as pd
import streamlit as st

import steel_tools as tools

# Typical textbook recipes, only used as starting points
EXAMPLES = {
    "Low-carbon steel (like AISI 1020)": ("carbon steel", {"C": 0.20, "Mn": 0.45, "Si": 0.20}),
    "Medium-carbon steel (like AISI 1045)": ("carbon steel", {"C": 0.45, "Mn": 0.75, "Si": 0.20}),
    "Chromium-molybdenum steel (like AISI 4140)": ("alloy steel", {"C": 0.40, "Mn": 0.85, "Si": 0.25, "Cr": 0.95, "Mo": 0.20}),
    "Stainless steel (like AISI 304)": ("stainless", {"C": 0.05, "Mn": 1.0, "Si": 0.5, "Cr": 18.5, "Ni": 9.0}),
    "Stainless steel (like AISI 316)": ("stainless", {"C": 0.05, "Mn": 1.0, "Si": 0.5, "Cr": 17.0, "Ni": 11.5, "Mo": 2.2}),
}

st.set_page_config(page_title="Steel Property Predictor", layout="wide")


@st.cache_resource      # load once, not on every click
def load():
    return tools.load_models(), tools.load_info()


bundle, info = load()
ELEMENTS = bundle["elements"]
MAIN = ["C", "Mn", "Si", "Cr", "Ni", "Mo", "V", "Cu"]
OTHERS = [el for el in ELEMENTS if el not in MAIN and el != "Fe"]
FAMILIES = sorted(info["highest_by_family"])
CONDITIONS = ["not stated", "annealed", "aged/hardened"]

st.title("Steel Property Predictor")
st.caption("Estimates a steel's properties from its composition. A learning project: do not use it for real engineering decisions.")

predict_tab, about_tab = st.tabs(["Predict properties", "About the model"])

with predict_tab:
    chosen = st.selectbox("Start from a typical steel, then change anything you like", list(EXAMPLES))
    start_family, start = EXAMPLES[chosen]

    def element_input(column, el):
        # The key includes the example's name, so choosing another example resets the values
        return column.number_input(f"{el} (%)", 0.0, 60.0, start.get(el, 0.0), step=0.01, format="%.3f", key=f"{el}-{chosen}")

    left, right = st.columns(2)
    family = left.selectbox("Family", FAMILIES, index=FAMILIES.index(start_family), key=f"family-{chosen}")
    condition = right.selectbox("Condition", CONDITIONS, key=f"condition-{chosen}")

    composition = {}
    columns = st.columns(4)
    for i, el in enumerate(MAIN):
        composition[el] = element_input(columns[i % 4], el)
    with st.expander("Other elements"):
        columns = st.columns(6)
        for i, el in enumerate(OTHERS):
            composition[el] = element_input(columns[i % 6], el)

    try:
        alloy = tools.make_alloy(composition, family, condition, ELEMENTS)
    except ValueError as error:
        st.error(str(error))
    else:
        st.write(f"Iron makes up the rest: **{alloy.loc[0, 'Fe']:.2f}%**")
        for message in tools.get_warnings(alloy, info):
            st.warning(message)

        result = tools.predict(alloy, bundle, info)
        for column, row in zip(st.columns(4), result.itertuples()):
            decimals = 1 if "Elongation" in row.property else 0
            column.metric(row.property, f"{row.prediction:.{decimals}f}")
            column.write(f"± {row.plus_minus:.{decimals}f}, **{row.confidence}** confidence")
        st.caption("About 8 in 10 ordinary alloys fall within the ± range.")
        if (result["confidence"] == "low").any():
            st.info("Low confidence: the real value can be well outside the ± range, especially for very strong steels.")

with about_tab:
    st.subheader("Average error on 261 test alloys")
    st.dataframe(pd.DataFrame([
        {"Property": label, "Model": info["test_scores"][t]["model"], "Guessing the mean": info["test_scores"][t]["guess"]}
        for t, label in tools.TARGETS.items()
    ]), hide_index=True)
    st.markdown("""
- **These scores are a little flattering.** For a truly new steel, expect an average strength error of about 60 MPa.
- **It fails on ultra-high-strength steels.** On 312 steels from another dataset it predicted about half the real strength.
- **Heat treatment is mostly unknown** in the data, and it can double a steel's strength.
- **Model:** extra trees (200 trees), trained on 1,047 alloys, one model per property.
""")
