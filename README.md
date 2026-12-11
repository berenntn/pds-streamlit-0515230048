# Phishing Website Detection — Streamlit Classification App

**Name Surname:** `<YOUR NAME SURNAME>`  
**Student Number:** `<YOUR STUDENT NUMBER>`  
**Course:** Programming for Data Science — Term Project  
**Live App Link:** `https://<YOUR-APP-NAME>.streamlit.app`

---

## Project Description

An interactive Streamlit web application that guides the user through a complete end-to-end data science classification workflow (**Data Overview → Data Visualization → Data Pre-processing → Feature Importance & Selection → Classification Model → Make a Prediction**) to classify websites as **Phishing** or **Legitimate**.

Phishing remains one of the most widespread cybersecurity threats worldwide, targeting individuals and organizations to steal credentials and financial information. Automated classifiers based on URL structure and webpage content help web browsers, e-mail filters, banks, Security Operations Centers (SOCs), and everyday users flag malicious links before harm occurs.

- **Each row:** One website (URL + extracted webpage properties).
- **Target variable:** `label` (`Legitimate` or `Phishing`).
- **Predictive variables:** 28 features (27 numeric/binary URL & HTML attributes + 1 categorical variable, `TLD`).
- **Model & Leakage Prevention:** `RandomForestClassifier` (200 trees) wrapped inside a scikit-learn `Pipeline` with `ColumnTransformer` (`SimpleImputer` + `OneHotEncoder(min_frequency=0.01, handle_unknown="infrequent_if_exist")`). The dataset is split 80/20 (stratified, `random_state=42`) **before** any fitting so all preprocessing, feature importance calculations, and model training learn strictly from the training set.
- **Excluded leakage-prone columns:** Derived score features computed by the original dataset authors using pools of known legitimate URLs (`URLSimilarityIndex`, `TLDLegitimateProb`, `URLCharProb`, `CharContinuationRate`, `URLTitleMatchScore`, `DomainTitleMatchScore`), along with raw identifier/text fields (`FILENAME`, `URL`, `Domain`, `Title`), were intentionally excluded.

---

## Dataset

- **Name:** PhiUSIIL Phishing URL (Website) Dataset  
- **Creators:** Arvind Prasad & Shalini Chandra (2024)  
- **Source:** [UCI Machine Learning Repository (ID 967)](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset)  
- **License:** Creative Commons Attribution 4.0 International (CC BY 4.0)  
- **File in this repository:** `data/phishing_sample.csv` is an 8,000-row stratified sample of the original 235,795-row dataset, generated with `prepare_data.py` to keep the repository lightweight and the deployed app responsive while preserving the original class distribution (~57.2% Legitimate, ~42.8% Phishing).

---

## Repository Structure

| File | Description |
|---|---|
| `app.py` | Main Streamlit application (6 interactive tabs + sidebar performance summary) |
| `requirements.txt` | Python package dependencies for local execution and Streamlit Community Cloud |
| `data/phishing_sample.csv` | Stratified 8,000-row sample of the PhiUSIIL Phishing URL Dataset |
| `prepare_data.py` | Reproducible one-time script used to generate `data/phishing_sample.csv` from the full UCI CSV |
| `README.md` | Project overview, setup instructions, references, and AI Use Statement |

---

## How to Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

*(Optional — to regenerate `data/phishing_sample.csv` from scratch: download the original CSV from the UCI link above and run `python prepare_data.py PhiUSIIL_Phishing_URL_Dataset.csv`.)*

---

## References

- Prasad, A., & Chandra, S. (2024). *PhiUSIIL Phishing URL (Website)* [Dataset]. UCI Machine Learning Repository. https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset
- Prasad, A., & Chandra, S. (2024). *PhiUSIIL: A diverse security profile empowered phishing URL detection framework based on similarity index and incremental learning*. Computers & Security, 136, 103545. https://doi.org/10.1016/j.cose.2023.103545
- Streamlit Documentation: https://docs.streamlit.io (`st.tabs`, `st.sidebar`, `st.columns`, `st.form`, `st.cache_data`, `st.cache_resource`)
- scikit-learn Documentation: https://scikit-learn.org/stable/ (`Pipeline`, `ColumnTransformer`, `SimpleImputer`, `OneHotEncoder`, `RandomForestClassifier`, `chi2`, `train_test_split`)
- Seaborn & Matplotlib Documentation: https://seaborn.pydata.org/ and https://matplotlib.org/

---

## AI Use Statement

I used AI coding assistants (Claude / Gemini) as a helper during this project to draft and refine the structure of `app.py`, `prepare_data.py`, and this `README.md`, and to verify leakage-free `Pipeline` usage and Streamlit layout patterns. I reviewed and ran all code locally, verified that the train/test split happens before any fitting (imputation, one-hot encoding, `chi2`, and Random Forest training), tested all six tabs and prediction inputs in the running application, and reviewed the interpretations and explanations so that I understand every step of the workflow.
