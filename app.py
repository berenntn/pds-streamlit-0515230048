"""
Phishing URL Detection - Streamlit Term Project (Programming for Data Science)

Workflow: Data Overview -> Visualization -> Pre-processing -> Feature Importance
          -> Classification Model -> Make a Prediction

Model: RandomForestClassifier inside a scikit-learn Pipeline (leakage-free:
all imputation and encoding steps are fitted on the training set only).
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import chi2
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder

st.set_page_config(
    page_title="Phishing URL Classifier",
    page_icon="🎣",
    layout="wide",
)

DATA_PATH = "data/phishing_sample.csv"  # Relative path for Streamlit Cloud deployment
TARGET = "label"
CAT_COLS_ALL = ["TLD"]                  # Categorical predictive variables
RANDOM_STATE = 42
TEST_SIZE = 0.2

DESCRIPTIONS = {
    "URLLength": "Total number of characters in the URL",
    "DomainLength": "Number of characters in the domain name",
    "IsDomainIP": "Whether the domain is a raw IP address (1 = Yes, 0 = No)",
    "TLD": "Top-level domain (e.g., com, org, net, tk) — categorical",
    "TLDLength": "Character length of the top-level domain",
    "NoOfSubDomain": "Number of subdomains in the URL",
    "HasObfuscation": "Whether the URL uses character obfuscation/encoding (1 = Yes)",
    "LetterRatioInURL": "Proportion of alphabetic letters in the URL",
    "DegitRatioInURL": "Proportion of numeric digits in the URL",
    "SpacialCharRatioInURL": "Proportion of special characters in the URL",
    "IsHTTPS": "Whether the site uses HTTPS (1 = Yes, 0 = No)",
    "LineOfCode": "Total number of HTML lines in the webpage source",
    "HasTitle": "Whether the webpage includes a <title> tag (1 = Yes)",
    "HasFavicon": "Whether the webpage has a favicon (1 = Yes)",
    "HasDescription": "Whether the webpage has a meta description (1 = Yes)",
    "HasSocialNet": "Whether the webpage links to social media accounts (1 = Yes)",
    "HasSubmitButton": "Whether the webpage contains a form submit button (1 = Yes)",
    "HasPasswordField": "Whether the webpage contains a password input field (1 = Yes)",
    "HasCopyrightInfo": "Whether the webpage displays copyright information (1 = Yes)",
    "NoOfImage": "Number of images embedded in the webpage",
    "NoOfJS": "Number of JavaScript files referenced by the webpage",
    "NoOfCSS": "Number of CSS stylesheets referenced by the webpage",
    "NoOfExternalRef": "Number of hyperlinks pointing to external domains",
    "NoOfSelfRef": "Number of hyperlinks pointing to the same domain",
    "Robots": "Whether a robots.txt directive is present (1 = Yes)",
    "IsResponsive": "Whether the webpage layout is mobile-responsive (1 = Yes)",
    "NoOfiFrame": "Number of embedded <iframe> elements",
    "NoOfPopup": "Number of popup windows triggered by the webpage",
}


# ----------------------------------------------------------------------------
# Data loading, splitting, and leakage-free modelling functions
# ----------------------------------------------------------------------------
@st.cache_data
def load_data() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


def column_groups(df: pd.DataFrame):
    cat_cols = [c for c in CAT_COLS_ALL if c in df.columns]
    num_cols = [c for c in df.columns if c not in cat_cols + [TARGET]]
    return num_cols, cat_cols


@st.cache_data
def get_split():
    """Train/test split performed BEFORE any fitting to prevent data leakage."""
    df = load_data()
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    return train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )


def build_pipeline(num_cols, cat_cols) -> Pipeline:
    """Imputation + one-hot encoding + Random Forest in a single Pipeline."""
    transformers = []
    if num_cols:
        transformers.append(("num", SimpleImputer(strategy="median"), num_cols))
    if cat_cols:
        cat_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            # Rare TLDs (<1% frequency in the training set) are grouped into
            # an 'infrequent' bucket; unseen TLDs at prediction time map there safely.
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    min_frequency=0.01,
                    sparse_output=False,
                ),
            ),
        ])
        transformers.append(("cat", cat_pipe, cat_cols))

    return Pipeline([
        ("prep", ColumnTransformer(transformers)),
        (
            "clf",
            RandomForestClassifier(
                n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1
            ),
        ),
    ])


@st.cache_resource
def train_model():
    X_train, X_test, y_train, y_test = get_split()
    num_cols, cat_cols = column_groups(load_data())
    pipe = build_pipeline(num_cols, cat_cols)
    pipe.fit(X_train, y_train)  # All transformers and the model learn from X_train only
    y_pred = pipe.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    return pipe, acc, y_pred


@st.cache_resource
def train_topk(features: tuple) -> float:
    """Train the same leakage-free Pipeline on the top-k features and return test accuracy."""
    X_train, X_test, y_train, y_test = get_split()
    cats = [c for c in features if c in CAT_COLS_ALL]
    nums = [c for c in features if c not in CAT_COLS_ALL]
    pipe = build_pipeline(nums, cats)
    pipe.fit(X_train[list(features)], y_train)
    return accuracy_score(y_test, pipe.predict(X_test[list(features)]))


def rf_importances(pipe: Pipeline, cat_cols) -> pd.Series:
    """Aggregate Random Forest feature importances back to original column names."""
    names = pipe.named_steps["prep"].get_feature_names_out()
    imps = pipe.named_steps["clf"].feature_importances_
    agg = {}
    for name, val in zip(names, imps):
        col_name = name.split("__", 1)[1]
        for c in cat_cols:
            if col_name.startswith(c + "_"):
                col_name = c
                break
        agg[col_name] = agg.get(col_name, 0.0) + val
    return pd.Series(agg).sort_values(ascending=False)


def is_binary(s: pd.Series) -> bool:
    return set(s.dropna().unique()) <= {0, 1}


def pick(options, preferred) -> int:
    return options.index(preferred) if preferred in options else 0


# ----------------------------------------------------------------------------
# Load dataset and trained model
# ----------------------------------------------------------------------------
try:
    df = load_data()
except FileNotFoundError:
    st.error(
        f"Dataset file '{DATA_PATH}' not found. "
        "Please run `prepare_data.py` first (see README.md for instructions)."
    )
    st.stop()

num_cols, cat_cols = column_groups(df)
X_train, X_test, y_train, y_test = get_split()
pipe, acc, y_pred = train_model()
err = 1.0 - acc
classes = list(pipe.classes_)

# Sidebar: keep model performance visible across all tabs
with st.sidebar:
    st.header("📊 Model Performance")
    st.metric("Test Accuracy", f"{acc:.2%}")
    st.metric("Test Error Rate (1 - acc)", f"{err:.2%}")
    st.caption(
        f"**Model:** Random Forest (200 trees)\n\n"
        f"**Train set:** {len(X_train):,} rows ({int((1 - TEST_SIZE) * 100)}%)\n\n"
        f"**Test set:** {len(X_test):,} rows ({int(TEST_SIZE * 100)}%)"
    )
    st.divider()
    st.caption("Programming for Data Science — Term Project")

st.title("🎣 Phishing Website Detection")
st.caption("End-to-end classification workflow on URL and webpage content features")

tabs = st.tabs([
    "1 · Data Overview",
    "2 · Data Visualization",
    "3 · Pre-processing",
    "4 · Feature Importance",
    "5 · Classification Model",
    "6 · Make a Prediction",
])


# ----------------------------------------------------------------------------
# TAB 1 - Data Overview
# ----------------------------------------------------------------------------
with tabs[0]:
    st.header("Dataset & Problem Definition")
    c1, c2 = st.columns([3, 1])
    with c1:
        st.markdown(
            """
**Dataset:** PhiUSIIL Phishing URL Dataset — Prasad, A. & Chandra, S. (2024),
[UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset)
(License: CC BY 4.0).

**Problem:** Predict whether a website is **Phishing** or **Legitimate** using measurable
properties of its URL structure (length, character ratios, HTTPS, TLD) and webpage source
code (HTML size, scripts, stylesheets, links, forms, metadata).

**Why it matters today:** Phishing remains one of the most frequent and damaging
cybersecurity threats worldwide, targeting individuals and organizations to steal login
credentials and financial data. Automated website classifiers directly benefit web
browsers, e-mail security filters, banks, Security Operations Centers (SOCs), and everyday
internet users by flagging malicious pages before credentials are entered.

- **Each row** represents one website (URL + extracted webpage properties).
- **Target variable:** `label` (`Legitimate` or `Phishing`).
- **Predictive variables:** 28 features (27 numeric + 1 categorical: `TLD`).
            """
        )
        st.info(
            "**Sampling & Leakage Prevention Note:** The original UCI dataset contains "
            "235,795 websites. To keep this web app responsive and lightweight for GitHub "
            "deployment, we use a stratified 8,000-row sample (`data/phishing_sample.csv`) "
            "that preserves the exact class balance. Derived score columns computed by the "
            "dataset authors against pools of known URLs (`URLSimilarityIndex`, "
            "`TLDLegitimateProb`, `URLCharProb`, `CharContinuationRate`, "
            "`URLTitleMatchScore`, `DomainTitleMatchScore`) were intentionally excluded "
            "because they partially encode target information."
        )
    with c2:
        st.metric("Rows", f"{df.shape[0]:,}")
        st.metric("Total Columns", df.shape[1])
        st.metric("Predictive Features", df.shape[1] - 1)
        st.metric("Target Classes", df[TARGET].nunique())

    st.subheader("Data Preview (first 20 rows)")
    st.dataframe(df.head(20), width="stretch")

    c3, c4 = st.columns(2)
    with c3:
        st.markdown("**Data Types (`dtypes`)**")
        dtype_df = df.dtypes.astype(str).rename("dtype").to_frame()
        st.dataframe(dtype_df, height=320, width="stretch")
    with c4:
        st.markdown("**Target and Predictive Variables**")
        var_table = pd.DataFrame({
            "Variable": df.columns,
            "Role": ["TARGET" if c == TARGET else "Predictor" for c in df.columns],
            "Type": [
                "Categorical (target)" if c == TARGET
                else ("Categorical" if c in cat_cols else ("Binary (0/1)" if is_binary(df[c]) else "Numeric"))
                for c in df.columns
            ],
            "Description": [
                DESCRIPTIONS.get(c, "Website class: Legitimate or Phishing" if c == TARGET else "-")
                for c in df.columns
            ],
        })
        st.dataframe(var_table, height=320, hide_index=True, width="stretch")

    st.subheader("Summary Statistics (`describe()`)")
    st.dataframe(df.describe().T.round(3), width="stretch")

    st.subheader("Target Class Distribution")
    counts = df[TARGET].value_counts()
    pcts = (counts / len(df) * 100).round(2)
    c5, c6 = st.columns([1, 2])
    with c5:
        dist_df = pd.DataFrame({"Count": counts, "Share (%)": pcts})
        st.dataframe(dist_df, width="stretch")
        st.write(
            f"The dataset is reasonably balanced (**{pcts.iloc[0]:.1f}% {counts.index[0]}** "
            f"vs. **{pcts.iloc[1]:.1f}% {counts.index[1]}**), so overall accuracy is a "
            "meaningful evaluation metric alongside per-class precision and recall."
        )
    with c6:
        fig, ax = plt.subplots(figsize=(5.5, 3.2))
        sns.countplot(data=df, x=TARGET, order=counts.index, hue=TARGET, legend=False, ax=ax)
        ax.set_title("Class Distribution of Target Variable (label)")
        ax.set_xlabel("Website Class")
        ax.set_ylabel("Number of Websites")
        for p in ax.patches:
            ax.annotate(
                f"{int(p.get_height()):,}",
                (p.get_x() + p.get_width() / 2.0, p.get_height()),
                ha="center",
                va="bottom",
                fontsize=9,
            )
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)


# ----------------------------------------------------------------------------
# TAB 2 - Data Visualization
# ----------------------------------------------------------------------------
def class_medians(col: str) -> pd.Series:
    return df.groupby(TARGET)[col].median()


with tabs[1]:
    st.header("Exploratory Data Visualization")
    st.write(
        "Explore how continuous and count features differ between **Legitimate** and "
        "**Phishing** websites. You can switch variables with the dropdowns below; "
        "the explanation beside each plot updates automatically."
    )
    cont_cols = [c for c in num_cols if not is_binary(df[c])]

    # ---- 1) Scatter plot ----
    st.subheader("1) Scatter Plot (Two Numeric Features Coloured by Class)")
    cl, cr = st.columns([3, 2])
    with cl:
        sc1, sc2 = st.columns(2)
        sx = sc1.selectbox("X-axis variable", cont_cols, index=pick(cont_cols, "URLLength"), key="sx")
        sy = sc2.selectbox("Y-axis variable", cont_cols, index=pick(cont_cols, "NoOfExternalRef"), key="sy")
        logsc = st.checkbox("Use log(1 + x) scale on both axes (recommended for skewed counts)", value=True, key="logsc")

        samp = df.sample(min(2000, len(df)), random_state=RANDOM_STATE)
        px = np.log1p(samp[sx].clip(lower=0)) if logsc else samp[sx]
        py = np.log1p(samp[sy].clip(lower=0)) if logsc else samp[sy]

        fig, ax = plt.subplots(figsize=(6.2, 4.3))
        sns.scatterplot(x=px, y=py, hue=samp[TARGET], alpha=0.55, s=20, ax=ax)
        ax.set_xlabel(f"log(1 + {sx})" if logsc else sx)
        ax.set_ylabel(f"log(1 + {sy})" if logsc else sy)
        ax.set_title(f"{sx} vs. {sy} by Website Class (n = {len(samp):,} sample)")
        ax.legend(title="Class")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    with cr:
        st.markdown("**Interpretation**")
        mx, my = class_medians(sx), class_medians(sy)
        mx_str = ", ".join(f"{k}: **{v:.2f}**" for k, v in mx.items())
        my_str = ", ".join(f"{k}: **{v:.2f}**" for k, v in my.items())
        st.write(
            f"This scatter plot compares `{sx}` and `{sy}` across a 2,000-website sample, "
            f"coloured by class. The class medians for `{sx}` are {mx_str}, while for `{sy}` "
            f"they are {my_str}. Where the two colours form distinct clusters, these two "
            "features help separate legitimate pages from phishing pages; however, the "
            "overlapping region shows that no single pair of variables is sufficient on its "
            "own, motivating a multi-feature classifier like Random Forest."
        )

    st.divider()

    # ---- 2) Histogram ----
    st.subheader("2) Histogram (Feature Distribution by Class)")
    cl, cr = st.columns([3, 2])
    with cl:
        hc = st.selectbox("Select numeric variable", cont_cols, index=pick(cont_cols, "LineOfCode"), key="hc")
        loghist = st.checkbox("Apply log(1 + x) transform", value=True, key="loghist")
        hx = np.log1p(df[hc].clip(lower=0)) if loghist else df[hc]

        fig, ax = plt.subplots(figsize=(6.2, 4.0))
        sns.histplot(
            x=hx,
            hue=df[TARGET],
            bins=40,
            element="step",
            stat="density",
            common_norm=False,
            ax=ax,
        )
        ax.set_xlabel(f"log(1 + {hc})" if loghist else hc)
        ax.set_ylabel("Density")
        ax.set_title(f"Distribution of {hc} by Class")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    with cr:
        st.markdown("**Interpretation**")
        skew = df[hc].skew()
        med_h = class_medians(hc)
        med_str = ", ".join(f"{k}: **{v:.2f}**" for k, v in med_h.items())
        skew_desc = (
            f"Its skewness is **{skew:.2f}**, indicating a strong right-skewed tail with a "
            "few very large values (which is why `log(1 + x)` makes the shape much easier to read)."
            if skew > 1
            else f"Its skewness is **{skew:.2f}**, indicating a relatively moderate distribution."
        )
        st.write(
            f"This normalized density histogram shows how `{hc}` is distributed within each "
            f"class (medians — {med_str}). {skew_desc} The clearer the horizontal separation "
            "between the two density curves, the stronger the predictive signal of this "
            "variable for distinguishing phishing sites from legitimate ones."
        )

    st.divider()

    # ---- 3) Box plot ----
    st.subheader("3) Box Plot (Comparing Classes & Outliers)")
    cl, cr = st.columns([3, 2])
    with cl:
        bc = st.selectbox("Select numeric variable", cont_cols, index=pick(cont_cols, "NoOfJS"), key="bc")
        logbox = st.checkbox("Use log(1 + y) axis", value=True, key="logbox")
        by = np.log1p(df[bc].clip(lower=0)) if logbox else df[bc]

        fig, ax = plt.subplots(figsize=(6.2, 4.0))
        sns.boxplot(x=df[TARGET], y=by, hue=df[TARGET], legend=False, ax=ax)
        ax.set_xlabel("Website Class")
        ax.set_ylabel(f"log(1 + {bc})" if logbox else bc)
        ax.set_title(f"{bc} Across Website Classes")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    with cr:
        st.markdown("**Interpretation**")
        med_b = class_medians(bc)
        q = df.groupby(TARGET)[bc].quantile([0.25, 0.50, 0.75]).unstack()
        q.columns = ["Q1 (25%)", "Median (50%)", "Q3 (75%)"]
        med_b_str = ", ".join(f"{k}: **{v:.2f}**" for k, v in med_b.items())
        st.write(
            f"This box plot compares the median and interquartile range (IQR: Q1–Q3) of "
            f"`{bc}` across classes (medians — {med_b_str}). Little overlap between the two "
            "boxes indicates strong discriminative power (for instance, legitimate sites "
            "typically include far more webpage assets such as JS/CSS files and links than "
            "quickly built phishing pages). Points beyond the whiskers are extreme web pages; "
            "these are genuine web-scale outliers rather than data errors, and tree-based "
            "models like Random Forest handle them naturally."
        )
        st.dataframe(q.round(2), width="stretch")


# ----------------------------------------------------------------------------
# TAB 3 - Data Pre-processing
# ----------------------------------------------------------------------------
with tabs[2]:
    st.header("Data Pre-processing & Scale Check")
    st.warning(
        "**Data Leakage Prevention:** In this tab, techniques are demonstrated on the dataset "
        "to explore and explain what the data requires. For actual model training (Tab 5) and "
        "user predictions (Tab 6), every data-dependent step (`SimpleImputer`, `OneHotEncoder`) "
        "is wrapped inside a scikit-learn `Pipeline` and fitted **exclusively on the training set**."
    )

    # ---- 3.1 Missing Values ----
    st.subheader("3.1 Missing Value Detection & Imputation Strategy")
    miss = df.isnull().sum()
    total_miss = int(miss.sum())
    c1, c2 = st.columns([1, 2])
    with c1:
        st.metric("Total Missing Values", total_miss)
    with c2:
        if total_miss == 0:
            st.success(
                "The dataset contains **0 missing values** across all 8,000 rows and 29 columns, "
                "so imputation does not alter the current dataset. Nevertheless, we include "
                "`SimpleImputer` inside the modelling Pipeline (median for numeric columns, "
                "most frequent category for `TLD`) as a defensive safeguard for unseen data."
            )
        else:
            st.dataframe(miss[miss > 0].rename("Missing Count").to_frame())
            st.write("Missing values are imputed inside the Pipeline using training-set statistics.")

    st.divider()

    # ---- 3.2 Correlation Analysis ----
    st.subheader("3.2 Correlation Analysis & Heatmap (Numeric Predictors)")
    corr = df[num_cols].corr()
    cl, cr = st.columns([3, 2])
    with cl:
        fig, ax = plt.subplots(figsize=(9, 7))
        sns.heatmap(
            corr,
            cmap="coolwarm",
            center=0,
            vmin=-1,
            vmax=1,
            square=True,
            cbar_kws={"shrink": 0.8},
            ax=ax,
        )
        ax.set_title("Correlation Matrix of Numeric Predictors")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    with cr:
        upper = (
            corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
            .stack()
            .reset_index()
        )
        upper.columns = ["Feature 1", "Feature 2", "Pearson r"]
        strong = upper[upper["Pearson r"].abs() >= 0.7].sort_values(
            "Pearson r", key=abs, ascending=False
        )
        st.markdown("**Strongly Correlated Pairs (|r| ≥ 0.70)**")
        if len(strong) > 0:
            st.dataframe(strong.round(3), hide_index=True, width="stretch")
        else:
            st.info("No numeric feature pair exceeds |r| ≥ 0.70.")
        st.write(
            "Strongly correlated pairs carry overlapping information (for example, "
            "`URLLength` and `DomainLength`, or character ratios that trade off against one "
            "another). Because Random Forest splits on one feature at a time and is robust to "
            "multicollinearity, we retain these predictors in the full model, while keeping "
            "their redundancy in mind when interpreting feature importance in Tab 4."
        )

    st.divider()

    # ---- 3.3 Scale Check & Normalization Decision ----
    st.subheader("3.3 Scale Check & Normalization Decision")
    cont_cols_pp = [c for c in num_cols if not is_binary(df[c])]
    rng = df[cont_cols_pp].describe().T[["min", "mean", "std", "max"]]

    cl, cr = st.columns([3, 2])
    with cl:
        fig, ax = plt.subplots(figsize=(7, 5.5))
        sns.boxplot(data=df[cont_cols_pp], orient="h", ax=ax, fliersize=1.5)
        ax.set_xscale("symlog")
        ax.set_title("Value Ranges of Continuous / Count Predictors (symlog scale)")
        ax.set_xlabel("Value (symmetric log scale)")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    with cr:
        st.markdown("**Summary of Feature Scales**")
        st.dataframe(rng.round(3), height=390, width="stretch")

    st.info(
        "**Scale Check Decision:** Feature ranges differ by several orders of magnitude — "
        "ratio features lie strictly in `[0, 1]`, while counts like `LineOfCode`, `NoOfImage`, "
        "and `NoOfExternalRef` reach thousands. If we used a distance-based algorithm like "
        "**k-Nearest Neighbors (kNN)**, scaling (e.g., `StandardScaler` or `MinMaxScaler` "
        "fitted on the training set) would be mandatory so large-scale counts do not dominate "
        "Euclidean distances. However, in Tab 5 we use **Random Forest**, whose decision-tree "
        "splits compare single-feature thresholds and are invariant to monotonic rescaling. "
        "Therefore, **normalization is NOT needed** in our Random Forest Pipeline."
    )

    st.markdown("**Before vs. After Min-Max Scaling `[0, 1]` (demonstration on 3 features with different scales)**")
    demo_cols = [c for c in ["URLLength", "LineOfCode", "LetterRatioInURL"] if c in cont_cols_pp]
    if len(demo_cols) < 3:
        demo_cols = cont_cols_pp[:3]
    scaled_demo = pd.DataFrame(
        MinMaxScaler().fit_transform(df[demo_cols]), columns=demo_cols
    )
    cl, cr = st.columns(2)
    with cl:
        st.markdown("*Before (Raw Values)*")
        st.dataframe(
            df[demo_cols].describe().loc[["min", "mean", "std", "max"]].round(3),
            width="stretch",
        )
    with cr:
        st.markdown("*After Min-Max Scaling to [0, 1] (Illustration Only)*")
        st.dataframe(
            scaled_demo.describe().loc[["min", "mean", "std", "max"]].round(3),
            width="stretch",
        )

    st.divider()

    # ---- 3.4 Categorical Encoding ----
    if cat_cols:
        st.subheader("3.4 Categorical Encoding — One-Hot Encoding for `TLD`")
        top_tlds = df["TLD"].value_counts()
        st.write(
            f"The categorical predictor `TLD` has **{df['TLD'].nunique()}** unique values "
            f"(top 5: {', '.join(f'`{t}`' for t in top_tlds.index[:5])}). Because "
            "`RandomForestClassifier` in scikit-learn requires numeric inputs, `TLD` must be "
            "encoded. We apply **One-Hot Encoding** rather than ordinal integer encoding "
            "because top-level domains have no natural numeric order."
        )
        keep = top_tlds.index[:5]
        before_enc = df[["TLD"]].head(8)
        after_enc = (
            pd.get_dummies(df["TLD"].where(df["TLD"].isin(keep), "infrequent_other"))
            .head(8)
            .astype(int)
        )
        cl, cr = st.columns(2)
        with cl:
            st.markdown("*Before (Raw `TLD` String)*")
            st.dataframe(before_enc, width="stretch")
        with cr:
            st.markdown("*After (One-Hot Encoded: Top 5 TLDs + Infrequent Group)*")
            st.dataframe(after_enc, width="stretch")
        st.write(
            "**Leakage-Free Pipeline Setup:** Inside Tab 5's Pipeline, `OneHotEncoder("
            "handle_unknown='infrequent_if_exist', min_frequency=0.01)` is fitted **only on "
            "the training set**. TLDs appearing in fewer than 1% of training websites are "
            "merged into one infrequent bucket to avoid sparse high-dimensionality, and any "
            "unseen TLD in the test set or Tab 6 user input is safely routed to that bucket."
        )


# ----------------------------------------------------------------------------
# TAB 4 - Feature Importance & Selection (Training Set Only)
# ----------------------------------------------------------------------------
with tabs[3]:
    st.header("Feature Importance & Selection")
    st.caption(
        "All importance scores and statistical tests below are computed **strictly on the "
        "training set** (`X_train`, `y_train`) to avoid data leakage from the test set."
    )

    # 1) Random Forest feature importance (from model fitted on X_train only)
    rf_imp = rf_importances(pipe, cat_cols)

    # 2) Chi-squared test on numeric predictors (fitted on X_train only)
    chi_prep = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", MinMaxScaler()),
    ])
    X_train_num_scaled = chi_prep.fit_transform(X_train[num_cols])
    chi_scores, chi_p = chi2(X_train_num_scaled, y_train)
    chi_df = (
        pd.DataFrame({
            "Feature": num_cols,
            "Chi2 Score": chi_scores,
            "p-value": chi_p,
        })
        .sort_values("Chi2 Score", ascending=False)
        .reset_index(drop=True)
    )

    st.markdown(
        "**Why these two techniques?** We combine **Random Forest Feature Importance** "
        "(which works naturally across all 28 features including encoded `TLD` and captures "
        "non-linear feature interactions) with the **Chi-Squared (`chi2`) test** (a univariate "
        "statistical test applied to the 27 numeric predictors scaled to non-negative `[0, 1]` "
        "on `X_train`) so we can cross-check whether both methods agree on the most informative signals."
    )

    cl, cr = st.columns(2)
    with cl:
        st.subheader("1) Random Forest Feature Importance")
        rf_table = (
            rf_imp.rename("Importance")
            .to_frame()
            .reset_index()
            .rename(columns={"index": "Feature"})
        )
        st.dataframe(rf_table.round(4), hide_index=True, height=300, width="stretch")

        top_rf = rf_imp.head(15)[::-1]
        fig, ax = plt.subplots(figsize=(6, 4.8))
        ax.barh(top_rf.index, top_rf.values, color="#2b6cb0")
        ax.set_title("Top 15 Features — Random Forest Importance")
        ax.set_xlabel("Mean Decrease in Impurity (Importance)")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with cr:
        st.subheader("2) Chi-Squared (`chi2`) Test (Numeric Features)")
        st.dataframe(
            chi_df.style.format({"Chi2 Score": "{:.2f}", "p-value": "{:.2e}"}),
            hide_index=True,
            height=300,
            width="stretch",
        )

        top_c = chi_df.head(15).iloc[::-1]
        fig, ax = plt.subplots(figsize=(6, 4.8))
        ax.barh(top_c["Feature"], top_c["Chi2 Score"], color="#2f855a")
        ax.set_title("Top 15 Numeric Features — Chi-Squared Score")
        ax.set_xlabel("Chi² Statistic (training set)")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    st.subheader("Rank Comparison: Random Forest vs. Chi-Squared")
    rf_ranks = rf_imp.rank(ascending=False).astype(int).rename("RF Rank")
    chi_ranks = (
        chi_df.set_index("Feature")["Chi2 Score"]
        .rank(ascending=False)
        .astype("Int64")
        .rename("Chi² Rank (numeric only)")
    )
    comp = (
        pd.DataFrame(rf_ranks)
        .join(chi_ranks, how="left")
        .sort_values("RF Rank")
        .reset_index()
        .rename(columns={"index": "Feature"})
    )
    st.dataframe(comp, hide_index=True, height=300, width="stretch")

    best3_rf = ", ".join(f"`{c}`" for c in rf_imp.index[:3])
    worst3_rf = ", ".join(f"`{c}`" for c in rf_imp.index[-3:])
    best3_chi = ", ".join(f"`{c}`" for c in chi_df["Feature"].iloc[:3])
    st.markdown(
        f"""
**Interpretation:**
- **Most important features (Random Forest):** {best3_rf}; **least important:** {worst3_rf}.
- **Top features by Chi² test:** {best3_chi} (categorical `TLD` is evaluated by Random Forest
  only, since `chi2` was run on the numeric predictors).
- **Domain sense & link to Tab 2:** Webpage richness and trust indicators (such as `LineOfCode`,
  `NoOfExternalRef`, `NoOfSelfRef`, `NoOfJS`, `NoOfImage`, `HasSocialNet`, `HasCopyrightInfo`,
  and `IsHTTPS`) consistently rank near the top. This matches our Tab 2 distributions and box
  plots: legitimate sites are typically full-featured web applications with substantial HTML,
  scripts, stylesheets, and links, whereas phishing pages are often lightweight clones hosted
  briefly with minimal page structure.
- **Why rankings differ slightly:** `chi2` evaluates each numeric feature independently
  (univariate) and tends to favour binary indicators with strong marginal differences, while
  Random Forest evaluates features jointly and captures non-linear thresholds and interactions.
        """
    )

    st.divider()

    st.subheader("Optional Experiment: Feature Selection (Top-k RF Features vs. Full Set)")
    k = st.slider(
        "Number of top features (k) selected from training-set RF importance",
        min_value=3,
        max_value=len(rf_imp),
        value=min(10, len(rf_imp)),
    )
    selected_feats = tuple(rf_imp.index[:k])
    acc_k = train_topk(selected_feats)

    m1, m2, m3 = st.columns(3)
    m1.metric("Full Model Accuracy (all 28 features)", f"{acc:.2%}")
    m2.metric(f"Top-{k} Features Accuracy", f"{acc_k:.2%}", f"{(acc_k - acc):+.2%}")
    m3.metric("Features Used", f"{k} / {len(rf_imp)}")
    st.caption(
        f"Selected top-{k} features: " + ", ".join(f"`{f}`" for f in selected_feats) + ". "
        "Feature ranking was learned strictly from the training set; the test set was only "
        "used to measure final accuracy."
    )


# ----------------------------------------------------------------------------
# TAB 5 - Classification Model
# ----------------------------------------------------------------------------
with tabs[4]:
    st.header("Classification Model: Random Forest")

    col_main, col_perf = st.columns([3, 1])
    with col_main:
        st.markdown(
            f"""
**Algorithm Choice — Why Random Forest?**
- **Mixed feature types:** Our dataset combines 27 numeric/binary predictors with a categorical
  feature (`TLD`). Random Forest works cleanly with one-hot encoded categories inside a
  `ColumnTransformer`.
- **No scaling needed:** As shown in Tab 3's scale check, our features span vastly different
  ranges (`[0, 1]` ratios vs. counts in the thousands) and contain heavy right-skewed tails.
  Tree splits depend only on rank order, making Random Forest naturally robust to scale
  differences and extreme web-page outliers.
- **Non-linear interactions:** Detecting phishing often depends on combinations of signals
  (e.g., short/lightweight HTML combined with a password field or missing HTTPS), which an
  ensemble of 200 decision trees captures well.

**Leakage-Free Training Pipeline:**
1. Split the 8,000-row dataset **first** into **{int((1 - TEST_SIZE) * 100)}% training
   ({len(X_train):,} rows)** and **{int(TEST_SIZE * 100)}% test ({len(X_test):,} rows)**
   using `random_state={RANDOM_STATE}` and `stratify=y`.
2. Fit a single scikit-learn `Pipeline` on `X_train` only:
   `SimpleImputer` → `OneHotEncoder(min_frequency=0.01, handle_unknown="infrequent_if_exist")`
   → `RandomForestClassifier(n_estimators=200, random_state={RANDOM_STATE})`.
3. Evaluate unchanged on `X_test` (and reuse the exact same fitted `Pipeline` in Tab 6).
            """
        )
    with col_perf:
        st.markdown("**Test Set Performance**")
        st.metric("Accuracy", f"{acc:.2%}")
        st.metric("Error Rate (1 - acc)", f"{err:.2%}")
        st.metric("Correct Predictions", f"{int((y_pred == y_test).sum()):,} / {len(y_test):,}")

    st.divider()

    cl, cr = st.columns(2)
    with cl:
        st.subheader("Confusion Matrix (Test Set)")
        cm = confusion_matrix(y_test, y_pred, labels=classes)
        fig, ax = plt.subplots(figsize=(4.8, 3.8))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=classes,
            yticklabels=classes,
            ax=ax,
        )
        ax.set_xlabel("Predicted Class")
        ax.set_ylabel("Actual Class")
        ax.set_title("Confusion Matrix on Unseen Test Set")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    with cr:
        st.subheader("Per-Class Metrics (Test Set)")
        rep = pd.DataFrame(classification_report(y_test, y_pred, output_dict=True)).T
        st.dataframe(rep.round(4), width="stretch")
        st.info(
            "**Security perspective:** In phishing detection, the most costly error is a "
            "**False Negative** — classifying an actual `Phishing` website as `Legitimate`, "
            "which exposes the user to credential theft. Inspect the `Phishing` recall and "
            "the corresponding cell in the confusion matrix to monitor missed attacks."
        )
    if acc > 0.99:
        st.warning(
            "**Why is the accuracy above 99%? (Leakage Check):** A very high accuracy is often "
            "a red flag for data leakage, so we audited the workflow carefully: (1) train/test "
            "splitting happens before any fitting, (2) imputation and one-hot encoding live inside "
            "a scikit-learn `Pipeline` fitted on `X_train` only, and (3) the dataset authors' "
            "derived similarity/probability columns (`URLSimilarityIndex`, `TLDLegitimateProb`, "
            "`URLCharProb`, `CharContinuationRate`, `URLTitleMatchScore`, `DomainTitleMatchScore`) "
            "were excluded before modelling. Even using only raw URL and HTML structure counts, "
            "PhiUSIIL websites are genuinely well-separated because established legitimate sites "
            "tend to have rich HTML, JavaScript, CSS, and external/internal link profiles compared "
            "to lightweight phishing clones."
        )


# ----------------------------------------------------------------------------
# TAB 6 - Make a Prediction
# ----------------------------------------------------------------------------
with tabs[5]:
    st.header("Make a Prediction for a Website")
    st.write(
        "Enter the URL and webpage characteristics below and click **Predict**. "
        "Your input is passed through the exact same fitted scikit-learn `Pipeline` "
        "(imputation + TLD encoding + Random Forest) used during evaluation."
    )

    # Build quick-fill presets so users/graders can test realistic Legitimate & Phishing cases
    sample_legit = X_test.loc[y_test == "Legitimate"].iloc[0]
    sample_phish = X_test.loc[y_test == "Phishing"].iloc[0]
    medians = {
        col: (X_train[col].mode().iloc[0] if col in cat_cols else X_train[col].median())
        for col in X_train.columns
    }

    preset_choice = st.selectbox(
        "Quick-fill starting values (you can still edit every field below):",
        [
            "Training-set medians (default)",
            "Example Legitimate website (from test set)",
            "Example Phishing website (from test set)",
        ],
        key="preset_choice",
    )

    if preset_choice.startswith("Example Legitimate"):
        defaults = sample_legit.to_dict()
        preset_tag = "legit"
    elif preset_choice.startswith("Example Phishing"):
        defaults = sample_phish.to_dict()
        preset_tag = "phish"
    else:
        defaults = medians
        preset_tag = "median"

    top_tld_options = list(X_train["TLD"].value_counts().index[:30])
    if "other_unseen_tld" not in top_tld_options:
        top_tld_options.append("other_unseen_tld")

    with st.form("predict_form"):
        values = {}
        cols_ui = st.columns(3)
        for idx, col in enumerate(X_train.columns):
            target_col = cols_ui[idx % 3]
            help_txt = DESCRIPTIONS.get(col, "")
            s = X_train[col]
            dval = defaults[col]
            wkey = f"in_{preset_tag}_{col}"

            if col in cat_cols:
                opts = list(top_tld_options)
                if dval not in opts:
                    opts.insert(0, str(dval))
                values[col] = target_col.selectbox(
                    col,
                    opts,
                    index=opts.index(str(dval)),
                    help=help_txt,
                    key=wkey,
                )
            elif is_binary(s):
                values[col] = target_col.selectbox(
                    col,
                    [0, 1],
                    index=int(round(float(dval))),
                    format_func=lambda v: "Yes (1)" if v == 1 else "No (0)",
                    help=help_txt,
                    key=wkey,
                )
            elif pd.api.types.is_integer_dtype(s):
                values[col] = target_col.number_input(
                    col,
                    min_value=0,
                    value=int(round(float(dval))),
                    step=1,
                    help=help_txt,
                    key=wkey,
                )
            else:
                values[col] = target_col.number_input(
                    col,
                    min_value=0.0,
                    value=float(round(float(dval), 4)),
                    step=0.01,
                    format="%.4f",
                    help=help_txt,
                    key=wkey,
                )

        submitted = st.form_submit_button("🔍 Predict Website Class", type="primary")

    if submitted:
        row = pd.DataFrame([values])[list(X_train.columns)]
        pred = pipe.predict(row)[0]        # Exact same fitted Pipeline
        proba = pipe.predict_proba(row)[0]

        c_res, c_rel = st.columns([2, 1])
        with c_res:
            if pred == "Phishing":
                st.error(f"⚠️ **Prediction: {pred}** — This website exhibits phishing characteristics.")
            else:
                st.success(f"✅ **Prediction: {pred}** — This website exhibits legitimate characteristics.")

            proba_df = pd.DataFrame({"Class": classes, "Probability": proba}).set_index("Class")
            st.markdown("**Predicted Class Probabilities**")
            st.bar_chart(proba_df)
            st.dataframe(proba_df.style.format("{:.2%}"), width="stretch")
        with c_rel:
            st.markdown("**Model Reliability (Test Set)**")
            st.metric("Model Accuracy", f"{acc:.2%}")
            st.metric("Model Error Rate", f"{err:.2%}")
            st.caption(
                "Interpret this prediction together with the test-set accuracy and error rate "
                "above; no automated classifier is 100% error-free."
            )
