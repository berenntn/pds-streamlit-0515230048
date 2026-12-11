"""
One-time data preparation script (not used when the Streamlit app runs).

Usage:
  1) Download the PhiUSIIL Phishing URL Dataset from UCI and extract the CSV:
     https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset
  2) Place the CSV in this folder (e.g. PhiUSIIL_Phishing_URL_Dataset.csv)
  3) Run: python prepare_data.py PhiUSIIL_Phishing_URL_Dataset.csv
  -> Creates data/phishing_sample.csv (a stratified 8,000-row sample small enough for GitHub).
"""
import os
import sys
import pandas as pd
from sklearn.model_selection import train_test_split

N_SAMPLE = 8000          # Stratified sample size so the app stays fast online
RANDOM_STATE = 42

# Predictive variables (URL structure + webpage content attributes)
FEATURES = [
    "URLLength", "DomainLength", "IsDomainIP", "TLD", "TLDLength", "NoOfSubDomain",
    "HasObfuscation", "LetterRatioInURL", "DegitRatioInURL", "SpacialCharRatioInURL",
    "IsHTTPS", "LineOfCode", "HasTitle", "HasFavicon", "HasDescription",
    "HasSocialNet", "HasSubmitButton", "HasPasswordField", "HasCopyrightInfo",
    "NoOfImage", "NoOfJS", "NoOfCSS", "NoOfExternalRef", "NoOfSelfRef",
    "Robots", "IsResponsive", "NoOfiFrame", "NoOfPopup",
]
# Intentionally EXCLUDED columns:
# - URLSimilarityIndex, TLDLegitimateProb, URLCharProb, CharContinuationRate,
#   URLTitleMatchScore, DomainTitleMatchScore: derived similarity/probability scores
#   computed by the dataset authors using pools of known URLs, which partly encode
#   target information.
# - FILENAME, URL, Domain, Title: identifier / raw text columns.


def main(path: str) -> None:
    df = pd.read_csv(path)
    missing = [c for c in FEATURES + ["label"] if c not in df.columns]
    if missing:
        print("WARNING - columns missing from CSV, skipping:", missing)
    cols = [c for c in FEATURES if c in df.columns]
    df = df[cols + ["label"]].copy()
    df["label"] = df["label"].map({1: "Legitimate", 0: "Phishing"})
    print("Full dataset:", df.shape, df["label"].value_counts().to_dict())

    # Stratified sampling preserves the original class distribution
    if len(df) > N_SAMPLE:
        sample, _ = train_test_split(
            df,
            train_size=N_SAMPLE,
            stratify=df["label"],
            random_state=RANDOM_STATE,
        )
    else:
        sample = df

    sample = sample.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)
    os.makedirs("data", exist_ok=True)
    out_path = os.path.join("data", "phishing_sample.csv")
    sample.to_csv(out_path, index=False)
    print(f"Saved: {out_path}", sample.shape)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "PhiUSIIL_Phishing_URL_Dataset.csv")

