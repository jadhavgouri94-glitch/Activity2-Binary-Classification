# Activity 2 – Binary Classification Deployment

## Project
Breast Cancer Binary Classification using Logistic Regression and the Scikit-learn Breast Cancer Wisconsin dataset.

## Run locally
1. Install Python 3.10 or later.
2. Open a terminal in this folder.
3. Create and activate a virtual environment (optional but recommended).
4. Install dependencies:

```bash
pip install -r requirements.txt
```

5. Run:

```bash
streamlit run app.py
```

## Deploy on Streamlit Community Cloud
1. Create a GitHub repository and upload `app.py`, `requirements.txt`, and this README.
2. Open https://share.streamlit.io/ and sign in with GitHub.
3. Choose **Create app**, select the repository, branch, and `app.py`.
4. Deploy and wait for the build to finish.
5. Open the generated public app URL and test each section.

## Notes
- The app trains the same Logistic Regression pipeline described in the activity notebook.
- It uses an 80/20 stratified train/test split with random_state=42.
- Target encoding: 0 = Malignant, 1 = Benign.
- This is an academic demonstration only, not a medical diagnostic tool.
