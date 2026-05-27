## Running in Visual Studio Code (VS Code)

# Loan Approval Prediction (IS 108 Final Project)

This Streamlit app demonstrates a simple pipeline for uploading a loan dataset, preprocessing, training basic models, and running quick predictions.

Quick start

1. Create a virtual environment (recommended):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

3. Run the app:

```powershell
streamlit run app.py
```

Notes

- Use the sidebar to upload your dataset or download the included `sample_data.csv`.
- Pages have minimal logic to keep the demo lightweight. For production use, add model persistence and stronger preprocessing.


Troubleshooting tips

- If linter warnings appear about missing imports, confirm the selected interpreter is the same venv you installed dependencies into and reload the window.
- If the browser doesn't open automatically, check the terminal output for the Local URL (http://localhost:8501) and open it manually.

---

## Contact / Author

IS 108 - FH1

Junalea Mhae Gallogo
Romeo Gucela
Sacha Mae Jaban
