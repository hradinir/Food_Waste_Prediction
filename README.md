# Food Waste Prediction & Analytics System

A beginner-friendly Big Data Analytics project using Python, Pandas, Scikit-learn, Matplotlib, and Streamlit.

## Included files
- `dataset.csv`: 250 synthetic sample records.
- `main.py`: Streamlit dashboard, filters, charts, and prediction form.
- `prediction.py`: Random Forest regression pipeline.
- `analytics.py`: dataset loading and summary functions.
- `requirements.txt`: Python dependencies.

## Requirements
Install Python 3.10 or newer and Visual Studio Code. During installation, enable **Add Python to PATH**.

## Run on Windows
1. Extract the ZIP.
2. Open the extracted `Food_Waste_Prediction` folder in VS Code.
3. Open **Terminal → New Terminal**.
4. (Recommended) Create a virtual environment:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
   If PowerShell blocks activation, run the install command without activating the environment, or use Command Prompt activation: `.venv\Scripts\activate.bat`.
5. Install packages:
   ```powershell
   python -m pip install -r requirements.txt
   ```
6. Start the dashboard:
   ```powershell
   python -m streamlit run main.py
   ```
7. Open the local URL printed in the terminal (usually `http://localhost:8501`).

## Dataset
The CSV contains 250 synthetic rows. The target column is `Food_Wasted_kg`. The sample data is for demonstrating the workflow and should be replaced with real, validated data before drawing operational conclusions.

## Model
A Random Forest regressor uses food item, prepared quantity, consumed quantity, customer count, and day of week to estimate waste. The dashboard reports a simple held-out mean absolute error. Because the included dataset is synthetic, model performance is not evidence of real-world accuracy.

## Troubleshooting
- If `python` is not recognized, install Python and select **Add Python to PATH**, then restart VS Code.
- If `streamlit` is not recognized, use `python -m streamlit run main.py`.
- Ensure `dataset.csv` is in the same folder as `main.py`.


## Updated colorful UI and demo login
The app now includes a styled Streamlit interface, a food hero image, and a demo sign-in/sign-up screen. First sign-in accepts any non-empty email/password. Demo sign-up credentials are held only in the current Streamlit session and are not secure or persistent. For real authentication, connect a proper auth provider and database.
\n\n## Colorful dashboard upgrade\nAdded a 3D food visual in the dashboard header, vibrant gradient styling, waste-goal tracker, waste-risk indicator, potential surplus rescue estimator, weekday waste comparison, and an insight panel. Rescue figures are illustrative estimates based on the selected synthetic dataset.\n