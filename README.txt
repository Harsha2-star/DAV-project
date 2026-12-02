# Campus Placement Analytics & Prediction

A compact solo project for Data Analytics and Visualization.

## Requirements
- Python 3.10–3.12 recommended
- Internet connection for first-time package installation

## Run on Windows
1. Extract the ZIP file.
2. Open the extracted `college_placement_analytics` folder.
3. In File Explorer, click the address bar, type `cmd`, and press Enter.
4. Create a virtual environment:
   `python -m venv venv`
5. Activate it:
   `venv\\Scripts\\activate`
6. Install packages:
   `pip install -r requirements.txt`
7. Start the app:
   `python -m streamlit run app.py`
8. The browser should open. If not, copy `http://localhost:8501` into Chrome/Edge.

## Project contents
- `app.py` — Streamlit application, EDA, visualizations and ML models
- `data/student_placement.csv` — sample dataset
- `requirements.txt` — Python dependencies

## Features
- Dataset preview, missing-value and duplicate checks
- Descriptive statistics
- Interactive CGPA histogram, branch placement bar chart, salary box plot and correlation heatmap
- Branch filter and CSV download
- Random Forest placement classifier with accuracy, precision, recall and F1-score
- Random Forest salary regression for placed students

## Important
The included dataset is synthetic and intended only for demonstrating the course workflow. Predictions are not real hiring recommendations. Use authorized, anonymized college data for real analysis.
