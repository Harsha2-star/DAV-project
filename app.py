import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, mean_absolute_error, r2_score

st.set_page_config(page_title="Campus Placement Analytics", page_icon="🎓", layout="wide")
st.title("🎓 Campus Placement Analytics & Prediction")
st.caption("A compact Data Analytics and Visualization mini-project | Educational demonstration")

@st.cache_data
def load_data():
    return pd.read_csv("data/student_placement.csv")

df = load_data()
st.sidebar.header("Navigation")
page = st.sidebar.radio("Choose page", ["Overview & EDA", "Placement Prediction", "About Project"])

if page == "Overview & EDA":
    st.subheader("Dataset overview")
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Students", len(df))
    c2.metric("Placement rate", f"{df['placed'].mean()*100:.1f}%")
    c3.metric("Branches", df["branch"].nunique())
    c4.metric("Average CGPA", f"{df['cgpa'].mean():.2f}")
    st.write("Sample records")
    st.dataframe(df.head(12), use_container_width=True)

    st.subheader("Data quality")
    q1,q2 = st.columns(2)
    with q1:
        st.write("Missing values by column")
        missing = df.isna().sum().rename("missing_count").reset_index().rename(columns={"index":"column"})
        st.dataframe(missing, use_container_width=True, hide_index=True)
    with q2:
        st.write("Duplicate rows:", int(df.duplicated().sum()))
        st.write("Descriptive statistics")
        st.dataframe(df.select_dtypes(include=np.number).describe().T, use_container_width=True)

    st.subheader("Interactive visualizations")
    f1,f2 = st.columns(2)
    with f1:
        fig = px.histogram(df, x="cgpa", color="placed", nbins=18, barmode="overlay",
                           title="CGPA distribution by placement", labels={"placed":"Placed (1=yes)"})
        st.plotly_chart(fig, use_container_width=True)
    with f2:
        branch_rate = df.groupby("branch", as_index=False)["placed"].mean()
        branch_rate["placement_rate"] = branch_rate["placed"]*100
        fig = px.bar(branch_rate, x="branch", y="placement_rate", title="Placement rate by branch",
                     labels={"placement_rate":"Placement rate (%)"})
        st.plotly_chart(fig, use_container_width=True)
    f3,f4 = st.columns(2)
    with f3:
        fig = px.box(df[df["placed"]==1], x="branch", y="salary_lpa", title="Salary distribution by branch (placed students)")
        st.plotly_chart(fig, use_container_width=True)
    with f4:
        corr = df.select_dtypes(include=np.number).corr()
        fig = px.imshow(corr, text_auto=".2f", aspect="auto", title="Correlation heatmap")
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Filter and explore")
    selected = st.multiselect("Select branches", sorted(df["branch"].dropna().unique()), default=sorted(df["branch"].dropna().unique()))
    view = df[df["branch"].isin(selected)]
    st.dataframe(view, use_container_width=True, height=260)
    st.download_button("Download filtered CSV", view.to_csv(index=False), "filtered_students.csv", "text/csv")

elif page == "Placement Prediction":
    st.subheader("Predict placement for a sample student")
    st.info("The model is trained on the included illustrative dataset. Predictions are for learning/demo purposes, not actual hiring decisions.")
    features = ["branch","cgpa","aptitude_score","communication_score","projects","internship","certifications","backlogs"]
    X = df[features]
    y = df["placed"].astype(int)
    numeric = ["cgpa","aptitude_score","communication_score","projects","certifications","backlogs"]
    categorical = ["branch","internship"]
    prep = ColumnTransformer([
        ("num", Pipeline([("imputer",SimpleImputer(strategy="median")),("scale",StandardScaler())]), numeric),
        ("cat", Pipeline([("imputer",SimpleImputer(strategy="most_frequent")),("onehot",OneHotEncoder(handle_unknown="ignore"))]), categorical)
    ])
    X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=.25,random_state=42,stratify=y)
    clf = Pipeline([("prep",prep),("model",RandomForestClassifier(n_estimators=160,random_state=42,class_weight="balanced"))])
    clf.fit(X_train,y_train)
    pred = clf.predict(X_test)
    m1,m2,m3,m4 = st.columns(4)
    m1.metric("Accuracy",f"{accuracy_score(y_test,pred):.2f}")
    m2.metric("Precision",f"{precision_score(y_test,pred,zero_division=0):.2f}")
    m3.metric("Recall",f"{recall_score(y_test,pred,zero_division=0):.2f}")
    m4.metric("F1-score",f"{f1_score(y_test,pred,zero_division=0):.2f}")
    st.caption("Evaluation uses a held-out test split from the sample dataset.")
    with st.form("prediction_form"):
        a,b = st.columns(2)
        with a:
            branch = st.selectbox("Branch", sorted(df["branch"].dropna().unique()))
            cgpa = st.slider("CGPA",4.0,10.0,7.5,.1)
            aptitude = st.slider("Aptitude score",0,100,65)
            communication = st.slider("Communication score",1.0,10.0,6.5,.5)
        with b:
            projects = st.number_input("Projects completed",0,10,2)
            internship = st.selectbox("Internship",["Yes","No"])
            certifications = st.number_input("Certifications",0,15,2)
            backlogs = st.number_input("Active backlogs",0,10,0)
        submitted = st.form_submit_button("Predict placement")
    if submitted:
        sample = pd.DataFrame([{"branch":branch,"cgpa":cgpa,"aptitude_score":aptitude,
            "communication_score":communication,"projects":projects,"internship":internship,
            "certifications":certifications,"backlogs":backlogs}])
        prediction = int(clf.predict(sample)[0])
        probability = float(clf.predict_proba(sample)[0][1])
        st.markdown("### Result")
        st.success("Predicted: PLACED" if prediction else "Predicted: NOT PLACED")
        st.progress(probability)
        st.write(f"Estimated placement probability: **{probability*100:.1f}%**")

    st.subheader("Salary analysis (placed students)")
    placed_df = df[(df["placed"]==1) & (df["salary_lpa"]>0)].copy()
    salary_features = ["branch","cgpa","aptitude_score","communication_score","projects","internship","certifications","backlogs"]
    sx = placed_df[salary_features]
    sy = placed_df["salary_lpa"]
    if len(placed_df) >= 10:
        snum = ["cgpa","aptitude_score","communication_score","projects","certifications","backlogs"]
        scat = ["branch","internship"]
        sprep = ColumnTransformer([
            ("num",Pipeline([("imputer",SimpleImputer(strategy="median")),("scale",StandardScaler())]),snum),
            ("cat",Pipeline([("imputer",SimpleImputer(strategy="most_frequent")),("onehot",OneHotEncoder(handle_unknown="ignore"))]),scat)
        ])
        sxtr,sxte,sytr,syte = train_test_split(sx,sy,test_size=.25,random_state=42)
        reg = Pipeline([("prep",sprep),("model",RandomForestRegressor(n_estimators=120,random_state=42))])
        reg.fit(sxtr,sytr)
        syp = reg.predict(sxte)
        r1,r2 = st.columns(2)
        r1.metric("Salary model MAE",f"{mean_absolute_error(syte,syp):.2f} LPA")
        r2.metric("Salary model R²",f"{r2_score(syte,syp):.2f}")
        st.caption("Salary model is trained only on placed students in the illustrative sample.")

else:
    st.subheader("Project details")
    st.markdown("""
**Objective:** Explore student placement patterns and demonstrate a basic predictive analytics workflow.

**Workflow**
1. Load CSV data using Pandas.
2. Inspect missing values, duplicates and descriptive statistics.
3. Explore distributions, branch placement rates, salary outliers and correlations.
4. Impute missing values, scale numerical fields and encode categorical fields.
5. Train a Random Forest classification model and evaluate it with accuracy, precision, recall and F1-score.
6. Train a Random Forest regression model to estimate salary for placed students.
7. Present results through interactive Plotly charts and Streamlit pages.

**Technology:** Python, Pandas, NumPy, Scikit-learn, Plotly and Streamlit.

**Important limitation:** The bundled dataset is synthetic and generated for academic demonstration. Its model scores and predictions do not represent a real college's placement outcomes. Replace it with authorized, anonymized real data for meaningful conclusions.
""")
    st.download_button("Download original dataset", df.to_csv(index=False), "student_placement.csv", "text/csv")

st.sidebar.caption("Data Analytics & Visualization | Python mini-project")
