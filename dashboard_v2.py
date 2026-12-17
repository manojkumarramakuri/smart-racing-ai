"""Smart F1 AI dashboard: analytics + Unit 1 ML demonstrations from race telemetry."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(page_title="Smart F1 | AI Analytics", page_icon="🏎️", layout="wide")
ROOT=Path(__file__).resolve().parent
CSV=ROOT/"data"/"gameplay.csv"
st.markdown("<style>.stApp{background:#07111c;color:#eef6ff}.block-container{padding-top:1.2rem}.metric-card{background:#101d2c;border:1px solid #23384c;border-radius:12px;padding:14px}</style>",unsafe_allow_html=True)
st.title("🏎️ Smart F1 Racing AI")
st.caption("Gameplay telemetry · Deep Learning Unit 1 · Educational model outputs, not race guarantees")
if not CSV.exists() or CSV.stat().st_size==0:
    st.warning("No race results yet. Start telemetry_api.py, open index.html, complete a race, then refresh this dashboard.")
    st.code("python -m uvicorn telemetry_api:app --reload --port 8001\npython -m streamlit run dashboard_v2.py --server.port 8502")
    st.stop()
try: df=pd.read_csv(CSV)
except Exception as e:
    st.error(f"Could not read gameplay data: {e}");st.stop()
if df.empty:
    st.info("Complete a race to populate the dashboard.");st.stop()
for c in ["score","survival_seconds","speed","moves","best_lap_seconds","collisions","brake_events","steering_activity"]:
    if c in df: df[c]=pd.to_numeric(df[c],errors="coerce")
df["race_no"]=np.arange(1,len(df)+1)
if "date" in df: df["date"]=pd.to_datetime(df["date"],errors="coerce")
if "weather" not in df: df["weather"]="unknown"
latest=df.iloc[-1]
def val(col,default=0):
    x=latest.get(col,default);return default if pd.isna(x) else x
m1,m2,m3,m4,m5=st.columns(5)
m1.metric("Races completed",len(df));m2.metric("Latest score",f"{val('score'):,.0f}");m3.metric("Average speed",f"{val('speed'):,.0f} km/h");m4.metric("Best lap",f"{val('best_lap_seconds'):.2f} s" if val('best_lap_seconds') else "—");m5.metric("Latest collisions",f"{val('collisions'):.0f}")
st.divider()
tab1,tab2,tab3,tab4=st.tabs(["📊 Race Analytics","🧠 ML Lab","🛠️ Model Diagnostics","📋 Raw Data"])
with tab1:
    a,b=st.columns(2)
    with a:
        if "score" in df: st.plotly_chart(px.line(df,x="race_no",y="score",markers=True,title="Score improvement by race",labels={"race_no":"Race","score":"Score"}),use_container_width=True)
        if "speed" in df: st.plotly_chart(px.histogram(df,x="speed",nbins=12,title="Average-speed distribution",labels={"speed":"Average speed (km/h)"}),use_container_width=True)
    with b:
        if "best_lap_seconds" in df: st.plotly_chart(px.line(df,x="race_no",y="best_lap_seconds",markers=True,title="Best lap time by race (lower is better)",labels={"race_no":"Race","best_lap_seconds":"Seconds"}),use_container_width=True)
        if "collisions" in df: st.plotly_chart(px.bar(df,x="race_no",y="collisions",title="Collisions by race",labels={"race_no":"Race","collisions":"Contacts"}),use_container_width=True)
    st.subheader("Driving-behavior summary")
    cols=[c for c in ["score","speed","best_lap_seconds","collisions","brake_events","steering_activity"] if c in df]
    if cols: st.dataframe(df[cols].describe().T.round(2),use_container_width=True)
    st.caption("Statistics: compare average speed, score variation and collision frequency across recorded sessions.")
with tab2:
    st.subheader("Regression · Predict lap time")
    st.write("Target: best lap time. Inputs: speed, score, collisions, braking and steering activity. This is a teaching demonstration; useful generalization requires enough completed races.")
    features=[c for c in ["speed","score","collisions","brake_events","steering_activity","survival_seconds","moves"] if c in df]
    target="best_lap_seconds" if "best_lap_seconds" in df else None
    if target and len(df)>=5 and df[target].notna().sum()>=5:
        from sklearn.model_selection import train_test_split
        from sklearn.pipeline import make_pipeline
        from sklearn.impute import SimpleImputer
        from sklearn.preprocessing import StandardScaler
        from sklearn.linear_model import Ridge
        from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
        clean=df[features+[target]].dropna(subset=[target])
        if len(clean)>=5:
            X=clean[features];y=clean[target]
            test_n=max(1,int(np.ceil(len(clean)*.25)))
            split=len(clean)-test_n
            if split>=2:
                model=make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),Ridge(alpha=1.0))
                model.fit(X.iloc[:split],y.iloc[:split]);pred=model.predict(X.iloc[split:]);actual=y.iloc[split:]
                q1,q2,q3=st.columns(3);q1.metric("MAE",f"{mean_absolute_error(actual,pred):.2f} s");q2.metric("RMSE",f"{mean_squared_error(actual,pred)**.5:.2f} s");q3.metric("R²",f"{r2_score(actual,pred):.2f}" if len(actual)>1 else "need more test races")
                chart=pd.DataFrame({"Race":np.arange(split+1,len(clean)+1),"Actual":actual.values,"Predicted":pred});st.plotly_chart(px.line(chart,x="Race",y=["Actual","Predicted"],markers=True,title="Actual vs predicted lap time"),use_container_width=True)
            else: st.info("Record more races to create a train/test split.")
    else: st.info("Complete at least 5 races with valid lap times to train the regression example. More data is strongly recommended.")
    st.subheader("Classification · Driving skill")
    if "collisions" in df and "speed" in df:
        q75=df["speed"].quantile(.75);q25=df["speed"].quantile(.25);med=df["collisions"].median()
        def skill(r):
            if r.get("speed",0)>=q75 and r.get("collisions",0)<=med:return "Smooth / fast"
            if r.get("collisions",0)>med:return "High-risk"
            return "Developing"
        df["driving_class"]=df.apply(skill,axis=1)
        st.plotly_chart(px.histogram(df,x="driving_class",color="driving_class",title="Rule-based driving categories"),use_container_width=True)
        st.caption("These labels are transparent heuristic categories, not a trained neural-network classifier.")
    st.subheader("Clustering · Driving styles (K-means)")
    cluster_features=[c for c in ["speed","score","collisions","brake_events","steering_activity"] if c in df]
    if len(df)>=3 and len(cluster_features)>=2:
        from sklearn.pipeline import make_pipeline
        from sklearn.impute import SimpleImputer
        from sklearn.preprocessing import StandardScaler
        from sklearn.cluster import KMeans
        X=df[cluster_features].replace([np.inf,-np.inf],np.nan)
        X=SimpleImputer(strategy="median").fit_transform(X)
        X=StandardScaler().fit_transform(X)
        k=min(3,len(df));labels=KMeans(n_clusters=k,random_state=42,n_init=10).fit_predict(X)
        out=df.copy();out["cluster"]=labels.astype(str)
        xaxis="speed" if "speed" in out else cluster_features[0];yaxis="score" if "score" in out else cluster_features[1]
        st.plotly_chart(px.scatter(out,x=xaxis,y=yaxis,color="cluster",hover_data=[c for c in ["race_no","collisions","best_lap_seconds"] if c in out],title="K-means groups of race sessions"),use_container_width=True)
        st.caption("With very few races, clusters are unstable; collect more sessions before interpreting them.")
    else: st.info("Record at least 3 races to demonstrate K-means clustering.")
with tab3:
    st.subheader("Overfitting vs underfitting")
    st.write("This dashboard uses a simple Ridge regression baseline. A real deep-learning experiment should compare training and validation loss across epochs; avoid presenting fabricated learning curves as measured results.")
    st.markdown("- **Underfitting:** training and validation errors are both high.\n- **Good fit:** both errors are low and reasonably close.\n- **Overfitting:** training error falls while validation error stays high or rises.")
    st.subheader("Optimization and neural-network training plan")
    st.code("features → normalize → neural network → predicted lap time\nloss = mean((actual_lap - predicted_lap)²)\ngradient descent updates weights to reduce training loss\nvalidation data checks generalization; never train on the test set",language="text")
    st.write("Unit 1 mapping: feature vectors (linear algebra), descriptive statistics, regression, classification, K-means clustering, loss functions, gradient descent, hyperparameters, and generalization.")
    st.subheader("Dataset coverage")
    st.write(f"Rows: {len(df)} · Numeric columns: {len(df.select_dtypes(include=np.number).columns)} · Weather types: {df['weather'].nunique()}")
with tab4:
    st.dataframe(df.drop(columns=["telemetry_json"],errors="ignore"),use_container_width=True)
    st.download_button("Download race CSV",df.drop(columns=["telemetry_json"],errors="ignore").to_csv(index=False),file_name="smart_f1_races.csv",mime="text/csv")
