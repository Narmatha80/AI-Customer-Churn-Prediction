from pathlib import Path
import json, joblib
import pandas as pd
import streamlit as st
import plotly.express as px

ROOT=Path(__file__).parent
DATA=ROOT/"data/customer_churn.csv"
MODEL=ROOT/"model/churn_pipeline.pkl"
METRICS=ROOT/"model/evaluation_metrics.json"
st.set_page_config(page_title="Customer Churn Intelligence",page_icon="📊",layout="wide")
st.markdown("""<style>
.main{background:#f5f7fb}.block-container{padding-top:1.6rem}
.hero{padding:1.4rem;border-radius:18px;background:linear-gradient(110deg,#172554,#2563eb);color:white;margin-bottom:1rem}
.hero h1{color:white;margin:0}.hero p{color:#dbeafe;margin:.4rem 0 0}
div[data-testid="stMetric"]{background:white;border:1px solid #e5eaf3;padding:14px;border-radius:14px}
</style>""",unsafe_allow_html=True)
st.markdown('<div class="hero"><h1>📊 Customer Churn Intelligence</h1><p>Explore retention patterns and estimate churn risk with machine learning.</p></div>',unsafe_allow_html=True)
if not DATA.exists() or not MODEL.exists():
    st.error("Dataset or trained model missing. Run: python train_model.py"); st.stop()
df=pd.read_csv(DATA); model=joblib.load(MODEL); metrics=json.loads(METRICS.read_text())
page=st.sidebar.radio("Navigation",["Overview","Predict churn","Dataset explorer"])
st.sidebar.caption("1,200 synthetic demo customer records")
if page=="Overview":
    st.subheader("Business overview")
    total=len(df); churned=int(df.churn.sum())
    a,b,c,d=st.columns(4)
    a.metric("Total customers",f"{total:,}"); b.metric("Customers churned",f"{churned:,}")
    c.metric("Churn rate",f"{churned/total*100:.1f}%"); d.metric("Average monthly charge",f"${df.monthly_charges.mean():.2f}")
    left,right=st.columns(2)
    with left:
        counts=df.churn.map({0:"Stayed",1:"Churned"}).value_counts().rename_axis("Status").reset_index(name="Customers")
        st.plotly_chart(px.pie(counts,names="Status",values="Customers",hole=.58,
        color="Status",color_discrete_map={"Stayed":"#2563eb","Churned":"#f97316"}),use_container_width=True)
    with right:
        cs=df.groupby("contract_type",as_index=False).churn.mean()
        cs["Churn rate (%)"]=cs.churn*100
        st.plotly_chart(px.bar(cs,x="contract_type",y="Churn rate (%)",color="Churn rate (%)",
        color_continuous_scale="Blues",labels={"contract_type":"Contract"}),use_container_width=True)
    st.subheader("Monthly charges vs tenure")
    plot=df.copy(); plot["Status"]=plot.churn.map({0:"Stayed",1:"Churned"})
    st.plotly_chart(px.scatter(plot,x="tenure_months",y="monthly_charges",color="Status",
    color_discrete_map={"Stayed":"#2563eb","Churned":"#f97316"},opacity=.65,
    labels={"tenure_months":"Tenure (months)","monthly_charges":"Monthly charges ($)"}),use_container_width=True)
    st.subheader("Model evaluation on held-out synthetic data")
    x1,x2,x3,x4=st.columns(4)
    x1.metric("Accuracy",f"{metrics['accuracy']*100:.1f}%"); x2.metric("Precision",f"{metrics['precision']*100:.1f}%")
    x3.metric("Recall",f"{metrics['recall']*100:.1f}%"); x4.metric("ROC-AUC",f"{metrics['roc_auc']:.3f}")
    st.caption(f"Test records: {metrics['test_rows']}. These scores are demonstration-only.")
elif page=="Predict churn":
    st.subheader("Individual customer risk assessment")
    with st.form("predict"):
        l,r=st.columns(2)
        with l:
            tenure=st.slider("Tenure (months)",1,72,18)
            monthly=st.number_input("Monthly charges ($)",10.0,200.0,75.0)
            contract=st.selectbox("Contract type",["Month-to-month","One year","Two year"])
            internet=st.selectbox("Internet service",["Fiber optic","DSL","No internet"])
        with r:
            tickets=st.slider("Recent support tickets",0,10,2)
            payment=st.selectbox("Payment method",["Electronic check","Credit card","Bank transfer","Mailed check"])
            paperless=st.selectbox("Paperless billing",["Yes","No"])
        submit=st.form_submit_button("Predict churn risk",type="primary",use_container_width=True)
    if submit:
        row=pd.DataFrame([{"tenure_months":tenure,"monthly_charges":monthly,"contract_type":contract,
        "internet_service":internet,"support_tickets":tickets,"payment_method":payment,"paperless_billing":paperless}])
        probability=float(model.predict_proba(row)[0][1]); risk="High Risk" if probability>=.5 else "Low Risk"
        q1,q2=st.columns(2); q1.metric("Estimated churn probability",f"{probability*100:.1f}%"); q2.metric("Risk category",risk)
        st.progress(probability)
        if probability>=.5: st.warning("The demo model estimates elevated churn risk. Review the customer's service experience.")
        else: st.success("The demo model estimates lower churn risk.")
        actions=[]
        if contract=="Month-to-month": actions.append("Explain suitable longer-term plans and their benefits.")
        if tenure<12: actions.append("Offer onboarding support and check for unresolved questions.")
        if tickets>=3: actions.append("Review support cases and confirm that issues were resolved.")
        if monthly>=90: actions.append("Review plan value and discuss packages that may fit better.")
        if payment=="Electronic check": actions.append("Offer convenient alternative payment methods if appropriate.")
        if not actions: actions.append("Continue regular engagement and monitor customer feedback.")
        st.markdown("#### Suggested retention actions")
        for action in actions: st.write("- "+action)
        st.caption("This estimate comes from synthetic training data; it is not a certainty about a customer.")
else:
    st.subheader("Dataset explorer")
    status=st.selectbox("Filter customers",["All","Stayed","Churned"])
    view=df.copy()
    if status=="Stayed": view=view[view.churn==0]
    elif status=="Churned": view=view[view.churn==1]
    st.dataframe(view,use_container_width=True,hide_index=True)
    st.download_button("Download filtered CSV",view.to_csv(index=False).encode(),
    "customer_churn_filtered.csv","text/csv")
st.divider()
st.caption("Educational project only. The dataset is synthetic and this model is not validated for real business decisions.")
