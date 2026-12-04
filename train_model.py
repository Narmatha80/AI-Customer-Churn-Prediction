from pathlib import Path
import json, joblib, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,roc_auc_score

ROOT=Path(__file__).parent
DATA=ROOT/"data/customer_churn.csv"
MODEL_DIR=ROOT/"model"
NUM=["tenure_months","monthly_charges","support_tickets"]
CAT=["contract_type","internet_service","payment_method","paperless_billing"]
def main():
    if not DATA.exists(): raise FileNotFoundError("Dataset missing: data/customer_churn.csv")
    df=pd.read_csv(DATA); X=df[NUM+CAT]; y=df["churn"]
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
    prep=ColumnTransformer([
    ("num",Pipeline([("imputer",SimpleImputer(strategy="median")),("scale",StandardScaler())]),NUM),
    ("cat",Pipeline([("imputer",SimpleImputer(strategy="most_frequent")),("onehot",OneHotEncoder(handle_unknown="ignore"))]),CAT)])
    model=Pipeline([("preprocessor",prep),("classifier",RandomForestClassifier(
    n_estimators=180,max_depth=9,min_samples_leaf=3,class_weight="balanced",random_state=42))])
    model.fit(Xtr,ytr); pred=model.predict(Xte); prob=model.predict_proba(Xte)[:,1]
    result={"accuracy":round(float(accuracy_score(yte,pred)),4),
    "precision":round(float(precision_score(yte,pred,zero_division=0)),4),
    "recall":round(float(recall_score(yte,pred,zero_division=0)),4),
    "f1":round(float(f1_score(yte,pred,zero_division=0)),4),
    "roc_auc":round(float(roc_auc_score(yte,prob)),4),"test_rows":int(len(yte))}
    MODEL_DIR.mkdir(exist_ok=True); joblib.dump(model,MODEL_DIR/"churn_pipeline.pkl")
    (MODEL_DIR/"evaluation_metrics.json").write_text(json.dumps(result,indent=2))
    print("Training complete. Metrics:",result)
if __name__=="__main__": main()
