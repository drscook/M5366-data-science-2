import sys, time, warnings, pandas as pd, numpy as np
warnings.filterwarnings("ignore")
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder, OrdinalEncoder
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import train_test_split, KFold, cross_val_score
df=pd.read_csv(sys.argv[1])
df["years_service"]=2016-df.year_first_hired
y=np.log(df.current_annual_salary)
tr,te,ytr,yte=train_test_split(df,y,test_size=0.2,random_state=0)
num=["years_service"]; base_cat=["department","assignment_category"]
def rmse(m,cols):
    m.fit(tr[cols],ytr); return np.sqrt(np.mean((m.predict(te[cols])-yte)**2))
def ridge(cat, enc):
    parts=[("n",StandardScaler(),num),("b",OneHotEncoder(handle_unknown="ignore"),base_cat)]
    if cat: parts.append(("c",enc,cat))
    return Pipeline([("p",ColumnTransformer(parts)),("r",Ridge(1.0))])
T=["employee_position_title"]
rows=[]
def rec(name,m,cols):
    t=time.time(); r=rmse(m,cols); rows.append((name,round(r,4),round(time.time()-t,1)))
rec("Ridge base (no title)", ridge([],None), num+base_cat)
rec("Ridge OHE title", ridge(T,OneHotEncoder(handle_unknown="ignore")), num+base_cat+T)
rec("Ridge TE title", ridge(T,TargetEncoder(target_type="continuous")), num+base_cat+T)
for k in [20,50,100,250]:
    rec(f"Ridge OHE title top-{k}", ridge(T,OneHotEncoder(handle_unknown="infrequent_if_exist",max_categories=k)), num+base_cat+T)
rec("Ridge OHE title min_freq=5", ridge(T,OneHotEncoder(handle_unknown="infrequent_if_exist",min_frequency=5)), num+base_cat+T)
rec("Ridge OHE title+division", ridge(T+["division"],OneHotEncoder(handle_unknown="ignore")), num+base_cat+T+["division"])
rec("Ridge TE title+division", ridge(T+["division"],TargetEncoder(target_type="continuous")), num+base_cat+T+["division"])
H=lambda **kw: HistGradientBoostingRegressor(max_iter=300,early_stopping=True,random_state=0,**kw)
cats=base_cat+T+["division"]
rec("HGB OHE all", Pipeline([("p",ColumnTransformer([("n","passthrough",num),("c",OneHotEncoder(handle_unknown="ignore",sparse_output=False),cats)])),("h",H())]), num+cats)
rec("HGB TE all", Pipeline([("p",ColumnTransformer([("n","passthrough",num),("c",TargetEncoder(target_type="continuous"),cats)])),("h",H())]), num+cats)
rec("HGB ordinal codes", Pipeline([("p",ColumnTransformer([("n","passthrough",num),("c",OrdinalEncoder(handle_unknown="use_encoded_value",unknown_value=-1),cats)])),("h",H())]), num+cats)
rec("HGB native (max_cat 250)", Pipeline([("p",ColumnTransformer([("n","passthrough",num),("c",OrdinalEncoder(handle_unknown="use_encoded_value",unknown_value=np.nan,max_categories=250),cats)])),("h",H(categorical_features=[False]+[True]*4))]), num+cats)
for r in rows: print(f"{r[0]:<30} test RMSE(log)={r[1]:.4f}  {r[2]}s")
# kappa
resid=ytr-LinearRegression().fit(tr[num],ytr).predict(tr[num])
for c in ["department","employee_position_title","division"]:
    g=pd.Series(resid.values).groupby(tr[c].values); n=g.size()
    s2=(g.var(ddof=1).fillna(0)*(n-1)).sum()/(n-1).sum(); t2=max(g.mean().var()-(s2/n).mean(),1e-12)
    print(f"{c:<26} tau={np.sqrt(t2):.3f} sigma={np.sqrt(s2):.3f} kappa={s2/t2:.2f}")
print("unseen titles in test:", (~te.employee_position_title.isin(set(tr.employee_position_title))).mean().round(3))
print("unseen divisions in test:", (~te.division.isin(set(tr.division))).mean().round(3))
