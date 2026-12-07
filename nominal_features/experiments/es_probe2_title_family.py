import sys, re, warnings, pandas as pd, numpy as np
warnings.filterwarnings("ignore")
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import train_test_split
df=pd.read_csv(sys.argv[1]); df["years_service"]=2016-df.year_first_hired
fam=lambda t: re.sub(r"\s+(I{1,3}|IV|V|VI{0,3}|[0-9]+|Trainee|Senior|Sr\.?|Jr\.?)$","",t.strip())
df["title_family"]=df.employee_position_title.map(lambda t: fam(fam(t)))
print("titles",df.employee_position_title.nunique(),"-> families",df.title_family.nunique())
print(df.groupby("title_family").employee_position_title.nunique().sort_values(ascending=False).head(6).to_dict())
y=np.log(df.current_annual_salary); tr,te,ytr,yte=train_test_split(df,y,test_size=0.2,random_state=0)
num=["years_service"]; base=["department","assignment_category"]; T=["employee_position_title"]; F=["title_family"]
def ev(m,cols): m.fit(tr[cols],ytr); return np.sqrt(np.mean((m.predict(te[cols])-yte)**2))
R=lambda cats,enc: Pipeline([("p",ColumnTransformer([("n",StandardScaler(),num),("b",OneHotEncoder(handle_unknown="ignore"),base),("c",enc,cats)])),("r",Ridge(1.0))])
for n,cats,enc in [("Ridge OHE title",T,OneHotEncoder(handle_unknown="ignore")),("Ridge OHE family only",F,OneHotEncoder(handle_unknown="ignore")),
                   ("Ridge OHE title+family",T+F,OneHotEncoder(handle_unknown="ignore")),("Ridge rare titles->family (m=5)",None,None)]:
    if cats is None:
        vc=tr.employee_position_title.value_counts(); keep=set(vc[vc>=5].index)
        for d in (tr,te): d["tb"]=np.where(d.employee_position_title.isin(keep),d.employee_position_title,"FAM_"+d.title_family)
        print(f"{n:<34}{ev(R(['tb'],OneHotEncoder(handle_unknown='ignore')),num+base+['tb']):.4f}"); continue
    print(f"{n:<34}{ev(R(cats,enc),num+base+cats):.4f}")
# small-train regime: rare titles more common
for ntr in [1000,2000]:
    s=tr.sample(ntr,random_state=0); ys=ytr.loc[s.index]
    def ev2(m,cols): m.fit(s[cols],ys); return np.sqrt(np.mean((m.predict(te[cols])-yte)**2))
    vc=s.employee_position_title.value_counts(); keep=set(vc[vc>=3].index)
    for d in (s,te): d["tb"]=np.where(d.employee_position_title.isin(keep),d.employee_position_title,"FAM_"+d.title_family)
    print(ntr,"rows: OHE title",round(ev2(R(T,OneHotEncoder(handle_unknown='ignore')),num+base+T),4),
          "| title+family",round(ev2(R(T+F,OneHotEncoder(handle_unknown='ignore')),num+base+T+F),4),
          "| rare->family",round(ev2(R(['tb'],OneHotEncoder(handle_unknown='ignore')),num+base+['tb']),4),
          "| unseen titles in test",round((~te.employee_position_title.isin(set(s.employee_position_title))).mean(),3))
