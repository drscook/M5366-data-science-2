import pandas as pd, numpy as np, warnings, sys
warnings.filterwarnings("ignore")
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_percentage_error as mape
raw=pd.read_csv('data/dataTrain_carListings.zip', compression='zip'); raw['State']=raw.State.str.strip()
raw=raw.sample(60000,random_state=42).reset_index(drop=True)
raw['Age']=2018-raw.Year; raw['LogMileage']=np.log1p(raw.Mileage)
train,test=train_test_split(raw,test_size=.2,random_state=0)
ALPHA=float(sys.argv[1]); USE_MAKE=sys.argv[2]=='make'
def backoff(tr, te, m):
    vc=tr.Model.value_counts(); keep=set(vc[vc>=m].index)
    f=lambda d: np.where(d.Model.isin(keep), d.Model, d.Make+"_other")
    return f(tr), f(te)
def fit_eval(tr, te, cat_spec):
    parts=[('n',StandardScaler(),['Age','LogMileage'])]+([('mk',OneHotEncoder(handle_unknown='ignore'),['Make'])] if USE_MAKE else [])
    if cat_spec is not None: parts.append(('md',cat_spec,['M']))
    m=TransformedTargetRegressor(Pipeline([('p',ColumnTransformer(parts)),('r',Ridge(ALPHA))]),func=np.log,inverse_func=np.exp)
    m.fit(tr,tr.Price.astype(float)); return mape(te.Price,m.predict(te))
rows=[]
for n in [1000,2000,5000,10000]:
  for seed in range(3 if n<48000 else 1):
    tr=train.sample(n,random_state=seed).copy() if n<48000 else train.copy(); te=test.copy()
    unseen=(~te.Model.isin(set(tr.Model))).mean()
    tr['M']=tr.Model; te['M']=te.Model
    r={'n':n,'rows/level':n/tr.Model.nunique(),'test rows w/ unseen Model':unseen,
       'no Model':fit_eval(tr,te,None),
       'one-hot all':fit_eval(tr,te,OneHotEncoder(handle_unknown='ignore')),
       'TE':fit_eval(tr,te,TargetEncoder(target_type='continuous'))}
    for m in [5,20]:
        r[f'rare->other m={m}']=fit_eval(tr,te,OneHotEncoder(handle_unknown='infrequent_if_exist',min_frequency=m))
        a,b=backoff(tr,te,m); tr2,te2=tr.copy(),te.copy(); tr2['M'],te2['M']=a,b
        r[f'rare->Make m={m}']=fit_eval(tr2,te2,OneHotEncoder(handle_unknown='ignore'))
    rows.append(r)
df=pd.DataFrame(rows).groupby('n').mean()
pd.set_option('display.width',250)
print(f"alpha={ALPHA} make={USE_MAKE}  (test MAPE, lower is better)"); print(df.round(3).to_string())
