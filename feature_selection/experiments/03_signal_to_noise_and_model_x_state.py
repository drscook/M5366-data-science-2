import pandas as pd, numpy as np, warnings
warnings.filterwarnings("ignore")
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_percentage_error as mape
raw=pd.read_csv('data/dataTrain_carListings.zip', compression='zip'); raw['State']=raw.State.str.strip()
raw=raw.sample(60000,random_state=42).reset_index(drop=True)
raw['Age']=2018-raw.Year; raw['LogMileage']=np.log1p(raw.Mileage)
raw['MS']=raw.Model+"|"+raw.State; raw['MkS']=raw.Make+"|"+raw.State
train,test=train_test_split(raw,test_size=.2,random_state=0)
# signal-to-noise of Model: residual of log price on age+mileage, between-model SD vs within
from sklearn.linear_model import LinearRegression as LR
r=np.log(train.Price)-LR().fit(train[['Age','LogMileage']],np.log(train.Price)).predict(train[['Age','LogMileage']])
g=pd.Series(r.values,index=train.index).groupby(train.Model)
within=np.sqrt((g.var(ddof=1)*(g.size()-1)).sum()/(g.size()-1).sum())
tau=np.sqrt(max(g.mean().var()-(within**2/g.size()).mean(),0))
print(f"Model: between-level SD tau={tau:.3f}, within-level SD sigma={within:.3f}; trust weight for a 1-row level = {tau**2/(tau**2+within**2):.2f}")
gs=pd.Series(r.values,index=train.index).groupby(train.State)
w2=np.sqrt((gs.var(ddof=1)*(gs.size()-1)).sum()/(gs.size()-1).sum()); t2=np.sqrt(max(gs.mean().var()-(w2**2/gs.size()).mean(),0))
print(f"State: tau={t2:.3f}, sigma={w2:.3f}")
print("Model|State levels:", train.MS.nunique(), " median rows/level:", train.MS.value_counts().median())
def ev(tr,te,extra,alpha):
    parts=[('n',StandardScaler(),['Age','LogMileage']),('m',OneHotEncoder(handle_unknown='ignore'),['Model'])]+extra
    m=TransformedTargetRegressor(Pipeline([('p',ColumnTransformer(parts)),('r',Ridge(alpha))]),func=np.log,inverse_func=np.exp)
    m.fit(tr,tr.Price.astype(float)); return mape(te.Price,m.predict(te))
rows=[]
for n in [5000,48000]:
  tr=train.sample(n,random_state=0) if n<48000 else train
  for alpha in [1e-6,1.0]:
    rows.append({'n':n,'alpha':alpha,
      'Model only':ev(tr,test,[],alpha),
      '+ State':ev(tr,test,[('s',OneHotEncoder(handle_unknown='ignore'),['State'])],alpha),
      '+ Model|State all':ev(tr,test,[('s',OneHotEncoder(handle_unknown='ignore'),['State']),('ms',OneHotEncoder(handle_unknown='ignore'),['MS'])],alpha),
      '+ Model|State m>=20':ev(tr,test,[('s',OneHotEncoder(handle_unknown='ignore'),['State']),('ms',OneHotEncoder(handle_unknown='infrequent_if_exist',min_frequency=20),['MS'])],alpha),
      '+ Model|State m>=50':ev(tr,test,[('s',OneHotEncoder(handle_unknown='ignore'),['State']),('ms',OneHotEncoder(handle_unknown='infrequent_if_exist',min_frequency=50),['MS'])],alpha)})
pd.set_option('display.width',250); print(pd.DataFrame(rows).round(4).to_string(index=False))
