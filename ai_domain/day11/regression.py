import json, time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

def load_config(path="config.json"):
    p=Path(path)
    if not p.is_file(): raise FileNotFoundError(f"Missing config: {p}")
    c=json.loads(p.read_text(encoding="utf-8"))
    if not 0<float(c["test_size"])<1: raise ValueError("test_size must be between 0 and 1")
    if int(c["synthetic_rows"])<20: raise ValueError("synthetic_rows must be at least 20")
    return c

def create_housing_data(rows=300, seed=42):
    if not isinstance(rows,int) or rows<20: raise ValueError("rows must be an integer >= 20")
    rng=np.random.default_rng(seed)
    area=rng.integers(500,3001,rows); beds=rng.integers(1,6,rows); age=rng.integers(0,41,rows)
    price=45000+area*145+beds*9000-age*1100+rng.normal(0,12000,rows)
    return pd.DataFrame({"area_sqft":area,"bedrooms":beds,"age_years":age,"price":price})

def validate_data(df):
    cols=["area_sqft","bedrooms","age_years","price"]
    if not isinstance(df,pd.DataFrame): raise TypeError("Input must be a pandas DataFrame")
    if any(c not in df.columns for c in cols): raise ValueError("Required columns are missing")
    if df.empty or df[cols].isnull().any().any(): raise ValueError("Dataset is empty or has missing values")
    if not np.isfinite(df[cols].to_numpy(dtype=float)).all(): raise ValueError("Dataset has non-finite values")
    if (df[["area_sqft","bedrooms"]]<=0).any().any() or (df["age_years"]<0).any(): raise ValueError("Invalid feature values")
    return True

def train_model(df,test_size=.2,random_state=42):
    validate_data(df)
    if not 0<float(test_size)<1: raise ValueError("test_size must be between 0 and 1")
    if len(df)<5: raise ValueError("At least five rows are required")
    features=["area_sqft","bedrooms","age_years"]
    Xtr,Xte,ytr,yte=train_test_split(df[features],df["price"],test_size=test_size,random_state=random_state)
    model=LinearRegression()
    start=time.perf_counter(); model.fit(Xtr,ytr); elapsed=time.perf_counter()-start
    pred=model.predict(Xte); mse=mean_squared_error(yte,pred)
    metrics={"mse":float(mse),"rmse":float(np.sqrt(mse)),"r2":float(r2_score(yte,pred)),"training_seconds":float(elapsed)}
    return model,metrics,Xte,yte,pred

def predict_price(model,area_sqft,bedrooms,age_years):
    vals=[area_sqft,bedrooms,age_years]
    if not all(isinstance(v,(int,float)) for v in vals): raise TypeError("Inputs must be numeric")
    if not np.isfinite(vals).all() or area_sqft<=0 or bedrooms<=0 or age_years<0: raise ValueError("Invalid prediction input")
    row=pd.DataFrame([{"area_sqft":area_sqft,"bedrooms":bedrooms,"age_years":age_years}])
    return float(model.predict(row)[0])
