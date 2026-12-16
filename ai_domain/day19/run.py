import time
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay
from src.sentiment import generate_data, train_and_evaluate, load_config

def main():
    cfg=load_config()
    start=time.perf_counter()
    df=generate_data(cfg["n_records"],cfg["random_state"])
    model,metrics,actual,pred,cm,labels=train_and_evaluate(
        df,cfg["test_size"],cfg["random_state"],cfg["model"],cfg["max_features"])
    elapsed=time.perf_counter()-start
    Path("outputs").mkdir(exist_ok=True)
    pd.DataFrame([metrics|{"records":len(df),"runtime_seconds":round(elapsed,3)}]).to_csv("outputs/metrics.csv",index=False)
    ConfusionMatrixDisplay(confusion_matrix=cm,display_labels=labels).plot(values_format="d")
    plt.title("Food Delivery Review Sentiment")
    plt.tight_layout()
    plt.savefig("outputs/confusion_matrix.png",dpi=150)
    print("Records:",len(df),"\nMetrics:",metrics,f"\nRuntime: {elapsed:.2f}s")
    print("Example:",model.predict(["The delivery was quick and the food was great"])[0])

if __name__=="__main__":
    main()
