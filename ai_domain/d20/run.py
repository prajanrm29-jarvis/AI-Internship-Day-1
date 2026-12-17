import json, time
from pathlib import Path
from data_utils import make_delivery_records, validate_records, build_prompt
from generator import generate_summary, fallback_summary

def main():
    cfg=json.loads(Path("config.json").read_text())
    out=Path(cfg["output_dir"]); out.mkdir(parents=True,exist_ok=True)
    t=time.perf_counter()
    records=make_delivery_records(cfg["record_count"],cfg["random_seed"])
    validate_records(records)
    data_time=time.perf_counter()-t
    records.head(100).to_csv(out/"delivery_records_sample.csv",index=False)
    prompt=build_prompt(records)
    t=time.perf_counter(); used=True
    try:
        summary=generate_summary(prompt,cfg["model_name"],cfg["max_new_tokens"],cfg["temperature"])
    except Exception as exc:
        if not cfg.get("use_fallback_if_model_unavailable",True): raise
        used=False; summary=fallback_summary(prompt)
        print(f"Transformer unavailable; fallback used ({type(exc).__name__}).")
    generation_time=time.perf_counter()-t
    (out/"generated_summary.txt").write_text(summary,encoding="utf-8")
    metrics=(f"Records processed: {len(records)}\nData processing seconds: {data_time:.3f}\n"
             f"Generation seconds: {generation_time:.3f}\nTransformer used: {used}\n")
    (out/"run_metrics.txt").write_text(metrics,encoding="utf-8")
    print(metrics); print("Summary:\n"+summary)

if __name__=="__main__": main()
