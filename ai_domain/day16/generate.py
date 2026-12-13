import csv, json, time
from pathlib import Path
from catalogue import create_catalogue, make_prompt

def main():
    from transformers import pipeline, set_seed
    cfg=json.loads(Path("config.json").read_text(encoding="utf-8"))
    for key in ("record_count","generation_records","batch_size","max_new_tokens"):
        if not isinstance(cfg[key],int) or cfg[key] <= 0: raise ValueError(f"{key} must be positive")
    if cfg["generation_records"] > cfg["record_count"]: raise ValueError("generation_records cannot exceed record_count")
    set_seed(cfg["seed"])
    source=Path(cfg["input_file"])
    create_catalogue(source,cfg["record_count"],cfg["seed"])
    with source.open(newline="",encoding="utf-8") as f: rows=list(csv.DictReader(f))
    start=time.perf_counter()
    generator=pipeline("text-generation",model=cfg["model_name"],device=-1)
    prompts=[make_prompt(row) for row in rows[:cfg["generation_records"]]]
    descriptions=[]
    for i in range(0,len(prompts),cfg["batch_size"]):
        batch=prompts[i:i+cfg["batch_size"]]
        outputs=generator(batch,max_new_tokens=cfg["max_new_tokens"],do_sample=False,
                          truncation=True,pad_token_id=generator.tokenizer.eos_token_id)
        for prompt,result in zip(batch,outputs):
            full=result[0]["generated_text"]
            descriptions.append(full[len(prompt):].strip() if full.startswith(prompt) else full)
    seconds=time.perf_counter()-start
    out=Path(cfg["output_dir"]); out.mkdir(parents=True,exist_ok=True)
    with (out/"generated_descriptions.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=["product_id","name","generated_description"]); writer.writeheader()
        for row,desc in zip(rows,descriptions):
            writer.writerow({"product_id":row["product_id"],"name":row["name"],"generated_description":desc})
    metrics={"catalogue_records_processed":len(rows),"descriptions_generated":len(descriptions),
             "model":cfg["model_name"],"generation_seconds":round(seconds,2)}
    (out/"run_metrics.json").write_text(json.dumps(metrics,indent=2),encoding="utf-8")
    print(json.dumps(metrics,indent=2))

if __name__=="__main__": main()
