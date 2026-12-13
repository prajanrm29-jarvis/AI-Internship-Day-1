import csv, random
from pathlib import Path
CATEGORIES = ["cotton t-shirt","denim jacket","running shoes","backpack","water bottle","hoodie","desk lamp"]
COLORS = ["black","blue","white","green","grey","red","navy","beige"]
FEATURES = ["lightweight","durable","comfortable","compact","everyday","reusable"]

def create_catalogue(path, count=20000, seed=42):
    if not isinstance(count,int) or count <= 0: raise ValueError("count must be a positive integer")
    rng = random.Random(seed); path = Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("w",newline="",encoding="utf-8") as f:
        writer = csv.DictWriter(f,fieldnames=["product_id","name","category","color","feature","price"])
        writer.writeheader()
        for i in range(1,count+1):
            category=rng.choice(CATEGORIES); color=rng.choice(COLORS)
            writer.writerow({"product_id":f"P{i:05d}","name":f"{color.title()} {category.title()}",
                "category":category,"color":color,"feature":rng.choice(FEATURES),
                "price":round(rng.uniform(199,9999),2)})
    return path

def validate_product(row):
    fields=("product_id","name","category","color","feature","price")
    missing=[k for k in fields if k not in row or str(row[k]).strip()==""]
    if missing: raise ValueError("Missing fields: "+", ".join(missing))
    try: price=float(row["price"])
    except (TypeError,ValueError): raise ValueError("price must be numeric")
    if price < 0: raise ValueError("price cannot be negative")
    return True

def make_prompt(row):
    validate_product(row)
    return (f"Write a concise ecommerce product description. Product: {row['name']}. "
            f"Category: {row['category']}. Color: {row['color']}. "
            f"Feature: {row['feature']}. Price: {row['price']}. Description:")
