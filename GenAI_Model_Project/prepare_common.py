"""Simple CSV-to-JSONL conversion functions. Training examples must be reviewed by students."""
import csv, json, random
from pathlib import Path

def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def require(row, fields, number):
    for field in fields:
        if not str(row.get(field, "") or "").strip():
            raise ValueError(f"Source row {number}: missing required '{field}'.")

def write_split(records, out_dir, method, run_id, seed=42, val_fraction=0.2):
    if len(records)<5: raise ValueError("At least 5 valid examples required for a train/validation split.")
    # Remove exact duplicate examples before splitting; track count for audit.
    original_count=len(records)
    unique={json.dumps(r,sort_keys=True,ensure_ascii=False): r for r in records}
    records=list(unique.values())
    print(f"Removed {original_count-len(records)} exact duplicate example(s).")
    if len(records)<5: raise ValueError("Too few distinct examples after deduplication.")
    rng=random.Random(seed)
    rng.shuffle(records)
    nval=max(1,round(len(records)*val_fraction))
    val,train=records[:nval],records[nval:]
    seen=set()
    for group,items in (("train",train),("validation",val)):
        for row in items:
            key=json.dumps(row,sort_keys=True,ensure_ascii=False)
            if key in seen: raise ValueError("Duplicate exact training record across splits; clean source first.")
            seen.add(key)
    dest=Path(out_dir);dest.mkdir(parents=True,exist_ok=True)
    for group,items in (("train",train),("validation",val)):
        file=dest/f"{method}_{run_id}_{group}.jsonl"
        with file.open("w",encoding="utf-8") as f:
            for record in items: f.write(json.dumps(record,ensure_ascii=False)+"\n")
        print(f"Saved {len(items)} records -> {file}")
    print("IMPORTANT: audit at least 15 prepared examples; check source/product leakage against evaluation.")
