"""DPO: requires meaningful human-inspected chosen/rejected pairs.
Usage: python prepare_dpo_examples.py --input data/my_preferences.csv --run A
CSV columns: prompt,chosen,rejected. Does NOT fabricate preference pairs.
"""
import argparse
from prepare_common import read_csv,write_split,require
p=argparse.ArgumentParser();p.add_argument('--input',required=True);p.add_argument('--run',choices=['A','B'],default='A');p.add_argument('--output-dir',default='prepared');p.add_argument('--seed',type=int,default=42)
a=p.parse_args();records=[]
for i,r in enumerate(read_csv(a.input),2):
    require(r,['prompt','chosen','rejected'],i)
    if r['chosen'].strip()==r['rejected'].strip(): raise ValueError(f'Row {i}: chosen and rejected identical')
    records.append({k:r[k].strip() for k in ('prompt','chosen','rejected')})
write_split(records,a.output_dir,'dpo',a.run,a.seed)
