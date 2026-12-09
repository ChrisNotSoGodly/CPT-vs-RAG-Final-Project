"""CPT: natural prose text, NOT Q&A by default.
Usage: python prepare_cpt_examples.py --input data/my_prose.csv --column text --run A
Input may contain text, body, content, or another named ordinary-text column.
For a general-purpose prose pool, collect licensed passages first.
"""
import argparse
from prepare_common import read_csv,write_split,require
p=argparse.ArgumentParser();p.add_argument('--input',required=True);p.add_argument('--column',default='text');p.add_argument('--run',choices=['A','B'],default='A');p.add_argument('--output-dir',default='prepared');p.add_argument('--seed',type=int,default=42)
a=p.parse_args();rows=read_csv(a.input)
records=[]
for i,r in enumerate(rows,2):
    require(r,[a.column],i)
    t=r[a.column].strip()
    if len(t)>=30: records.append({'text':t})
write_split(records,a.output_dir,'cpt',a.run,a.seed)
