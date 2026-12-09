"""SFT: supports 'prompt,completion' OR 'instruction,input,output' CSV headers.
Usage: python prepare_sft_examples.py --input data/general_training_pool.csv --run B
"""
import argparse
from prepare_common import read_csv,write_split,require
p=argparse.ArgumentParser();p.add_argument('--input',required=True);p.add_argument('--run',choices=['A','B'],default='A');p.add_argument('--output-dir',default='prepared');p.add_argument('--seed',type=int,default=42)
a=p.parse_args();rows=read_csv(a.input);records=[]
for i,r in enumerate(rows,2):
    if 'prompt' in r and 'completion' in r:
        require(r,['prompt','completion'],i)
        prompt,completion=r['prompt'].strip(),r['completion'].strip()
    else:
        require(r,['instruction','output'],i)
        prompt=r['instruction'].strip()
        if str(r.get('input','') or '').strip(): prompt+='\n'+r['input'].strip()
        completion=r['output'].strip()
    records.append({'prompt':prompt,'completion':completion})
write_split(records,a.output_dir,'sft',a.run,a.seed)
