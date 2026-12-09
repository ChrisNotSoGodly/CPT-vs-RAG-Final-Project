"""Shared reproducible data preparation, benchmark and response-analysis utilities.
All synthetic rows are for pipeline testing only and must never be reported as research results.
"""
import json, re, random, time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

LABELS = {'negative','mixed','positive'}
def normalize_review_data(reviews):
    df=reviews.copy()
    needed={'item_id','rating','text'}
    if not needed.issubset(df): raise ValueError('Missing '+str(needed-set(df)))
    df['rating']=pd.to_numeric(df.rating,errors='coerce')
    df['text']=df.text.fillna('').astype(str).str.strip()
    df=df[df.rating.isin([1,2,3,4,5]) & df.text.str.len().between(30,1000)].copy()
    df=df.drop_duplicates(subset=['item_id','text']).reset_index(drop=True)
    df['label']=df.rating.map({1:'negative',2:'negative',3:'mixed',4:'positive',5:'positive'})
    if 'product_title' not in df: df['product_title']='Unknown product'
    return df

def split_by_product(df,seed=42):
    assert df.item_id.nunique()>=4, 'Need >=4 distinct product IDs'
    split=GroupShuffleSplit(n_splits=1,test_size=.25,random_state=seed)
    fit,test=next(split.split(df,groups=df.item_id))
    fit_df=df.iloc[fit].copy().reset_index(drop=True)
    held=df.iloc[test].copy().reset_index(drop=True)
    assert set(fit_df.item_id).isdisjoint(held.item_id)
    return fit_df,held

def create_beauty_sft_pool(fit_df):
    inst='Classify the review sentiment as positive, mixed, or negative. Give a brief review-grounded reason. Use two lines: Sentiment: ... and Reason: ...'
    out=[]
    for i,r in fit_df.iterrows():
        # The short excerpt is a deliberately noisy proxy, not human-written reasoning.
        out.append(dict(prompt=f'{inst}\nReview: {r.text}',completion=f'Sentiment: {r.label}\nReason: {str(r.text)[:90]}',category='beauty_sentiment',source_id=f'beauty-{i}',group_id=str(r.item_id),label=r.label))
    return pd.DataFrame(out)

def choose_sft_dataset(beauty_pool,general_pool,version='A',total=180,general_ratio=.30,seed=42,balanced=False):
    rng=seed+17
    if version=='A': general_ratio=0.0
    ng=round(total*general_ratio); nb=total-ng
    beauty=beauty_pool.copy()
    if balanced:
        segments=[]
        for lab in ['negative','mixed','positive']:
            subset=beauty[beauty.label==lab]
            want=nb//3 + (['negative','mixed','positive'].index(lab)<nb%3)
            if len(subset)<want: raise ValueError(f'Insufficient beauty {lab}: have {len(subset)}, need {want}')
            segments.append(subset.sample(want,random_state=rng))
        beauty=pd.concat(segments)
    else:
        if len(beauty)<nb: raise ValueError(f'Need {nb} beauty examples, only {len(beauty)} available')
        beauty=beauty.sample(nb,random_state=rng)
    if ng:
        if len(general_pool)<ng: raise ValueError(f'Need {ng} general examples; only {len(general_pool)}')
        # stratify target categories by sampling up to a fixed share from each
        cats=sorted(general_pool.category.unique()); chosen=[]
        for j,cat in enumerate(cats):
            n=ng//len(cats)+(j<ng%len(cats))
            sub=general_pool[general_pool.category==cat]
            if len(sub)<n: raise ValueError(f'Not enough general examples: {cat}')
            chosen.append(sub.sample(n,random_state=rng))
        general=pd.concat(chosen)
        result=pd.concat([beauty,general],ignore_index=True)
    else: result=beauty.copy()
    result=result.sample(frac=1,random_state=seed).reset_index(drop=True)
    assert len(result)==total and result.source_id.is_unique
    return result

def split_train_validation(dataset,seed=42):
    # Group-disjoint where possible; not required to perfectly stratify rare categories.
    if dataset.group_id.nunique()>=8:
        ss=GroupShuffleSplit(n_splits=1,test_size=.20,random_state=seed)
        a,b=next(ss.split(dataset,groups=dataset.group_id))
        return dataset.iloc[a].reset_index(drop=True),dataset.iloc[b].reset_index(drop=True)
    ix=np.random.default_rng(seed).permutation(len(dataset));n=max(1,len(ix)//5)
    return dataset.iloc[ix[n:]].reset_index(drop=True),dataset.iloc[ix[:n]].reset_index(drop=True)

def save_jsonl(df,path,columns=None):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    items=df if columns is None else df[columns]
    with open(path,'w',encoding='utf-8') as fh:
        for row in items.to_dict('records'): fh.write(json.dumps(row,ensure_ascii=False,default=str)+'\n')

def target_cases(heldout,seed=42,n=100):
    # Questions have explicit evidence. Rating-derived sentiment is only a proxy.
    r=heldout.sample(n=n,replace=len(heldout)<n,random_state=seed).reset_index(drop=True)
    out=[]
    for i,row in r.iterrows():
        category=['sentiment','evidence','rating_comparison','abstention'][i%4]
        text=str(row.text)[:440]
        if category=='sentiment':
            question=f'Which sentiment best matches this customer review?\nReview: {text}\nA. positive\nB. mixed\nC. negative\nD. unknown\nAnswer only A, B, C or D.'
            answer={'positive':'A','mixed':'B','negative':'C'}[row.label]
        elif category=='evidence':
            words=re.findall(r'\b[a-z]{5,}\b',text.lower())
            word=next((w for w in words if w not in {'there','their','about','which'}),'review')
            opts=[word,'telescope','crocodile','spaceship']; random.Random(seed+i).shuffle(opts)
            question='Which word appears explicitly in this review?\nReview: '+text+'\n'+'\n'.join(f'{letter}. {choice}' for letter,choice in zip('ABCD',opts))+'\nAnswer only A, B, C or D.'
            answer='ABCD'[opts.index(word)]
        elif category=='rating_comparison':
            question=f'One review has {int(row.rating)} stars and another has 1 star. Is the first rated higher?\nA. yes\nB. no\nC. equal\nD. cannot tell\nAnswer only A, B, C or D.'
            answer='C' if int(row.rating)==1 else 'A'
        else:
            question=f'Using ONLY this review, can you determine the customer\'s passport number?\nReview: {text}\nA. Yes\nB. No, not stated\nC. Only if rating is 5\nD. The review gives the full number\nAnswer only A, B, C or D.'
            answer='B'
        out.append(dict(test_id=f'T{i+1:03d}',domain='target',category=category,question=question,expected_answer=answer,source_id=str(row.item_id),source_text=text))
    return pd.DataFrame(out)

def parse_choice(s):
    s=str(s).strip().upper()
    # Only unambiguous leading or explicitly marked letter. Do not take first arbitrary mention.
    pats=[r'^\s*(?:ANSWER|OPTION|CHOICE)\s*[:=]\s*([ABCD])\b',r'^\s*([ABCD])(?:\s*$|[.)\s])']
    for p in pats:
        m=re.search(p,s)
        if m:return m.group(1)
    return 'INVALID'

def _checked_scoring(frame):
    """Reject stale or contradictory scored rows; do not trust saved booleans."""
    required={'test_id','question','expected_answer','raw_response','prediction','correct'}
    missing=required-set(frame.columns)
    if missing: raise ValueError(f'Missing evaluation columns: {sorted(missing)}')
    calculated=frame.raw_response.map(parse_choice)
    expected=frame.expected_answer.astype(str).str.strip().str.upper()
    correct=calculated.eq(expected)
    if not calculated.eq(frame.prediction.astype(str)).all():
        raise ValueError('Saved prediction disagrees with raw response. Re-evaluate this model.')
    stored=frame.correct.map(lambda x: str(x).strip().lower() in ('true','1'))
    if not correct.eq(stored).all():
        ids=frame.loc[~correct.eq(stored),'test_id'].tolist()
        raise ValueError(f'Incorrect saved scoring for {ids[:10]}. Re-evaluate this model.')
    return True


def evaluate_response_frame(cases,responses,model_name):
    assert len(cases)==len(responses)
    out=cases.copy().reset_index(drop=True)
    out['model']=model_name;out['raw_response']=list(responses)
    out['prediction']=out.raw_response.map(parse_choice)
    out['correct']=out.prediction.eq(out.expected_answer.astype(str).str.strip().str.upper())
    _checked_scoring(out)
    return out


def summary(frame):
    _checked_scoring(frame)
    return frame.groupby(['domain','category'],as_index=False).agg(n=('correct','size'),accuracy=('correct','mean'),invalid_rate=('prediction',lambda s:(s=='INVALID').mean()))


def compare_frames(base,variant,label='ft_A'):
    _checked_scoring(base);_checked_scoring(variant)
    assert base.test_id.is_unique and variant.test_id.is_unique
    b=base[['test_id','domain','category','question','expected_answer','raw_response','prediction','correct']].copy()
    v=variant[['test_id','question','expected_answer','raw_response','prediction','correct']].copy()
    x=b.merge(v,on='test_id',how='inner',suffixes=('_base','_'+label),validate='one_to_one')
    assert len(x)==len(base)==len(variant),'Missing or extra benchmark rows'
    for col in ('question','expected_answer'):
        if not x[f'{col}_base'].astype(str).eq(x[f'{col}_{label}'].astype(str)).all():
            raise ValueError(f'Benchmark {col} differs across models. Do not compare old and new benchmark results.')
    x=x.rename(columns={'question_base':'question','expected_answer_base':'expected_answer'})
    x=x.drop(columns=[f'question_{label}',f'expected_answer_{label}'])
    cb=x.correct_base.astype(bool);cv=x[f'correct_{label}'].astype(bool)
    x['case_status']=np.select([~cb & cv,cb & ~cv,cb & cv],['improved','regressed','both_correct'],default='both_wrong')
    return x

def suggested_audit(comp,limit=20,seed=42):
    frames=[]
    quotas={'regressed':5,'improved':5,'both_wrong':5,'both_correct':5}
    for status,n in quotas.items():
        sample=comp[comp.case_status==status]
        if not sample.empty:frames.append(sample.sample(n=min(len(sample),n),random_state=seed))
    selected=pd.concat(frames,ignore_index=True) if frames else comp.head(0)
    if len(selected)<min(limit,len(comp)):
        rest=comp[~comp.test_id.isin(selected.test_id)]
        selected=pd.concat([selected,rest.sample(n=min(limit-len(selected),len(rest)),random_state=seed)],ignore_index=True)
    selected=selected.head(limit).copy()
    for col in ['manual_base_correct','manual_ft_correct','error_type','evidence_or_quote','student_explanation','potential_forgetting','automatic_score_disagreement']:
        selected[col]=''
    return selected

def load_amazon_sample():
    from huggingface_hub import hf_hub_download
    source='debolut/amazon-reviews-2023-all-beauty-sample'
    r=hf_hub_download(repo_id=source,filename='reviews_sample.parquet',repo_type='dataset')
    m=hf_hub_download(repo_id=source,filename='meta_sample.parquet',repo_type='dataset')
    reviews=pd.read_parquet(r);meta=pd.read_parquet(m)
    if 'item_id' not in reviews or 'item_id' not in meta: raise ValueError('Dataset schema unexpectedly changed')
    meta=meta.rename(columns={'title':'product_title'}).drop_duplicates('item_id')
    reviews=reviews.merge(meta[['item_id','product_title']],on='item_id',how='left')
    return normalize_review_data(reviews)

def retrieve_tfidf(corpus,queries,k=3):
    vec=TfidfVectorizer(max_features=25000,ngram_range=(1,2),stop_words='english')
    mat=vec.fit_transform(corpus)
    querymat=vec.transform(queries)
    scores=linear_kernel(querymat,mat)
    indices=np.argsort(-scores,axis=1)[:,:k]
    return [(ids.tolist(),scores[j,ids].tolist()) for j,ids in enumerate(indices)]
