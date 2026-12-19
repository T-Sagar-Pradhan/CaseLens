"""BANKING77 intent benchmark. Reproducible validation split, independent official test."""
import base64, csv, gzip, hashlib, json, re, urllib.request
from pathlib import Path
import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'
OUT=ROOT/'public'
SOURCE='https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/'
def features(text):
    words=re.findall(r"[a-z0-9]+",text.lower())[:200]
    s=' '.join(words)
    return ['w:'+w for w in words]+['b:'+a+' '+b for a,b in zip(words,words[1:])]+['c:'+s[i:i+n] for n in (3,4) for i in range(len(s)-n+1)]
def fetch():
    DATA.mkdir(exist_ok=True)
    for name in ('train.csv','test.csv'):
        p=DATA/name
        if not p.exists():
            with urllib.request.urlopen(SOURCE+name,timeout=60) as r: p.write_bytes(r.read())
        with p.open(encoding='utf8',newline='') as f:
            yield list(csv.DictReader(f))
def probs(logits,temp):
    z=logits/temp
    e=np.exp(z-z.max(axis=1,keepdims=True))
    return e/e.sum(axis=1,keepdims=True)
def main():
    train,test=fetch()
    x=[r['text'] for r in train];y=[r['category'] for r in train]
    tr,va=train_test_split(np.arange(len(x)),test_size=.16,random_state=42,stratify=y)
    vec=TfidfVectorizer(analyzer=features,max_features=6500,min_df=2,dtype=np.float64)
    xt=vec.fit_transform([x[i] for i in tr])
    clf=LinearSVC(C=2,random_state=42,max_iter=10000).fit(xt,[y[i] for i in tr])
    labels=clf.classes_.tolist(); scale=float(np.max(abs(clf.coef_))/127)
    q=np.round(clf.coef_/scale).astype(np.int8);w=q.astype(float)*scale
    def logits(texts):return vec.transform(texts)@w.T+clf.intercept_
    vl=logits([x[i] for i in va]); yi=np.array([labels.index(y[i]) for i in va])
    def nll(temp):return -np.log(probs(vl,temp)[np.arange(len(yi)),yi]+1e-12).mean()
    temp=float(minimize_scalar(nll,bounds=(.05,5),method='bounded').x)
    vp=probs(vl,temp); thresholds=[.35,.45,.55,.65,.75,.85,.95]
    def evaluate(p,truth,t):
        ix=p.argmax(1); accept=p.max(1)>=t
        return {'threshold':t,'routed':int(accept.sum()),'total':len(truth),'errors':int((ix[accept]!=truth[accept]).sum()),'precision':round(float((ix[accept]==truth[accept]).mean()),4) if accept.any() else None,'coverage':round(float(accept.mean()),4)}
    selected=next((t for t in thresholds if (evaluate(vp,yi,t)['precision'] or 0)>=.95),.95)
    tp=probs(logits([r['text'] for r in test]),temp); ty=np.array([labels.index(r['category']) for r in test]);pred=tp.argmax(1)
    matrix=confusion_matrix(ty,pred,labels=np.arange(len(labels)))
    metrics={'train':len(tr),'validation':len(va),'test':len(test),'labels':len(labels),'accuracy':round(float(accuracy_score(ty,pred)),4),'macro_f1':round(float(f1_score(ty,pred,average='macro')),4),'threshold':selected,'tradeoff':[evaluate(tp,ty,t) for t in thresholds],'validation_tradeoff':[evaluate(vp,yi,t) for t in thresholds],'confusions':sorted([{'truth':labels[i],'predicted':labels[j],'count':int(matrix[i,j])} for i in range(len(labels)) for j in range(len(labels)) if i!=j and matrix[i,j]],key=lambda a:-a['count'])[:10],'data_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in DATA.glob('*.csv')}}
    # Store compact int8 weights in a gzip-compressed JSON artifact split into small text chunks.
    vocab=sorted(vec.vocabulary_, key=vec.vocabulary_.get)
    payload={'labels':labels,'vocab':vocab,'idf':vec.idf_.tolist(),'bias':clf.intercept_.tolist(),'scale':scale,'temp':temp,'weights':base64.b64encode(q.tobytes()).decode()}
    binary=base64.b64encode(gzip.compress(json.dumps(payload,separators=(',',':')).encode(),mtime=0)).decode()
    OUT.mkdir(exist_ok=True)
    for p in OUT.glob('model-*.txt'):p.unlink()
    parts=[binary[i:i+50000] for i in range(0,len(binary),50000)]
    for i,chunk in enumerate(parts): (OUT/f'model-{i}.txt').write_text(chunk)
    (OUT/'model-meta.json').write_text(json.dumps({'parts':len(parts),'metrics':metrics},indent=2))
    # A pair list for implementation parity, not additional statistical evaluation.
    (OUT/'parity.json').write_text(json.dumps([{'text':r['text'],'label':labels[int(tp[i].argmax())],'confidence':float(tp[i].max())} for i,r in enumerate(test[:16])],indent=2))
    print(json.dumps(metrics,indent=2))
if __name__=='__main__':main()
