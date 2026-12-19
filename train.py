"""Export a character n-gram logistic model for local browser inference."""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
import json
import numpy as np

def load(path):
    rows = [line.strip().split('|') for line in open(path) if line.strip()]
    return zip(*[(s, label) for label,*samples in rows for s in samples])

x,y = load('train.txt')
t,z = load('holdout.txt')
assert not set(x) & set(t)
v = TfidfVectorizer(analyzer='char',ngram_range=(3,5),min_df=2)
m = LogisticRegression(C=6).fit(v.fit_transform(x),y)
p = m.predict_proba(v.transform(t))
labels = m.classes_
pred = labels[p.argmax(1)]
model = dict(labels=labels.tolist(), bias=m.intercept_.tolist(),
             weights={s:[v.idf_[i],*m.coef_[:,i]] for s,i in v.vocabulary_.items()},
             cases=list(zip(t,z)))
open('model.js','w').write('const model='+json.dumps(model)+';')
print('Macro F1', round(f1_score(z,pred,average='macro'),3))
for s,a,b in zip(t,z,pred):
    if a!=b: print(s,a,b)
