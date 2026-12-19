from pathlib import Path
import gzip,base64,json,re,math
from collections import Counter
ROOT=Path(__file__).resolve().parent
PUBLIC=ROOT/'public'
META=json.loads((PUBLIC/'model-meta.json').read_text())
MODEL=json.loads(gzip.decompress(base64.b64decode(''.join((PUBLIC/f'model-{i}.txt').read_text() for i in range(META['parts'])))))
VOCAB={v:i for i,v in enumerate(MODEL['vocab'])}
W=base64.b64decode(MODEL['weights'])
RISK=re.compile(r"\b(stolen|scam|fraud|unauthori[sz]ed|hacked|not mine|someone else|never authori[sz]ed|lost (my |the )?card|never made|did not authori[sz]e|didn't authori[sz]e|do not recognize|don't recogni[sz]e)\b",re.I)
def classify(text,threshold):
    words=re.findall(r'[a-z0-9]+',text.lower())[:200];s=' '.join(words)
    features=['w:'+w for w in words]+['b:'+a+' '+b for a,b in zip(words,words[1:])]+['c:'+s[i:i+n] for n in (3,4) for i in range(len(s)-n+1)]
    counts=Counter(VOCAB[f] for f in features if f in VOCAB)
    pairs=[(i,c*MODEL['idf'][i]) for i,c in counts.items()]
    norm=math.sqrt(sum(v*v for _,v in pairs)) or 1
    n=len(VOCAB)
    def signed(v):return v if v<128 else v-256
    logits=[(b+sum(v*signed(W[j*n+i])*MODEL['scale']/norm for i,v in pairs))/MODEL['temp'] for j,b in enumerate(MODEL['bias'])]
    e=[math.exp(x-max(logits)) for x in logits];total=sum(e)
    ranked=sorted([{'label':label,'confidence':v/total} for label,v in zip(MODEL['labels'],e)],key=lambda r:-r['confidence'])
    urgent=bool(RISK.search(text)); confidence=ranked[0]['confidence'];review=urgent or not pairs or confidence<threshold
    return {'ranked':ranked[:5],'route':'human_review' if review else ranked[0]['label'],'urgent':urgent,'confidence':confidence,'reason':'Potential account-security issue' if urgent else 'Low model confidence or no known features' if review else 'Confidence passes selected threshold'}
