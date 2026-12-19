"""Compare two transaction reconciliation policies on a fictional event stream."""
import sqlite3
import random
from collections import Counter

def evaluate(seed=27):
    rng=random.Random(seed)
    db=sqlite3.connect(':memory:')
    db.execute('create table events(event_id, order_id, amount_cents, kind, ts)')
    events=[]
    truth={}
    for order in range(1000):
        value=rng.randint(1,50000)
        t=rng.randrange(100000)
        kind=rng.choices(['clean','retry','double','partial','late'],[65,15,5,10,5])[0]
        truth[order]=kind
        capture=(2*order,order,value,'capture',t)
        events.append(capture)
        if kind=='retry':
            events.append(capture)
        if kind in ('double','late','partial'):
            events.append((2*order+1,order,value//2 if kind=='partial' else value,
                           'capture',t+(900 if kind=='late' else 30)))
    rng.shuffle(events)
    db.executemany('insert into events values(?,?,?,?,?)',events)
    for name,source in [('raw','events'),('deduplicated','(select distinct * from events)')]:
        # Only fixed internal query variants. IDs identify immutable events.
        hits={r[0] for r in db.execute(f"""
        with ranked as (
          select *, lag(ts) over (
            partition by order_id, amount_cents order by ts,event_id
          ) as prev from {source} where kind='capture'
        ) select distinct order_id from ranked where ts-prev <= 120""")}
        target={k for k,v in truth.items() if v in ('double','late')}
        print(name, 'true positives',len(hits&target),'false positives',len(hits-target),
              'missed',len(target-hits),Counter(truth[k] for k in hits-target))
        assert hits=={k for k,v in truth.items() if v=='double' or (v=='retry' and name=='raw')}
    db.close()

if __name__=='__main__':
    evaluate()
