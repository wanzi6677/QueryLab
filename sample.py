"""Synthetic examples, not model calls or course records."""
import sqlite3,json
from contextlib import closing


def generate(folder):
    folder.mkdir(exist_ok=True)
    with closing(sqlite3.connect(folder/'nl2sql.db')) as db, db:
        db.executescript("""
          CREATE TABLE IF NOT EXISTS orders(id PRIMARY KEY,status,amount);
          INSERT OR IGNORE INTO orders VALUES (1,'已退款',80),(2,'已支付',90),(3,'已支付',90);
        """)
    cases=[
        ('L1','共有几笔订单？','COUNT(*)','COUNT(*)','COUNT(*)'),
        ('L2','已支付订单的总金额是多少？',"SUM(amount) WHERE status='已支付'","SUM(amount)","SUM(DISTINCT amount) WHERE status='已支付'"),
        ('L3','已退款笔数占比是多少？请返回 0 到 1 的比值。',"AVG(status='已退款')","100*AVG(status='已退款')","AVG(status='已退款')")]
    detail={k:[] for k in 'ABC'}
    def query(expr):
        a,_,b=expr.partition(' WHERE ')
        return 'SELECT '+a+' FROM orders'+(' WHERE '+b if b else '')
    for i,(level,text,gold,a,b) in enumerate(cases,1):
        for k,expr in zip('ABC',[a,b,gold]):
            detail[k].append(dict(id=f'Q{i:02}',level=level,question=text,gold_sql=query(gold),
                             pred_sql=query(expr),correct=expr==gold,elapsed=0,calls=0))
    (folder/'results.json').write_text(json.dumps({'detail':detail}),encoding='utf8')
    return folder
