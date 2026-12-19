"""Offline replay with an optional, explicitly invoked localhost agent."""
import agent
from http.client import HTTPException
from collections import Counter
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import json, sqlite3, sys, time

ROOT=Path(__file__).resolve().parent
from sample import generate
config = Path(__file__).resolve().parent / '.local-path'
args = [a for a in sys.argv[1:] if not a.startswith('--')]
if '--mcp-demo' in sys.argv:
    from tempfile import TemporaryDirectory
    sandbox = TemporaryDirectory()
    demo = True
    SOURCE = generate(Path(sandbox.name))
else:
    location = args[0] if args else (config.read_text('utf-8-sig').strip() if config.exists() else '')
    demo = not location or '--demo' in sys.argv
    SOURCE = generate(ROOT/".demo") if demo else Path(location)
DB=(SOURCE/'nl2sql.db').resolve().as_uri()+'?mode=ro'
PAGE=ROOT/('QueryLab-demo.html' if '--demo' in sys.argv else 'QueryLab.html')
TABLES={'customer','orders','region','product','order_item'}
ALLOWED={'count','sum','avg','min','max','round','abs','coalesce','nullif','ifnull','strftime',
         'date','datetime','substr','length','lower','upper','cast','lag','lead','rank',
         'dense_rank','row_number','group_concat','like','replace','julianday','printf','iif','total'}


def authorize(action,arg,fn,db,trigger):
    permit=(action==sqlite3.SQLITE_SELECT
            or (action==sqlite3.SQLITE_READ and arg in TABLES)
            or (action==sqlite3.SQLITE_FUNCTION and fn.lower() in ALLOWED))
    return sqlite3.SQLITE_OK if permit else sqlite3.SQLITE_DENY


def run(sql, db_uri=DB):
    if not isinstance(sql,str) or not sql.strip().lower().startswith(('select','with')) or len(sql)>5000:
        raise ValueError('仅接受 5000 字符以内的查询')
    with closing(sqlite3.connect(db_uri,uri=True)) as db:
        db.execute('PRAGMA query_only=ON')
        db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH,100000)
        db.setlimit(sqlite3.SQLITE_LIMIT_COLUMN,48)
        db.set_authorizer(authorize)
        end=time.monotonic()+2
        db.set_progress_handler(lambda: int(time.monotonic()>end),2000)
        cur=db.execute(sql)
        rows=cur.fetchmany(1001)
        if len(rows)>1000:
            raise ValueError('超过 1000 行，请缩小范围')
        return [c[0] for c in cur.description],rows


def compare(query,expected,db_uri=DB):
    keys,rows=run(query,db_uri)
    labels,gold=expected
    def bag(values):
        return Counter(tuple(round(x,6) if isinstance(x,float) else x for x in row) for row in values)
    p,g=bag(rows),bag(gold)
    match=len(keys)==len(labels) and p==g
    return dict(cols=keys,rows=rows[:8],size=len(rows),match=match,
                extra=list((p-g).elements())[:4],missing=list((g-p).elements())[:4])


def build():
    raw=json.loads((SOURCE/'results.json').read_text('utf8'))
    cases={}
    for group,items in raw['detail'].items():
        for item in items:
            qid=item['id']
            if qid not in cases:
                cols,rows=run(item['gold_sql'])
                cases[qid]=dict(id=qid,question=item['question'],level=item['level'],sql=item['gold_sql'],
                                cols=cols,rows=rows[:8],size=len(rows),plans={})
                answers[qid]=(cols,rows)
            case=cases[qid]
            assert case['sql']==item['gold_sql'] and case['question']==item['question'] and group not in case['plans']
            case['plans'][group]=dict(sql=item['pred_sql'],old=item['correct'],elapsed=item['elapsed'],
                                       calls=item['calls'],**compare(item['pred_sql'],answers[qid]))
    assert len(cases)>0 and all(set(c['plans'])=={'A','B','C'} for c in cases.values())
    for k in 'ABC':
        plans=[c['plans'][k] for c in cases.values()]
        print(k,'replayed',len(plans),'historical',sum(p['old'] for p in plans),
              'strict',sum(p['match'] for p in plans),'changed',[c['id'] for c in cases.values()
              if c['plans'][k]['match']!=c['plans'][k]['old']])
    payload=json.dumps(list(cases.values()),ensure_ascii=False,allow_nan=False).replace('<',r'\u003c')
    html=(ROOT/'page.html').read_text('utf8').replace('/*DATA*/',payload)
    if demo: html=html.replace('历史 SQL 回放','模拟 SQL 回放').replace('原记录','模拟记录')
    PAGE.write_text(html,encoding='utf8')


class Handler(BaseHTTPRequestHandler):
    def send_data(self,code,content,mime):
        self.send_response(code)
        self.send_header('Content-Type',mime+'; charset=utf-8')
        self.send_header('Content-Length',str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self):
        if self.path!='/':
            return self.send_error(404)
        self.send_data(200,PAGE.read_bytes(),'text/html')

    def do_POST(self):
        if self.path not in ('/check','/agent') or self.headers.get('Origin')!='http://127.0.0.1:8767':
            return self.send_error(403)
        try:
            n=int(self.headers.get('Content-Length','0'))
            if not 0<n<=24000:
                raise ValueError('请求长度超限')
            req=json.loads(self.rfile.read(n))
            if self.path=='/agent':
                result=agent.solve(req['question'],agent.schema(DB,TABLES),run)
            else:
                result=compare(req['sql'],answers[req['id']])
            self.send_data(200,json.dumps(result,allow_nan=False).encode(),'application/json')
        except (OSError,HTTPException):
            self.send_data(503,json.dumps({'error':'请检查本机 1234 端口的 LM Studio 服务、模型及响应时间'}).encode(),'application/json')
        except (KeyError,ValueError,TypeError,sqlite3.Error) as exc:
            self.send_data(400,json.dumps({'error':str(exc)}).encode(),'application/json')


answers={}
if __name__=='__main__':
    build()
    if '--serve' in sys.argv:
        with ThreadingHTTPServer(('127.0.0.1',8767),Handler) as server:
            print('Open http://127.0.0.1:8767/   Ctrl+C to stop',flush=True)
            server.serve_forever()
