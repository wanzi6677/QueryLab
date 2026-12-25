"""Run python check_agent.py --demo [--live] on the synthetic benchmark."""
import json
import sys
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
import lab
import agent
import knowledge

if not lab.demo:
    raise SystemExit("Only synthetic data permitted. Pass --demo.")
tables = agent.schema(lab.DB,lab.TABLES)
assert knowledge.search("退款 金额占比")[0]["source"]=="orders.refund_amount_share"
assert knowledge.search("退款笔数占比")[0]["source"]=="orders.refund_count_share"
for question in ("已支付订单均价","已支付订单 平均金额","平均实收金额"):
    assert [x["source"] for x in knowledge.search(question)]==["orders.paid_average"]
for question in ("平均实收金额和实收金额","实收金额与平均实收金额"):
    assert [x["source"] for x in knowledge.search(question)]==["orders.paid_average","orders.paid_total"]
assert len(knowledge.search("实收金额和支付总额"))==1
print("PASS: nested aliases, independent metrics and duplicate aliases")
assert not knowledge.search("有多少客户")
assert len(knowledge.search("退款金额占比、退款笔数占比、支付总额"))==2


def invoke(name, **args):
    return dict(role="assistant",tool_calls=[dict(id="call",type="function",
                function=dict(name=name,arguments=json.dumps(args)))])


def scripted(*actions):
    steps = iter(actions)
    return agent.solve("已支付订单合计",tables,lab.run,lambda messages, timeout: next(steps))


bad = invoke("run_sql",sql="SELECT bad_column FROM orders")
ok = invoke("run_sql",sql="SELECT SUM(amount) FROM orders WHERE status='已支付'")
finish = dict(role="assistant",content="合计 180")
for raw in ['{"sql":"SELECT 1","sql":"SELECT 2"}','{"sql":',None,[], '{"sql":7}', '{}']:
    malformed = invoke("run_sql")
    malformed["tool_calls"][0]["function"]["arguments"] = raw
    r = agent.solve("订单数量",tables,lambda sql: sys.exit("unexpected SQL execution"),
                    lambda messages,timeout: malformed)
    assert r["status"]=="blocked" and not r["trace"] and r["evidence"] is None
print("PASS: malformed or duplicate arguments blocked before SQL execution")
r = scripted(invoke("describe_table",table="orders"),bad,ok,finish)
assert r["status"]=="answered" and r["evidence"]["rows"]==[(180,)]
assert "error" in r["trace"][1]["output"]
assert set(r["trace"][0]["output"]["status_examples"])=={"已支付","已退款"}
assert scripted(bad,bad)["status"]=="limit"
assert scripted(invoke("drop_table",table="orders"))["status"]=="blocked"
assert scripted(invoke("describe_table",table="sqlite_master"))["status"]=="blocked"
assert scripted(invoke("run_sql",sql="DELETE FROM orders"),finish)["status"]=="incomplete"
assert scripted(finish)["status"]=="incomplete"
assert scripted(*(invoke("run_sql",sql=f"SELECT {i}") for i in range(6)))["status"]=="limit"
print("PASS: scripted recovery, duplicate guard, blocked actions, missing evidence, step budget")

wide = invoke("run_sql",sql="SELECT printf('%0900d',1) AS label FROM orders")
r = scripted(wide,finish)
assert r["status"]=="answered" and r["evidence"]["total"]==3
assert r["evidence"]["rows"]==[("1".zfill(900),)]*2
assert len(json.dumps(r["evidence"],ensure_ascii=False))<=2200
huge = invoke("run_sql",sql="SELECT printf('%03000d',1) AS label")
r = scripted(huge,ok,finish)
assert "error" in r["trace"][0]["output"] and r["evidence"]["rows"]==[(180,)]
assert scripted(ok,huge,finish)["status"]=="incomplete"
print("PASS: bounded whole-row previews and oversized result recovery")

integer = invoke("run_sql",sql="SELECT 80/260")
decimal = invoke("run_sql",sql="SELECT 80*1.0/260")
r = scripted(integer,decimal,dict(role="assistant",content="约 0.308"))
assert r["trace"][0]["output"]["rows"]==[(0,)] and "warning" in r["trace"][0]["output"]
assert "warning" not in r["evidence"] and r["evidence"]["rows"]==[(80/260,)]
assert "warning" not in scripted(ok,finish)["evidence"]
print("PASS: integer division advisory preserves evidence and allows a corrected query")

def replay(sql, gold, uri):
    expected = lab.run(gold,uri)
    try:
        return lab.compare(sql,expected,uri)["match"]
    except (ValueError,sqlite3.Error):
        return False


def benchmark(uri):
    items=json.loads((lab.SOURCE/"results.json").read_text("utf8"))["detail"]["A"]
    gold = items[0]["gold_sql"]
    assert replay("SELECT 3",gold,lab.DB) and not replay("SELECT 3",gold,uri)
    assert not replay("SELECT bad_column FROM orders",gold,uri)
    for item,expected in zip(items,[5,170,0.4],strict=True):
        assert lab.run(item["gold_sql"],uri)[1]==[(expected,)]
    # Keep evaluation-only questions out of the three interactive examples.
    extra = [
        ("按状态分组，每行返回状态和订单笔数。",
         "SELECT status,COUNT(*) FROM orders GROUP BY status",
         [("已支付",2),("已退款",1)],[("已支付",3),("已退款",2)]),
        ("所有订单有多少种不同的金额？",
         "SELECT COUNT(DISTINCT amount) FROM orders",[(2,)],[(4,)]),
        ("列出金额最高的所有订单编号，保留并列，只返回编号。",
         "SELECT id FROM orders WHERE amount=(SELECT MAX(amount) FROM orders)",[(2,),(3,)],[(14,)]),
        ("金额严格高于所有订单平均金额的订单有几笔？",
         "SELECT COUNT(*) FROM orders WHERE amount>(SELECT AVG(amount) FROM orders)",[(2,)],[(3,)]),
        ("金额低于 80 的已支付订单合计多少？没有时返回数字 0。",
         "SELECT COALESCE(SUM(amount),0) FROM orders WHERE status='已支付' AND amount<80",[(0,)],[(170,)]),
        ("退款金额合计占全部订单金额合计的比例是多少？返回 0 到 1 的小数。",
         "SELECT SUM(CASE WHEN status='已退款' THEN amount ELSE 0 END)*1.0/SUM(amount) FROM orders",
         [(80/260,)],[(50/220,)]),
        ("金额在 50 到 90 之间（含两端）的订单有哪些？只返回金额，重复金额也逐笔列出。",
         "SELECT amount FROM orders WHERE amount BETWEEN 50 AND 90",[(80,),(90,),(90,)],[(50,),(50,),(70,)])]
    for i,(question,sql,original,alternate) in enumerate(extra,4):
        for db,expected in [(lab.DB,original),(uri,alternate)]:
            assert sorted(lab.run(sql,db)[1])==sorted(expected), question
        items.append(dict(id=f"Q{i:02}",question=question,gold_sql=sql))
    print("PASS: seven additional reference queries checked against both fixtures")
    print("PASS: counterexample rejects a hardcoded count that passed on the original")
    if "--live" not in sys.argv:
        return
    matched=both=calls=0
    for item in items:
        r=agent.solve(item["question"],tables,lab.run)
        good=r["status"]=="answered" and replay(r["sql"],item["gold_sql"],lab.DB)
        other=r["status"]=="answered" and replay(r["sql"],item["gold_sql"],uri)
        matched+=int(good)
        both+=int(good and other)
        calls+=r["calls"]
        print(item["id"],r["status"],r["calls"],r["seconds"],"original",good,"alternate",other,r["sql"],r["answer"],flush=True)
    print("SQL match",matched,"/",len(items),"both",both,"/",len(items),"model calls",calls)


with TemporaryDirectory() as folder:
    path = Path(folder)/"alternate.db"
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE orders(id PRIMARY KEY,status,amount)")
        db.executemany("INSERT INTO orders VALUES(?,?,?)",[
            (11,"已支付",50),(12,"已退款",30),(13,"已支付",50),(14,"已支付",70),(15,"已退款",20)])
    benchmark(path.as_uri()+"?mode=ro")
