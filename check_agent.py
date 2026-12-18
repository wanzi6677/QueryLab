"""Run python check_agent.py --demo [--live] on the synthetic benchmark."""
import json
import sys
import lab
import agent

if not lab.demo:
    raise SystemExit("Only synthetic data permitted. Pass --demo.")
tables = agent.schema(lab.DB,lab.TABLES)


def invoke(name, **args):
    return dict(role="assistant",tool_calls=[dict(id="call",type="function",
                function=dict(name=name,arguments=json.dumps(args)))])


def scripted(*actions):
    steps = iter(actions)
    return agent.solve("已支付订单合计",tables,lab.run,lambda messages, timeout: next(steps))


bad = invoke("run_sql",sql="SELECT bad_column FROM orders")
ok = invoke("run_sql",sql="SELECT SUM(amount) FROM orders WHERE status='已支付'")
finish = dict(role="assistant",content="合计 180")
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

if "--live" in sys.argv:
    items=json.loads((lab.SOURCE/"results.json").read_text("utf8"))["detail"]["A"]
    matched=0
    for item in items:
        r=agent.solve(item["question"],tables,lab.run)
        good=r["status"]=="answered" and lab.compare(r["sql"],lab.run(item["gold_sql"]))["match"]
        matched+=int(good)
        print(item["id"],r["status"],r["calls"],r["seconds"],good,r["sql"],r["answer"],flush=True)
    print("SQL match",matched,"/",len(items))
