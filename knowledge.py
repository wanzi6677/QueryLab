"""Small curated metric glossary. Longer matching aliases take priority."""
import re

ENTRIES = [
    ("orders.refund_amount_share", "退款金额占比",
     ("退款金额占比","退款金额比例","退款金额合计占","按金额退款率","退款金额率"),
     "分子是已退款订单金额之和，分母是全部订单金额之和。使用浮点除法，分母为零时返回 NULL。"),
    ("orders.refund_count_share", "退款笔数占比",
     ("退款笔数占比","退款订单占比","退款笔数比例","按笔数退款率","已退款笔数占"),
     "分子是已退款订单数，分母是全部订单数。每笔订单计一次，结果为 0 到 1 的比值。"),
    ("orders.paid_total", "已支付金额",
     ("已支付金额","已支付订单","实收金额","支付总额","已付总额"),
     "仅汇总状态为已支付的订单金额。金额相同的不同订单逐笔累加，已退款订单不计入。"),
    ("orders.paid_average", "已支付订单均价",
     ("已支付订单均价","已支付订单平均金额","平均实收金额","已付订单均价"),
     "只对已支付订单的金额求算术平均，每笔等权，没有已支付订单时返回 NULL。"),
]

BY_ALIAS = {alias: source for source,_,aliases,_ in ENTRIES for alias in aliases}
# Match the longest alias at each position, consuming its nested terms only there.
PATTERN = re.compile("|".join(map(re.escape, sorted(BY_ALIAS, key=len, reverse=True))))


def search(query):
    if not isinstance(query,str) or not 1 <= len(query.strip()) <= 400:
        raise ValueError("检索词须为 1 至 400 字符")
    text = "".join(query.split())
    scores = {}
    for term in PATTERN.findall(text):
        source = BY_ALIAS[term]
        scores[source] = max(scores.get(source,0),len(term))
    hits = []
    for source,title,_,definition in ENTRIES:
        score = scores.get(source,0)
        if score:
            hits.append((score,dict(source=source,title=title,definition=definition)))
    hits.sort(key=lambda hit: -hit[0])
    return [entry for _,entry in hits[:2]]
