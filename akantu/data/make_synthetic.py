import json, random

random.seed(42)

EXPENSE_ITEMS = {
    "rw": [("ibicuruzwa byo gucuruza", "stock_purchase"), ("stock", "stock_purchase"),
           ("ibikoresho", "equipment"), ("transport", "transport"),
           ("umuriro", "utilities"), ("amazi", "utilities"),
           ("ubukode bw'inzu", "rent"), ("telefone", "communication")],
    "en": [("stock", "stock_purchase"), ("supplies", "equipment"),
           ("transport", "transport"), ("electricity", "utilities"),
           ("water", "utilities"), ("shop rent", "rent"), ("airtime", "communication")],
    "fr": [("du stock", "stock_purchase"), ("du matériel", "equipment"),
           ("le transport", "transport"), ("l'électricité", "utilities"),
           ("l'eau", "utilities"), ("le loyer", "rent"), ("du crédit téléphonique", "communication")],
}
INCOME_ITEMS = {
    "rw": ["ibicuruzwa", "imyenda", "ibiribwa", "serivisi"],
    "en": ["products", "clothes", "food", "services"],
    "fr": ["des produits", "des vêtements", "de la nourriture", "des services"],
}

EXPENSE_T = {
    "rw": ["Naguze {item} {amt} RWF", "Naguze {item} kuri {amt} RWF", "Nishyuye {item} {amt} RWF",
           "Uyu munsi naguze {item} kuri {amt} RWF"],
    "en": ["I bought {item} for {amt} RWF", "Paid {amt} RWF for {item}",
           "Today I spent {amt} RWF on {item}"],
    "fr": ["J'ai acheté {item} pour {amt} RWF", "J'ai payé {amt} RWF pour {item}",
           "Aujourd'hui j'ai dépensé {amt} RWF pour {item}"],
}
INCOME_T = {
    "rw": ["Nacuruje {item} {amt} RWF", "Uyu munsi nacuruje {item} {amt} RWF",
           "Nakiriye {amt} RWF kuri Mobile Money", "Nakiriye {amt} RWF y'{item}"],
    "en": ["I sold {item} for {amt} RWF", "Received {amt} RWF on Mobile Money",
           "Today's sales of {item}: {amt} RWF"],
    "fr": ["J'ai vendu {item} pour {amt} RWF", "J'ai reçu {amt} RWF par Mobile Money",
           "Ventes du jour : {item}, {amt} RWF"],
}


def amount():
    return random.randint(1, 600) * random.choice([100, 500, 1000])


def fmt(a):
    return f"{a:,}" if random.random() < 0.6 else str(a)


def make_example():
    lang = random.choice(["rw", "en", "fr"])
    if random.random() < 0.7:
        item, cat = random.choice(EXPENSE_ITEMS[lang])
        t, ttype = random.choice(EXPENSE_T[lang]), "expense"
    else:
        item, cat = random.choice(INCOME_ITEMS[lang]), "sales"
        t, ttype = random.choice(INCOME_T[lang]), "income"
    a = amount()
    text = t.format(item=item, amt=fmt(a))
    method = "mobile_money" if "Mobile Money" in text else "cash"
    out = {"transaction_type": ttype, "amount": a, "currency": "RWF",
           "category": cat, "payment_method": method,
           "language": lang, "requires_confirmation": True}
    return text, out


N = 20000
seen, rows = set(), []
attempts = 0
while len(rows) < N and attempts < N * 20:
    attempts += 1
    text, out = make_example()
    if text in seen:
        continue
    seen.add(text)
    rows.append({"input": text, "output": out})

N = len(rows)
random.shuffle(rows)
split = int(N * 0.95)

for name, part in [("train", rows[:split]), ("valid", rows[split:])]:
    with open(f"akantu/data/synthetic/{name}.jsonl", "w", encoding="utf-8") as f:
        for r in part:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

with open("akantu/data/clean/all.txt", "w", encoding="utf-8") as f:
    for r in rows:
        f.write(r["input"] + "\n")

print("Generated", len(rows), "examples")