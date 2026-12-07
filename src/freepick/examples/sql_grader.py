"""Execution grader for the text-to-SQL example.

Builds a small in-memory SQLite shop database, runs the model's SQL and the
reference SQL, and compares result sets. Only read-only SELECT/WITH queries run.
"""

import re
import sqlite3

SCHEMA = """
CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT, city TEXT, signup_date TEXT);
CREATE TABLE products (id INTEGER PRIMARY KEY, name TEXT, category TEXT, price REAL);
CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER, product_id INTEGER,
                     quantity INTEGER, order_date TEXT, status TEXT);
INSERT INTO customers VALUES
 (1,'Asha','San Jose','2025-01-10'),(2,'Ben','Austin','2025-03-02'),(3,'Chen','San Jose','2025-06-18'),
 (4,'Dana','Seattle','2026-01-05'),(5,'Eli','Austin','2026-02-11');
INSERT INTO products VALUES
 (1,'Trail Shoes','footwear',129.0),(2,'Road Shoes','footwear',149.0),(3,'Running Vest','gear',89.0),
 (4,'Energy Gel 12pk','nutrition',24.0),(5,'GPS Watch','electronics',299.0);
INSERT INTO orders VALUES
 (1,1,1,1,'2026-01-03','shipped'),(2,1,4,3,'2026-01-03','shipped'),(3,2,5,1,'2026-01-15','shipped'),
 (4,3,2,1,'2026-02-01','returned'),(5,3,4,2,'2026-02-01','shipped'),(6,4,3,1,'2026-02-20','pending'),
 (7,5,5,1,'2026-03-02','shipped'),(8,2,4,5,'2026-03-05','shipped'),(9,1,5,1,'2026-03-09','pending');
"""

_READ_ONLY = re.compile(r"^\s*(select|with)\b", re.I)


def _run(sql: str):
    db = sqlite3.connect(":memory:")
    try:
        db.executescript(SCHEMA)
        return db.execute(sql).fetchall()
    finally:
        db.close()


def _norm(rows):
    return [tuple(round(v, 2) if isinstance(v, float) else v for v in r) for r in rows]


def grade(output: str, example):
    sql = output.strip().rstrip(";")
    if not _READ_ONLY.match(sql) or ";" in sql:
        return 0.0, "not a single read-only SELECT"
    try:
        got = _norm(_run(sql))
    except Exception as e:
        return 0.0, f"SQL error: {e}"
    want = _norm(_run(example.expected))
    ordered = "order by" in example.expected.lower()
    same = got == want if ordered else sorted(map(repr, got)) == sorted(map(repr, want))
    return (1.0, "") if same else (0.0, f"got {got[:3]} want {want[:3]}")
