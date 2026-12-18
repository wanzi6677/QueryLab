import sqlite3
import lab
lab.build()
for sql in ['DELETE FROM customer','SELECT * FROM sqlite_master','SELECT 1; SELECT 2','SELECT load_extension(1)']:
    try:
        lab.run(sql)
    except (sqlite3.Error,ValueError):
        continue
    raise AssertionError(sql)
assert not lab.compare('SELECT 1 UNION ALL SELECT 1',lab.run('SELECT 1'))['match']
assert not lab.compare('SELECT 1,2',lab.run('SELECT 1'))['match']
assert lab.compare('SELECT 1',lab.run('SELECT 1'))['match']
print('PASS: read restrictions, row multiplicity, column count and exact match')
