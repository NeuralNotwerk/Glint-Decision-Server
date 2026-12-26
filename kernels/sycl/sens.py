# Summarise a sensor log written by run.sh between two epoch times: clock, card power, throttling.
#   sens.py LOG T0 T1
import sys
rows = [l.split() for l in open(sys.argv[1]) if len(l.split()) >= 10]
t0, t1 = float(sys.argv[2]), float(sys.argv[3])
sel = [r for r in rows if t0 <= float(r[0]) <= t1]
if len(sel) < 2:
    print("too few samples", len(sel)); sys.exit()
dt = float(sel[-1][0]) - float(sel[0][0])
act = [int(r[1]) for r in sel]
print("samples %d over %.2fs clock min/avg/max %d/%.0f/%d MHz  card %.1f W  throttled %d/%d (pl1 %d pl2 %d thermal %d)  %s C" % (
    len(sel), dt, min(act), sum(act) / len(act), max(act), (int(sel[-1][3]) - int(sel[0][3])) / 1e6 / dt,
    sum(int(r[5]) for r in sel), len(sel), sum(int(r[6]) for r in sel), sum(int(r[7]) for r in sel),
    sum(int(r[8]) for r in sel), int(sel[-1][9]) / 1000))
