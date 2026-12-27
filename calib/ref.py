"""Reference answers: full precision (fp32 holds the bf16 release exactly), HF transformers, CPU."""
import sys; import d1q
m = d1q.load(int(sys.argv[1]))
d1q.answer_all(m, d1q.read_rows(sys.argv[2]), sys.argv[3], log="ref")
print("done")
