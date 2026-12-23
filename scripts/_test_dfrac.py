import sys
sys.path.insert(0, "src")
from amc_gen.verify import _strip_latex, _numeric_equal

s = "$\\dfrac{15}{2}$"
print("strip:", repr(_strip_latex(s)))
print("9/2 == dfrac(15/2)?", _numeric_equal("9/2", s))
print("15/2 == dfrac(15/2)?", _numeric_equal("15/2", s))
