"""Run with PYTHONPATH=src from exp_qwen4 using the locked analysis group."""

from figures import draw
from study import analyze

if __name__ == "__main__":
    tables = analyze()
    draw(tables)
    print(tables["coverage"].to_string(index=False))
    print(tables["contrasts"].query("population == 'occupation'").to_string(index=False))
