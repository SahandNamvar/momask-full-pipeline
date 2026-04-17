from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent

# Patch 1
p = REPO_ROOT / "visualization" / "Animation.py"
s = p.read_text()
s = s.replace("import numpy.core.umath_tests as ut\n", "")
s = s.replace("return ut.matrix_multiply(t0s, t1s)", "return np.matmul(t0s, t1s)")
p.write_text(s)
print("Patched:", p)

# Patch 2
p = REPO_ROOT / "common" / "quaternion.py"
s = p.read_text()
s = s.replace("np.finfo(np.float).eps", "np.finfo(float).eps")
s = s.replace("astype(np.float)", "astype(float)")
s = s.replace("dtype=np.float", "dtype=float")
p.write_text(s)
print("Patched:", p)

# Patch 3
p = REPO_ROOT / "visualization" / "remove_fs.py"
s = p.read_text()
s = s.replace("astype(np.float)", "astype(float)")
s = s.replace("dtype=np.float", "dtype=float")
s = s.replace("np.float)", "float)")
s = s.replace("np.float,", "float,")
p.write_text(s)
print("Patched:", p)

# Patch 4
p = REPO_ROOT / "utils" / "plot_script.py"
s = p.read_text()
s = s.replace("ax.lines = []", "ax.cla()")
s = s.replace("ax.collections = []", "")
s = s.replace(
    "ax.cla()",
    "for artist in list(ax.lines) + list(ax.collections): artist.remove()"
)
p.write_text(s)
print("Patched:", p)
