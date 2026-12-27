import re
from pathlib import Path

import matplotlib.pyplot as plt

README = Path(__file__).parents[1] / "README.md"


def test_readme_examples(tmp_path, monkeypatch):
    """The README examples run one after the other."""
    monkeypatch.chdir(tmp_path)
    blocks = re.findall(r"```python\n(.*?)```", README.read_text(), flags=re.DOTALL)
    assert blocks

    namespace: dict = {}
    with plt.rc_context():
        for block in blocks:
            exec(block, namespace)
    plt.close("all")

    assert (tmp_path / "plots" / "v1_lep_pt_sum.pdf").exists()
    assert 0.5 < namespace["metrics"]["auc"] <= 1
