import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "kaggle"))


def cells(notebook: dict) -> list[str]:
    return ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]


def test_the_bundle_has_a_colab_notebook_with_the_same_script(tmp_path):
    subprocess.run([sys.executable, str(ROOT / "kaggle/build.py"), "--out", str(tmp_path)], check=True)
    notebook = json.loads((tmp_path / "vllm-serving-lab-t4.ipynb").read_text())
    assert notebook["metadata"]["accelerator"] == "GPU"
    assert notebook["metadata"]["colab"]["gpuType"] == "T4"
    assert all(not c.get("outputs") for c in notebook["cells"])
    assert "/Users/" not in json.dumps(notebook)
    base = tmp_path / "colab"
    # Through stdin: the cell holds the whole project, and Linux takes at most 128 KB in one argument.
    env = {**os.environ, "VLAB_BASE": str(base)}
    subprocess.run([sys.executable, "-"], input=cells(notebook)[0], text=True, check=True, env=env)
    assert (base / "vllm-serving-lab-t4.py").read_text() == (tmp_path / "vllm-serving-lab-t4.py").read_text()


@pytest.fixture
def colab(tmp_path, monkeypatch):
    """The cells of the notebook around a script of the test, run one after another as Colab does."""
    import build

    monkeypatch.setenv("VLAB_BASE", str(tmp_path))
    monkeypatch.setenv("MPLBACKEND", "module://matplotlib_inline.backend_inline")  # Colab sets both
    monkeypatch.setenv("PYTHONPATH", "/env/python")
    space: dict = {}

    def run(script: str, *numbers: int) -> dict:
        source = cells(build.notebook(script))
        for number in numbers:
            exec(source[number], space)
        return space

    return run


def test_the_run_gets_no_settings_of_the_colab_kernel(colab, capsys):
    """The report draws in its own environment, which has no matplotlib_inline."""
    colab("import os\nprint(os.environ.get('MPLBACKEND'), os.environ.get('PYTHONPATH'), 'seen')", 0, 1, 2)
    assert "None None seen" in capsys.readouterr().out


def test_a_second_start_does_not_run_beside_the_first(colab, capsys):
    script = "import time\nprint('script begins', flush=True)\ntime.sleep(1.5)"
    first = colab(script, 0, 1)["process"]
    time.sleep(0.5)
    assert colab(script, 1)["process"] is first
    colab(script, 2)
    out = capsys.readouterr().out
    assert out.count("script begins") == 1 and "already running" in out and "exit code 0" in out


def test_a_failure_of_the_script_is_shown(colab, capsys):
    colab("raise SystemExit('no network')", 0, 1, 2)
    out = capsys.readouterr().out
    assert "no network" in out and "exit code 1" in out


def test_partial_results_can_be_packed_while_the_run_goes_on(colab, tmp_path):
    script = (
        "import os, time, pathlib\nout = pathlib.Path(os.environ['VLAB_OUT'], 'nvidia-t4')\nout.mkdir(parents=True)\n"
        "(out / 'records.txt').write_text('first point')\ntime.sleep(3)"
    )
    process = colab(script, 0, 1)["process"]
    time.sleep(1)
    colab(script, 3)
    assert process.poll() is None
    subprocess.run(["unzip", "-t", str(tmp_path / "nvidia-t4-partial.zip"), "nvidia-t4/records.txt"], check=True)
    process.wait()
