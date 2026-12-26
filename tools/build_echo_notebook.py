"""Run from the repository root with python -m tools.build_echo_notebook SHA."""
import argparse
from pathlib import Path
from anra_v5.palantiri import (build_pinned_kaggle_notebook,
    serialize_pinned_notebook, verify_pinned_notebook_bytes)
from experiments.echo.campaign import PREFLIGHT, plan


def build(source):
    root = "/kaggle/working/Echo"
    commands = [["python","-m",m,cmd] for m,cmd in PREFLIGHT]
    commands.append(["python","-m","pytest","-q","tests/test_echo.py"])
    nb = build_pinned_kaggle_notebook(
        source_commit=source, title="BALAH | Janus Echo", branch_name="BALAH",
        repo_url="https://github.com/dhurv0045com-spec/An-Ra-the-new-AGI.git",
        repo_dir="/tmp/balah-echo-"+source[:10], session_minutes=345,
        launch_command=["python","-u","-m","experiments.echo.campaign",
                        "--out",root,"--source",source,"--minutes","345"],
        owner_authorized=True, require_dual_gpu=True,
        preflight_commands=commands, output_root=root)
    nb["cells"][0]["source"] += [
        "\n## When does a correction mean the world changed?\n",
        f"Choose **GPU T4 ×2**, enable Internet and select **Save Version → Save & Run All**. "
        f"No dataset needed for the first run. {len(plan())} fits, two independent lanes.\n",
        "Budget after preflight is 325 training minutes plus a 20-minute export allowance. "
        "The actual duration depends on throughput. Completed jobs are skipped on resume.\n",
        "Return **Echo/ECHO_SUMMARY.zip**. Keep **Echo/ECHO_RESUME.zip** for restarts. "
        "For a new session attach only the matching resume bundle as input and run again. "
        "Partial results are screening evidence only.\n"]
    nb["cells"].append(dict(cell_type="code",execution_count=None,outputs=[],metadata={},source=[
        "import json\n","from pathlib import Path\n",
        "root = Path('/kaggle/working/Echo')\n",
        "report = json.loads((root/'FINAL_STATUS.json').read_text())\n",
        "print(report['status'], report['completed'], '/', report['planned'])\n",
        "print('Brier gain from adaptive memory over the fixed filter')\n",
        "for k,v in report['adaptive_gain'].items(): print(k, round(v['mean'],5), 'SE', round(v['se'],5))\n",
        "for row in report['comparison']:\n",
        "    if row['rival']=='recurrent': print('Echo vs recurrent',row['width'],row['curriculum'],{k:round(v['mean'],5) for k,v in row['gain'].items()})\n",
        "print('Return', root/'ECHO_SUMMARY.zip', 'and keep', root/'ECHO_RESUME.zip')\n"]))
    for i,cell in enumerate(nb["cells"]):
        cell["id"] = f"echo-{i}"
        if cell["cell_type"]=="code":
            compile("".join(cell["source"]),cell["id"],"exec")
    return nb


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("source")
    nb=build(parser.parse_args().source)
    target=Path("notebooks/BALAH_ECHO_T4X2.ipynb")
    target.write_bytes(serialize_pinned_notebook(nb))
    receipt=verify_pinned_notebook_bytes(target,nb)
    assert receipt["match"] and receipt["parsed_match"]
    print(receipt)
