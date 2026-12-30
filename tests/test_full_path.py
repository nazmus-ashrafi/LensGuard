"""Whole projects, from the files to a loaded gate, through the commands and the Studio's API.

Verdicts are given one by one on the Label screen's API, from the image that it serves. The
pictures are drawn, so what a person would accept is known: an accepted output shows the subject
of its reference image, and a rejected one shows another subject.
"""

from __future__ import annotations

import base64
import contextlib
import csv
import io
import json
import re
import shutil
import tempfile
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw
from typer.testing import CliRunner

from lensguard import Gate
from lensguard.candidates import judges, registry
from lensguard.cli import main
from lensguard.config import settings
from lensguard.ledger import db, store
from lensguard.server.app import create_app

README = Path(__file__).resolve().parents[1] / "README.md"
EXAMPLE = README.parent / "examples" / "compressed-photographs"
STUDIO_REPORT = README.parent / "web" / "src" / "test" / "report.json"
SUBJECTS = [(colour, shape) for shape in ("circle", "square") for colour in
            ("red", "blue", "green", "yellow", "purple")]
JUDGE = """\
  - name: ollama:{model}
    images: [reference, output]
    judge_prompt: Rate how well the output shows the subject of the reference image.
    ratings:
      1: A different shape and a different colour.
      2: A different shape or a different colour.
      3: The same shape in a slightly different colour.
      4: The same subject with small differences.
      5: The same subject.
"""


def draw(path: Path, subject: tuple[str, str], shift: int = 0) -> bytes:
    colour, shape = subject
    image = Image.new("RGB", (224, 224), "white")
    pen = ImageDraw.Draw(image)
    box = (50 + shift, 50, 170 + shift, 170)
    (pen.ellipse if shape == "circle" else pen.rectangle)(box, fill=colour)
    image.save(path)
    return path.read_bytes()


def make_project(root: Path, candidates: str, subjects: int = len(SUBJECTS)) -> dict[bytes, str]:
    """Four outputs of each subject, two of them right. Returns the verdict on each picture."""
    for folder in ("images", "references"):
        (root / folder).mkdir()
    verdicts, rows = {}, []
    for i, subject in enumerate(SUBJECTS[:subjects]):
        reference = f"references/{i}.png"
        draw(root / reference, subject)
        other = SUBJECTS[(i + 6) % len(SUBJECTS)]  # another colour and another shape
        for j in range(4):
            name = f"{i}-{j}.png"
            right = j < 2
            data = draw(root / "images" / name, subject if right else other, shift=4 * (j + 1))
            verdicts[data] = "accept" if right else "reject"
            rows.append((name, f"a {subject[0]} {subject[1]} on a white background", reference))
    with (root / "metadata.csv").open("w", newline="", encoding="utf-8") as file:
        csv.writer(file).writerows([("filename", "prompt", "reference"), *rows])
    (root / "lensguard.yaml").write_text(
        "images: images\nmetadata: metadata.csv\nsplit: {heldout_fraction: 0.4, seed: 1}\n"
        "candidates:\n" + candidates, encoding="utf-8",
    )
    return verdicts


def run(command: str, root: Path, *options: str) -> str:
    result = CliRunner().invoke(main.app, [command, str(root), *options])
    assert result.exit_code == 0, (result.output, result.exception)
    return result.output


def studio(root: Path) -> TestClient:
    return TestClient(create_app(root), base_url="http://127.0.0.1")


def label_what_is_shown(root: Path, verdicts: dict[bytes, str]) -> None:
    with studio(root) as client:
        for _ in verdicts:
            sample = client.get("/api/label/queue").json()["sample"]
            address = f"/api/images/{sample['sample_id']}"
            assert client.get(address + "/reference").status_code == 200
            verdict = verdicts[client.get(address).content]
            saved = client.post(f"/api/labels/{sample['sample_id']}", json={"verdict": verdict})
            assert saved.status_code == 200, saved.text


def evaluate(root: Path, verdicts: dict[bytes, str]) -> dict:
    """From the prepared files to the frozen report, with every verdict checked."""
    run("prepare", root)
    label_what_is_shown(root, verdicts)
    run("bake-off", root, "--yes")
    with db.open_ledger(root / db.DB_FILENAME) as conn:
        labels = store.latest_labels(conn)
        assert len(labels) == len(verdicts)
        for sample in conn.execute("SELECT sample_id, image FROM samples"):
            label = labels[sample["sample_id"]]
            assert label["verdict"] == verdicts[(root / sample["image"]).read_bytes()]
            assert label["scores_were_blind"]
        assert len(store.holdout_queries(conn)) == 1
    report = json.loads((root / "lensguard.json").read_text(encoding="utf-8"))
    assert report["corpus"]["label_provenance"] == "studio"
    return report


def select_gate(root: Path, report: dict, candidate: str) -> Gate:
    """Select a gate as the Studio does, and compare it with every verdict it was tested on."""
    before = (root / "lensguard.json").read_bytes()
    with studio(root) as client:
        saved = client.post("/api/gate", json={"run_id": report["run_id"], "candidate": candidate})
    assert saved.status_code == 200, saved.text
    assert (root / "lensguard.json").read_bytes() == before
    gate = Gate.load(root / "lensguard-gate.json")
    entry = next(e for e in report["leaderboard"] if e["candidate"] == candidate)
    assert (gate.candidate, gate.threshold) == (candidate, entry["threshold"])
    assert gate.model_snapshot == entry["model_snapshot"]

    passed = {"ACCEPT": [], "REJECT": []}
    for sample in report["samples"]:
        decision = gate.check({candidate: sample[f"{candidate}_score"]}) == "passed"
        assert decision == sample["gate"][candidate]
        if sample["split"] == "heldout":
            passed[sample["verdict"]].append(decision)
    j = (sum(passed["ACCEPT"]) / len(passed["ACCEPT"])
         - sum(passed["REJECT"]) / len(passed["REJECT"]))
    assert gate.youden_j == pytest.approx(j)
    return gate


def block(page: Path, language: str, marker: str) -> str:
    """The one code block of a page that contains the marker."""
    blocks = re.findall(rf"```{language}\n(.*?)```", page.read_text(encoding="utf-8"), re.S)
    [found] = [text for text in blocks if marker in text]
    return found


def readme_gate_example(project: Path, sample: dict, monkeypatch, capsys) -> tuple[float, str]:
    """Run the README's own example on a picture, and return its score and what it prints."""
    code = block(README, "python", "Gate.load")
    for folder, role in (("images", "image"), ("references", "reference")):
        (project / "new" / folder).mkdir(parents=True, exist_ok=True)
        shutil.copy(project / sample[role], project / "new" / folder / "new.png")
    # The example project has no prompts. The README names the argument that clip and siglip need.
    call = "reference=open_image(reference)"
    assert code.count(call) == 1
    code = code.replace(call, f"{call}, prompt={sample['prompt']!r}")
    monkeypatch.chdir(project)
    capsys.readouterr()
    names = {}
    exec(compile(code, "README.md", "exec"), names)
    return names["score"], capsys.readouterr().out.strip()


@pytest.mark.integration
def test_blind_verdicts_lead_to_a_gate_for_each_builtin_metric(tmp_path, monkeypatch, capsys):
    names = ["clip", "siglip", "dino"]
    root = tmp_path / "evaluated"
    root.mkdir()
    report = evaluate(root, make_project(root, "".join(f"  - {name}\n" for name in names)))
    assert [e["candidate"] for e in report["leaderboard"]] == names
    for entry in report["leaderboard"]:
        name = entry["candidate"]
        assert report["score_provenance"][name]["origin"] == "lensguard"
        assert entry["model_snapshot"] == registry.get(name).model_snapshot
        # A project has one gate, so each candidate is selected in a copy.
        project = tmp_path / name
        shutil.copytree(root, project)
        select_gate(project, report, name)
        for decision, printed in ((True, "passed"), (False, "failed")):
            sample = next(s for s in report["samples"] if s["gate"][name] is decision)
            score, output = readme_gate_example(project, sample, monkeypatch, capsys)
            assert score == pytest.approx(sample[f"{name}_score"], abs=1e-6)
            assert output == f"new.png {score:.3f} {printed}"


@pytest.mark.integration
@pytest.mark.skipif(not EXAMPLE.exists(), reason="the example project is not present")
def test_the_example_project_prints_what_the_readme_and_its_guide_show(
    tmp_path, monkeypatch, capsys
):
    def without_seconds(text: str) -> str:
        return re.sub(r"\(\d+\.\d+s\)", "", text)

    own, supplied = tmp_path / "own", tmp_path / "supplied"
    for project in (own, supplied):
        shutil.copytree(EXAMPLE, project,
                        ignore=shutil.ignore_patterns("lensguard.db*", "lensguard*.json"))
    config = supplied / "lensguard.yaml"
    settings_text = config.read_text(encoding="utf-8")
    assert settings_text.count("# verdicts: ") == 1
    config.write_text(settings_text.replace("# verdicts: ", "verdicts: "), encoding="utf-8")

    monkeypatch.chdir(own)
    printed = without_seconds(run("prepare", Path()))
    assert without_seconds(block(README, "text", "Split frozen")) in printed

    monkeypatch.chdir(supplied)
    run("prepare", Path())
    printed = run("bake-off", Path(), "--yes")
    report = json.loads(Path("lensguard.json").read_text(encoding="utf-8"))
    select_gate(Path(), report, "dino")
    for page in (README, EXAMPLE / "README.md"):
        assert block(page, "text", "held-out J") in printed
        capsys.readouterr()
        exec(compile(block(page, "python", "Gate.load"), page.name, "exec"), {})
        assert capsys.readouterr().out == block(page, "text", "new-1.jpg")


@pytest.mark.integration
def test_a_supplied_metric_is_evaluated_beside_computed_ones(tmp_path):
    verdicts = make_project(tmp_path, "  - dino\n  - name: mymetric\n    scores: mymetric.csv\n"
                                      "    higher_is_better: false\n  - lpips\n")
    # A distance that agrees with the verdicts, so a reversed direction would fail everything.
    values = {path.name: (0.2 if verdicts[path.read_bytes()] == "accept" else 0.8) + i / 1000
              for i, path in enumerate(sorted((tmp_path / "images").iterdir()))}
    (tmp_path / "mymetric.csv").write_text(
        "filename,score\n" + "".join(f"{n},{v}\n" for n, v in values.items()), encoding="utf-8"
    )
    report = evaluate(tmp_path, verdicts)
    assert [e["candidate"] for e in report["leaderboard"]] == ["dino", "mymetric", "lpips"]
    origins = {name: entry["origin"] for name, entry in report["score_provenance"].items()}
    assert origins == {"dino": "lensguard", "mymetric": "supplied", "lpips": "lensguard"}
    for sample in report["samples"]:
        assert set(sample["gate"]) == {"dino", "mymetric", "lpips"}
        assert sample["mymetric_score"] == values[Path(sample["image"]).name]
    gate = select_gate(tmp_path, report, "mymetric")
    assert gate.check({"mymetric": 0.1}) == "passed"
    assert gate.check({"mymetric": 0.9}) == "failed"
    assert gate.check({"dino": 0.9, "lpips": 0.1}) == "not_scored"


@contextlib.contextmanager
def ollama_stand_in(rate):
    """A local server that answers as Ollama does, so the real requests are sent and read."""
    questions = []

    class Handler(BaseHTTPRequestHandler):
        def reply(self, body: dict) -> None:
            data = json.dumps(body).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self.reply({"/api/tags": {"models": [{"name": "test:local", "digest": "abc"}]},
                        "/api/version": {"version": "1.2.3"}}[self.path])

        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path == "/api/show":
                return self.reply({"capabilities": ["completion", "vision"]})
            assert self.path == "/api/chat"
            [message] = payload["messages"]
            questions.append(message["content"])
            images = [base64.b64decode(image) for image in message["images"]]
            return self.reply({"model": "test:local", "done": True, "done_reason": "stop",
                               "message": {"content": str(rate(*images))}})

        def log_message(self, *_):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", questions
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


def test_blind_verdicts_lead_to_a_gate_for_a_judge(tmp_path, monkeypatch):
    name = "ollama:test:local"
    verdicts = make_project(tmp_path, JUDGE.format(model="test:local"))
    seen = []

    def rate(reference, output):
        seen.append((reference, output))
        return 4 if verdicts[output] == "accept" else 2

    with ollama_stand_in(rate) as (address, questions):
        monkeypatch.setattr(settings, "ollama_base_url", address)
        report = evaluate(tmp_path, verdicts)
    [entry] = report["leaderboard"]
    # Each output goes to the judge once, after its own reference image.
    with db.open_ledger(tmp_path / db.DB_FILENAME) as conn:
        pairs = [((tmp_path / row["reference"]).read_bytes(), (tmp_path / row["image"]).read_bytes())
                 for row in conn.execute("SELECT image, reference FROM samples")]
    assert sorted(seen) == sorted(pairs)
    assert set(questions) == {entry["judge"]["full_prompt"]}
    assert {s["ratings"][name] for s in report["samples"]} == {2, 4}

    gate = select_gate(tmp_path, report, name)
    assert gate.youden_j == 1
    assert [gate.check({name: judges.normalized(rating)}) for rating in (1, 2, 4, 5)] == [
        "failed", "failed", "passed", "passed"
    ]


@pytest.mark.parametrize(("failure", "message"), [
    (lambda: urllib.error.HTTPError(
        "", 500, "Internal Server Error", {}, io.BytesIO(b'{"error": "not enough memory"}')),
     "Ollama returned HTTP 500 at {address}/api/chat: not enough memory"),
    (lambda: urllib.error.HTTPError("", 502, "Bad Gateway", {}, io.BytesIO(b"<html>")),
     "Ollama returned HTTP 502 at {address}/api/chat: Bad Gateway"),
    (lambda: io.BytesIO(b"<html>"), "Invalid response from Ollama at {address}/api/chat"),
    (lambda: io.BytesIO(b'{"model": "test:local", "done": true, "done_reason": "length"}'),
     "Ollama did not finish normally with the requested model."),
    (lambda: io.BytesIO(b'{"model": "test:local", "done": true, "done_reason": "stop"}'),
     "Ollama returned no text rating."),
])
def test_a_judge_that_fails_keeps_its_finished_ratings(tmp_path, monkeypatch, failure, message):
    verdicts = make_project(tmp_path, JUDGE.format(model="test:local"), subjects=3)
    asked = []
    send = urllib.request.urlopen

    def fail_at_the_fourth(request, timeout):
        if getattr(request, "full_url", "").endswith("/chat"):
            asked.append(request)
            if len(asked) == 4:
                answer = failure()
                if isinstance(answer, Exception):
                    raise answer
                return answer
        return send(request, timeout=timeout)

    with ollama_stand_in(lambda _, output: 4 if verdicts[output] == "accept" else 2) as (address, _):
        monkeypatch.setattr(settings, "ollama_base_url", address)
        run("prepare", tmp_path)
        label_what_is_shown(tmp_path, verdicts)
        monkeypatch.setattr(urllib.request, "urlopen", fail_at_the_fourth)
        stopped = CliRunner().invoke(main.app, ["bake-off", str(tmp_path), "--yes"])
        assert stopped.exit_code == 1
        assert message.format(address=address) in stopped.output
        assert not (tmp_path / "lensguard.json").exists()
        with db.open_ledger(tmp_path / db.DB_FILENAME) as conn:
            assert store.coverage(conn) == {"ollama:test:local": 3}
            assert not store.holdout_queries(conn)
        run("bake-off", tmp_path, "--yes")
    assert len(asked) == len(verdicts) + 1  # only the failed question is asked again


def studio_report(root: Path) -> dict:
    """What the Studio receives for a project with a judge and a supplied metric."""
    verdicts = make_project(root, JUDGE.format(model="test:local")
                 + "  - name: mymetric\n    scores: mymetric.csv\n    higher_is_better: true\n")
    names = sorted(path.name for path in (root / "images").iterdir())
    (root / "mymetric.csv").write_text(
        "filename,score\n" + "".join(f"{n},{i % 3}\n" for i, n in enumerate(names)), encoding="utf-8"
    )
    with (ollama_stand_in(lambda _, output: 4 if verdicts[output] == "accept" else 2) as (address, _),
          pytest.MonkeyPatch.context() as patch):
        patch.setattr(settings, "ollama_base_url", address)
        evaluate(root, verdicts)
    with studio(root) as client:
        saved = {name: client.get(f"/api/{name}").json() for name in ("project", "report")}
    saved["project"]["root"] = "/home/researcher/example"
    return saved


def write_studio_report() -> None:
    with tempfile.TemporaryDirectory() as folder:
        saved = studio_report(Path(folder))
    STUDIO_REPORT.write_text(json.dumps(saved, indent=1) + "\n", encoding="utf-8")


def fields(value):
    """The names in a saved report, without its values."""
    if isinstance(value, dict):
        return {key: fields(item) for key, item in value.items()}
    if isinstance(value, list):
        return fields(value[0]) if value else None
    return None


@pytest.mark.skipif(not STUDIO_REPORT.exists(), reason="the Studio's source is not present")
def test_the_studio_is_tested_with_a_report_as_it_is_saved_now(tmp_path):
    """`Report.test.tsx` opens this file. An outdated one would hide a page that cannot open."""
    saved = json.loads(STUDIO_REPORT.read_text(encoding="utf-8"))
    assert fields(saved) == fields(studio_report(tmp_path)), (
        'run: python -c "from tests.test_full_path import write_studio_report as w; w()"'
    )


@pytest.mark.integration
def test_a_real_judge_rates_a_whole_project(tmp_path):
    """The agreement of a small model is not tested, only that every answer is used as given."""
    model = "qwen3.5:4b"
    try:
        installed = judges._inventory()
    except judges.JudgeError as exc:
        pytest.skip(str(exc))
    if model not in installed:
        pytest.skip(f"{model} is not installed in Ollama")
    verdicts = make_project(tmp_path, JUDGE.format(model=model), subjects=4)
    report = evaluate(tmp_path, verdicts)
    [entry] = report["leaderboard"]
    name = f"ollama:{model}"
    assert entry["model_snapshot"] == f"{model}@{installed[model]['digest']}"
    for sample in report["samples"]:
        assert sample["ratings"][name] in judges.RATINGS
        assert sample[f"{name}_score"] == judges.normalized(sample["ratings"][name])
