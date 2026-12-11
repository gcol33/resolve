"""Exercise the published app using Edge and the released models. Pass an output directory."""

import csv
import io
import socket
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from zipfile import ZipFile

from playwright.sync_api import expect, sync_playwright


DOCS = Path(__file__).resolve().parents[2] / "docs"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def save_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def example(folder):
    examples = DOCS / "app" / "examples"
    rows = read_csv(examples / "header.csv")[:20]
    for i, row in enumerate(rows):
        year = row.pop("Year")
        row["eventDate"] = f"{year}-06-01" if year and i % 4 else ""
        row["EUNIS habitat code"] = ["N111", "N.1", ""][i % 3]
        row["coordinateUncertaintyInMeters"] = "75"
        if i % 4 == 0:
            row["Altitude (m)"] = ""
        if i % 5 == 1:
            row["Latitude"] = row["Longitude"] = ""
    save_csv(folder / "selected-header.csv", rows)
    ids = {row["PlotObservationID"] for row in rows}
    species = [r for r in read_csv(examples / "species.csv") if r["PlotObservationID"] in ids]
    save_csv(folder / "selected-species.csv", species)
    return rows


@contextmanager
def serve():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    server = subprocess.Popen(
        [sys.executable, "-m", "http.server", str(port), "--bind", "127.0.0.1", "--directory", str(DOCS)],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    try:
        yield f"http://127.0.0.1:{port}/articles/app.html"
    finally:
        server.terminate()
        server.wait()


def select_targets(page, targets):
    for box in page.locator("input[name=target]").all():
        box.set_checked(box.input_value() in targets)


def bundle(page, path):
    with page.expect_download() as downloaded:
        page.locator("#download").click()
    downloaded.value.save_as(path)
    with ZipFile(path) as archive:
        assert archive.testzip() is None
        assert set(archive.namelist()) == {"plots.csv", "columns.csv", "methods.csv"}
        return {name: list(csv.DictReader(io.StringIO(archive.read(name).decode("utf8"))))
                for name in archive.namelist()}


def exercise(page, folder, url):
    rows = example(folder)
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.add_init_script("""window.inferenceMessages = 0;
      const send = Worker.prototype.postMessage;
      Worker.prototype.postMessage = function(msg, ...args) {
        if (msg.model || msg.encoded || msg.runId) window.inferenceMessages++;
        return send.call(this, msg, ...args);
      };""")
    page.goto(url, wait_until="domcontentloaded")
    expect(page.locator("#tool")).to_be_visible(timeout=180_000)
    page.locator("#species-file").set_input_files(folder / "selected-species.csv")
    page.locator("#header-file").set_input_files(folder / "selected-header.csv")
    expect(page.locator("#header-info")).to_contain_text("20 plots")
    page.locator("#o-terrain").uncheck()
    select_targets(page, {"eunis", "year", "altitude", "location"})
    page.locator("#o-level").select_option("3")
    page.locator("#o-workers").fill("3")
    page.locator("#run").click()
    download = page.locator("#download")
    expect(download).to_be_disabled()
    expect(download).to_be_enabled(timeout=600_000)

    control = page.locator("#method-altitude-located")
    control.scroll_into_view_if_needed()
    expect(control).to_have_value("")
    invalid = page.locator("#method-altitude-unlocated option[value*=spatial]")
    assert invalid.count() == 0
    table = page.locator(".tablewrap")
    bounds = table.bounding_box()
    height = page.locator("#gaps").bounding_box()["height"]
    calls = page.evaluate("window.inferenceMessages")
    control.select_option("local_constant")
    expect(download).to_be_enabled(timeout=120_000)
    assert page.evaluate("window.inferenceMessages") == calls > 0
    assert abs(page.locator("#gaps").bounding_box()["height"] - height) < 1
    assert all(abs(table.bounding_box()[k] - v) < 1 for k, v in bounds.items())
    page.locator("#gaps").screenshot(path=folder / "method-control.png")
    table.screenshot(path=folder / "plot-table.png")
    data = bundle(page, folder / "resolve-output.zip")
    dictionary = data["columns.csv"]
    plots = {r["PlotObservationID"]: r for r in data["plots.csv"]}
    assert len(plots) == len(rows) and list(next(iter(plots.values()))) == [c["name"] for c in dictionary]
    field = next(c for c in dictionary if c["name"] == "altitude_m")
    page.locator("th", has_text="altitude_m").first.focus()
    expect(page.locator("#column-help")).to_have_text(field["definition"])
    fixed = next(m for m in data["methods.csv"] if m["selection"] == "user")
    assert fixed["selected_method"] == "local_constant" and float(fixed["procedure_cv_error"]) >= 0
    for row in rows:
        result = plots[row["PlotObservationID"]]
        code = row["EUNIS habitat code"]
        if code == "N111":
            assert (result["eunis_l3"], result["eunis_l3_source"]) == ("N11", "recorded")
        if code == "N.1":
            assert result["eunis_l3"].startswith("N1") and result["eunis_l3_source"] == "imputed"
        if not row["Latitude"]:
            assert not result["location_uncertainty_m"]
            row.update(Latitude="48.2", Longitude="16.3")

    save_csv(folder / "all-located.csv", rows)
    page.locator("#header-file").set_input_files(folder / "all-located.csv")
    expect(page.locator("input[value=location]")).to_have_count(0)
    select_targets(page, {"altitude"})
    page.locator("#o-gaps").uncheck()
    page.locator("#run").click()
    expect(download).to_be_enabled(timeout=120_000)
    for result in bundle(page, folder / "all-located-output.zip")["plots.csv"]:
        assert result["location_source"] == "recorded" and result["location_uncertainty_m"] == "75"
        assert "latitude_model" not in result
        if result["altitude_source"] == "imputed":
            assert result["altitude_method"] == "resolve" and result["altitude_m"] == result["altitude_m_model"]
    for row in rows:
        row.update(eventDate="1998-05-31", Alliance="Abieti-Piceion")
    save_csv(folder / "parity-header.csv", rows)
    page.locator("#header-file").set_input_files(folder / "parity-header.csv")
    expect(page.locator("input[value=alliance]")).to_have_count(0)
    select_targets(page, {"altitude", "eunis"})
    page.locator("#run").click()
    expect(download).to_be_enabled(timeout=120_000)
    comparison = bundle(page, folder / "browser-parity.zip")
    for result in comparison["plots.csv"]:
        assert result["alliance"] == "BA06B" and result["alliance_source"] == "recorded"
        assert result["survey_year"] == "1998" and result["survey_year_source"] == "recorded"
    assert not errors, errors
    print(f"Passed three browser runs. {calls} inference calls, zero on refit. Table and controls stayed in place.")


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    folder.mkdir(exist_ok=True, parents=True)
    with serve() as url, sync_playwright() as pw:
        browser = pw.chromium.launch(channel="msedge")
        page = browser.new_page(viewport={"width": 1450, "height": 920}, ignore_https_errors=True)
        exercise(page, folder, url)
        browser.close()

