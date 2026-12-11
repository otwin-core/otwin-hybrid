"""Generate an offline report for the NASA Ames cold transfer experiment."""

from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path

from .nasa_data import DATA_DIR, CellSeries, load_cell
from .temperature import Comparison, Forecast, replay
from .temperature_plot import plot_uri


def number(value: float | None) -> str:
    return "—" if value is None else f"{value:.2f}".replace(".", ",")


def protocol_text(cell: CellSeries) -> str:
    protocol = cell.protocol
    return (
        f"{cell.cell} · {protocol.ambient_c} °C · "
        f"{protocol.discharge_a:g} А · отсечка {protocol.cutoff_v:g} В"
    )


def metrics_row(label: str, forecast: Forecast) -> str:
    return (
        f"<tr><th scope='row'>{label}</th><td>{number(forecast.rmse * 100)}</td>"
        f"<td>{number(forecast.threshold_cycle)}</td><td>{number(forecast.cycle_error)}</td></tr>"
    )


def stage_section(index: int, cold: CellSeries, result: Comparison) -> str:
    projected = plot_uri(cold, result, reveal=False)
    revealed = plot_uri(cold, result, reveal=True)
    threshold = f"{result.threshold:.0%}"
    if result.threshold_observed:
        status = f"Порог {threshold} пройден до отсечки. Ошибку срока не считаем."
    elif result.threshold_cycle is None:
        status = f"Контрольный ряд не достиг порога {threshold}. Ошибку срока не считаем."
    else:
        status = f"Фактическое пересечение {threshold}: цикл {number(result.threshold_cycle)}."
    rows = metrics_row("Перенос с 24 °C", result.transferred)
    rows += metrics_row("Настройка при 4 °C", result.calibrated)
    hidden = " hidden" if index else ""
    first = f'<img class="projection" src="{projected}" alt="Замеры до отсечки и два прогноза">'
    second = f'<img src="{revealed}" alt="Два прогноза и измеренный контрольный ряд">'
    return f"""
<section id="step-{index}" aria-label="Отсечка {index + 1}"{hidden}>
{first}
<details><summary>Открыть контрольные замеры</summary>
{second}
<p><strong>{status}</strong></p>
<table><thead><tr><th>Модель</th><th>RMSE, п. п.</th><th>Прогноз, цикл</th>
<th>Ошибка, циклы</th></tr></thead><tbody>{rows}</tbody></table>
<p class="muted">Прочерк означает, что срок нельзя оценить по этому ряду или прогнозу.</p>
</details>
</section>
"""


STYLE = """
*{box-sizing:border-box}body{margin:0;color:#10213a;background:#f8f9fc;
font:16px/1.45 system-ui,sans-serif}main{max-width:1120px;margin:auto;padding:28px 22px}
h1{line-height:1.04;font-size:clamp(28px,4vw,48px);margin:0 0 16px}
p{margin:10px 0}.muted{color:#46566c}.protocols{display:flex;gap:12px 25px;flex-wrap:wrap}
nav{display:flex;gap:8px;flex-wrap:wrap;margin:20px 0 12px}
button,summary{font:inherit;cursor:pointer;padding:9px 13px;border-radius:8px}
button{color:#142f57;background:#fff;border:1px solid #8da1bd}
button[aria-pressed=true],summary{background:#142f57;color:#fff}
img{display:block;width:100%;margin-top:14px}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
td,th{border-top:1px solid #cbd5e2;padding:8px;text-align:right}th:first-child{text-align:left}
details{margin-top:12px}summary{display:block;width:fit-content}
section:has(details[open])>.projection{display:none}
button:focus-visible,summary:focus-visible{outline:2px solid #245797;outline-offset:3px}
footer{margin-top:24px;color:#46566c}
"""

SCRIPT = """
const tabs = [...document.querySelectorAll('nav button')];
const stages = tabs.map(tab => document.getElementById(tab.getAttribute('aria-controls')));
tabs.forEach((tab, index) => {
  tab.addEventListener('click', () => {
    tabs.forEach((other, i) => {
      other.setAttribute('aria-pressed', String(i === index));
      stages[i].hidden = i !== index;
      if (i !== index) stages[i].querySelector('details').open = false;
    });
  });
});
"""


def write_report(
    output: Path, warm: CellSeries, cold: CellSeries, results: list[Comparison]
) -> None:
    tabs, stages = [], []
    for index, result in enumerate(results):
        cycle = int(cold.cycle[result.observed_count - 1])
        pressed = "true" if not index else "false"
        tabs.append(
            f'<button type="button" aria-controls="step-{index}" aria-pressed="{pressed}">'
            f"До цикла {cycle}</button>"
        )
        stages.append(stage_section(index, cold, result))
    url = "https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/"
    url += "pcoe/pcoe-data-set-repository/"
    output.write_text(
        f"""<!doctype html>
<html lang="ru"><meta charset="utf-8"><meta name="viewport"
content="width=device-width, initial-scale=1"><title>Прогноз на холодных данных</title>
<style>{STYLE}</style>
<main><h1>Прогноз на холодных данных</h1>
<p>Сравниваем перенос модели с тёплой серии и настройку по новым замерам.</p>
<div class="protocols"><strong>{protocol_text(warm)}</strong>
<strong>{protocol_text(cold)}</strong></div>
<p class="muted">Ток разряда различается. Это сравнение режимов.</p>
<nav aria-label="Отсечки">{"".join(tabs)}</nav>
{"".join(stages)}
<footer>Исторические измерения <a href="{url}">NASA Ames</a>.
В холодной серии исключено записей с нулевой или отсутствующей ёмкостью: {cold.skipped}.
Номера циклов сохранены.</footer>
</main><script>{SCRIPT}</script></html>""",
        encoding="utf-8",
    )


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output", type=Path, default=Path("cold-replay.html"))
    parser.add_argument("--warm-fraction", type=float, default=0.4)
    parser.add_argument("--checkpoints", type=float, nargs="+", default=(0.15, 0.25, 0.4))
    parser.add_argument("--threshold", type=float, default=0.8)
    args = parser.parse_args()
    try:
        warm = load_cell(args.data_dir / "B0005.mat")
        cold = load_cell(args.data_dir / "B0048.mat")
        results = replay(
            warm,
            cold,
            warm_fraction=args.warm_fraction,
            checkpoints=tuple(args.checkpoints),
            threshold=args.threshold,
        )
        write_report(args.output, warm, cold, results)
    except FileNotFoundError as error:
        parser.error(f"{error}. Download the data with python -m otwin_hybrid.nasa_data")
    except ValueError as error:
        parser.error(str(error))
    print(args.output.resolve())


if __name__ == "__main__":
    main()
