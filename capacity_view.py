"""Reproduce the first held-out synthetic gate paths as an offline HTML figure."""

import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from capacity_experiment import make_study, TicketGates, WARMUP
from capacity_silence import fit_modes
from model import load_draws


def paths(calendar, config):
    end = config["train_end"]
    train = slice(WARMUP, end)
    series = {}
    for case in ("switch", "weak", "null"):
        study = make_study(calendar, case, config["seed"], config["choices"])
        values = {"truth": study.oracle[end:, :2].T.tolist()}
        for width in (0, 6, 21):
            model = TicketGates(width, config["model_seed"])
            model.fit(study.context[train], study.features[train], study.labels[train])
            values[str(width)] = np.round(model.gates(study.context[end:])[:, :2].T, 5).tolist()
        _, selected = fit_modes(study.context, study.features, study.labels, end, config["model_seed"])
        values["filtered6"] = np.round(selected["filtered6"][:, :2].T, 5).tolist()
        series[case] = values
    return series


PAGE = """<!doctype html>
<html lang="pl"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Jak sieć włącza i wycisza cechę</title>
<style>
body{max-width:970px;background:#f6f7f3;color:#193539;font:16px/1.5 system-ui;margin:4vh auto;padding:0 4vw}
h1{font-size:clamp(23px,4vw,36px);line-height:1.2;margin:.5em 0}
small{font-weight:600;letter-spacing:.08em;color:#35605e}
section{background:white;border:1px solid #d5dfdc;border-radius:16px;padding:2.5%;margin:16px 0}
form,header,footer{display:flex;flex-wrap:wrap;gap:14px;align-items:center}
label{font-weight:600;font-size:14px}select{display:block;color:#193539;padding:8px 12px;border:1px solid #adc1bd;border-radius:7px;background:white;font-size:15px}
svg{display:block;width:100%;margin:10px 0} header{justify-content:space-between}
input{flex:1;accent-color:#147d76}output{font-variant-numeric:tabular-nums}
p{max-width:82ch}b{color:#147d76}strong{color:#ac4720}
</style>
<small>Z_NUMBERS · TEST SYNTETYCZNY</small>
<h1>Jak sieć włącza i wycisza cechę</h1>
<p>Porównaj wagę nadaną przez generator z wagą, której nauczył się model. Wartość dodatnia promuje cechę, zero ją wycisza, a ujemna odwraca jej wpływ.</p>
<form>
<label>Reguła<select id="case"><option value="switch">Silna i zmienna</option><option value="weak">Słaba i zmienna</option><option value="null">Brak reguły</option></select></label>
<label>Cecha<select id="feature"><option value="1">Równoodległa trójka</option><option value="0">Sąsiednia para</option></select></label>
<label>Model<select id="width"><option value="filtered6">6 neuronów z filtrem</option><option value="6">6 neuronów</option><option value="21">21 neuronów</option><option value="0">Waga stała</option></select></label>
</form>
<section>
<header><b>━━ Reguła generatora</b><strong>┄┄ Waga modelu</strong><output id="error"></output></header>
<svg viewBox="0 0 920 320" role="img" aria-label="Wagi cechy w kolejnych losowaniach testowych"></svg>
<footer><label for="start">Fragment testu</label><input id="start" type="range" min="0" value="0" step="1"><output id="window"></output></footer>
</section>
<p id="info"></p>
<p>Pierwsza z ośmiu sztucznych historii drugiej serii, po 32 piątki do wyboru. Wagi obliczono przed ujawnieniem każdego wyniku. Na wykresie są wyłącznie losowania po zakończeniu treningu. Warianty z 21 neuronami i stałą wagą dodano dla porównania na tej samej historii. Oś pionowa dopasowuje się do wybranej próby.</p>
<script>
const data=SERIES_DATA;
const el=id=>document.getElementById(id);
function plot(){
 const series=data[el("case").value], f=Number(el("feature").value);
 const a=series.truth[f], b=series[el("width").value][f], n=Math.min(a.length,104);
 el("start").max=a.length-n;
 const s=Number(el("start").value);
 el("window").value=(s+1)+"–"+(s+n)+" z "+a.length;
 const max=Math.ceil(4*Math.max(.2,...a.map(Math.abs),...b.map(Math.abs)))/4;
 const y=v=>150-128*v/max, x=i=>64+840*i/(n-1);
 let parts=[];
 for(let j=-2;j<=2;j++){
   const tick=max*j/2, z=y(tick);
   parts.push(`<path d="M64 ${z}H905" stroke="${j?"#dce4e2":"#728d89"}"/><text x="54" y="${z+5}" font-size="15" text-anchor="end">${tick.toFixed(2).replace(".",",")}</text>`);
 }
 for(let i=0;i<n;i+=13) parts.push(`<text x="${x(i)}" y="306" text-anchor="middle" font-size="15">${s+i+1}</text>`);
 const points=v=>v.slice(s,s+n).map((u,i)=>x(i)+","+y(u)).join(" ");
 parts.push(`<polyline points="${points(a)}" stroke="#147d76" stroke-width="3.5" fill="none"/><polyline points="${points(b)}" stroke="#b0461d" stroke-width="2.8" stroke-dasharray="6 3" fill="none"/>`);
 document.querySelector("svg").innerHTML=parts.join("");
 const err=a.reduce((r,v,i)=>r+Math.abs(v-b[i]),0)/a.length;
 el("error").value="Średni błąd w całym teście "+err.toFixed(3).replace(".",",");
 el("info").textContent=el("case").value=="null"?"Generator losuje równomiernie. Każde odchylenie wagi od zera jest zbędne.":(f?"Wpływ trójki zmienia się w cyklu 52 losowań.":"Wpływ pary zależy od położenia indeksu poprzedniej piątki w dostępnej puli.")+" Model dostaje te informacje o kontekście i sam dopasowuje zależność.";
}
document.querySelector("form").onchange=plot;el("start").oninput=plot;plot();
</script></html>"""


if __name__ == "__main__":
    directory = Path("artifacts/set_capacity")
    config = json.loads((directory / "filtered/report.json").read_text())
    calendar = load_draws("tylkoexcel")
    with threadpool_limits(limits=1):
        output = paths(calendar.iloc[:config["train_end"] + config["test"]], config)
    (directory / "gates.html").write_text(
        PAGE.replace("SERIES_DATA", json.dumps(output, allow_nan=False)), encoding="utf-8")
