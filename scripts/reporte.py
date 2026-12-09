import datetime
import html
import json
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
REPORT_DIR = ARTIFACTS_DIR / "reporte"

MODEL_NAMES = {
    1: "Regresión Lineal",
    2: "MLP",
    3: "CNN",
}


def fmt_ts(ts: float) -> str:
    if not ts or ts <= 0:
        return "—"
    return datetime.datetime.fromtimestamp(ts).strftime("%d/%m/%Y %H:%M:%S")


def fmt_cfg(cfg: dict) -> str:
    if not cfg:
        return "—"
    if "model" in cfg:
        return f"{cfg.get('model')} | α={cfg.get('alpha')} | norm={cfg.get('normalize')}"
    if "variant" in cfg:
        return f"{cfg.get('variant')} | α={cfg.get('alpha')} | norm={cfg.get('normalize')}"
    if "hidden_layers" in cfg:
        return f"capas={cfg.get('hidden_layers')} | lr={cfg.get('lr')} | épocas={cfg.get('epochs')}"
    if "filters" in cfg:
        return f"filtros={cfg.get('filters')} | {cfg.get('image_size')}px | lr={cfg.get('lr')} | épocas={cfg.get('epochs')}"
    return json.dumps(cfg)


def fmt_metrics(m: dict) -> str:
    if not m:
        return "—"
    parts = []
    if "val_rmse" in m:
        parts.append(f"val_RMSE={m['val_rmse']:.2f}")
    if "val_r2" in m:
        parts.append(f"val_R²={m['val_r2']:.3f}")
    if "test_rmse" in m:
        parts.append(f"test_RMSE={m['test_rmse']:.2f}")
    if "test_r2" in m:
        parts.append(f"test_R²={m['test_r2']:.3f}")
    if "val_accuracy" in m:
        parts.append(f"val_Acc={m['val_accuracy']*100:.1f}%")
    if "test_accuracy" in m:
        parts.append(f"test_Acc={m['test_accuracy']*100:.1f}%")
    if "elapsed_sec" in m:
        parts.append(f"t={m['elapsed_sec']:.2f}s")
    return " · ".join(parts)


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    state_file = ARTIFACTS_DIR / "state" / "coordinator_state.json"
    if not state_file.exists():
        print("[REPORTE] No existe coordinator_state.json aún.")
        return

    state = json.loads(state_file.read_text(encoding="utf-8"))
    jobs_raw = list(state.get("jobs", {}).values())

    rows = []
    counts = {"PENDING": 0, "RUNNING": 0, "COMPLETED": 0, "FAILED": 0, "REASSIGNED": 0}
    total_reassigned = 0
    workers_seen = set()

    for j in jobs_raw:
        st = j.get("status", "PENDING")
        counts[st] = counts.get(st, 0) + 1
        total_reassigned += int(j.get("reassigned_count", 0))
        if j.get("worker_id"):
            workers_seen.add(j["worker_id"])
        metrics = {}
        if j.get("metrics_json"):
            try:
                metrics = json.loads(j["metrics_json"])
            except Exception:
                pass
        rows.append({
            "job_id": j["job_id"],
            "model": MODEL_NAMES.get(j.get("model_type"), "Desconocido"),
            "config": j.get("config", {}),
            "status": st,
            "worker": j.get("worker_id") or "—",
            "attempt": j.get("attempt", 0),
            "reassigned": j.get("reassigned_count", 0),
            "created": j.get("created_at", 0.0),
            "started": j.get("started_at", 0.0),
            "finished": j.get("finished_at", 0.0),
            "metrics": metrics,
        })

    rows.sort(key=lambda r: (r["model"], r["created"]))

    completed_metrics = [r["metrics"] for r in rows if r["status"] == "COMPLETED" and r["metrics"]]
    lineals = [m for m in completed_metrics if m.get("model_type") == "linear_regression"]
    mlps = [m for m in completed_metrics if m.get("model_type") == "mlp"]
    cnns = [m for m in completed_metrics if m.get("model_type") == "cnn"]

    best_lin = min(lineals, key=lambda m: m.get("test_rmse", 1e9)) if lineals else None
    best_mlp = min(mlps, key=lambda m: m.get("test_rmse", 1e9)) if mlps else None
    best_cnn = max(cnns, key=lambda m: m.get("test_accuracy", 0.0)) if cnns else None

    base_file = ARTIFACTS_DIR / "baseline" / "baseline_summary.json"
    t_base = json.loads(base_file.read_text(encoding="utf-8"))["t_base_sec"] if base_file.exists() else None
    bench_rows = []
    if (ARTIFACTS_DIR / "benchmarks").exists():
        for bf in sorted((ARTIFACTS_DIR / "benchmarks").glob("dist_*.json")):
            bd = json.loads(bf.read_text(encoding="utf-8"))
            t_d = bd["t_distribuido_sec"]
            pct = ((t_base - t_d) / t_base * 100.0) if t_base else None
            bench_rows.append({
                "archivo": bf.name,
                "label": bd.get("nodes_label", "—"),
                "completed": bd.get("completed", 0),
                "total": bd.get("total_jobs", 0),
                "t_sec": t_d,
                "pct": pct,
            })

    bench_rows.sort(key=lambda b: b["label"])
    now_str = datetime.datetime.now().strftime("%d/%m/%Y %H:%M:%S")

    # ---------------- 1. MARKDOWN ----------------
    md_lines = [
        "# Reporte General - Entrenamiento Distribuido (nuScenes)",
        f"**Generado:** {now_str}  ",
        f"**Nodos participantes:** {', '.join(sorted(workers_seen)) or 'Ninguno'}  ",
        f"**Trabajos totales:** {len(rows)} | **Completados:** {counts['COMPLETED']} | **Fallidos:** {counts['FAILED']} | **Reasignaciones:** {total_reassigned}",
        "",
        "## 1. Mejores Modelos (Grid Search)",
    ]
    if best_lin:
        md_lines.append(f"- **Mejor Regresión Lineal (`{best_lin['job_id']}`):** {fmt_cfg(best_lin)} | `test_RMSE={best_lin.get('test_rmse'):.2f}`, `test_R²={best_lin.get('test_r2'):.3f}`, `val_RMSE={best_lin.get('val_rmse'):.2f}`")
    if best_mlp:
        md_lines.append(f"- **Mejor MLP (`{best_mlp['job_id']}`):** {fmt_cfg(best_mlp)} | `test_RMSE={best_mlp.get('test_rmse'):.2f}`, `test_R²={best_mlp.get('test_r2'):.3f}`, `val_RMSE={best_mlp.get('val_rmse'):.2f}`")
    if best_cnn:
        md_lines.append(f"- **Mejor CNN (`{best_cnn['job_id']}`):** {fmt_cfg(best_cnn)} | `test_Acc={best_cnn.get('test_accuracy')*100:.1f}%`, `val_Acc={best_cnn.get('val_accuracy')*100:.1f}%`")

    md_lines.extend(["", "## 2. Tiempos y Reducción (%)"])
    if t_base:
        md_lines.append(f"- **Baseline sin distribuir ($T_{{base}}$):** `{t_base:.2f} s`")
    if bench_rows:
        md_lines.append("| Configuración | Completados | Tiempo (s) | Reducción (%) |")
        md_lines.append("|---|---:|---:|---:|")
        for b in bench_rows:
            pct_s = f"{b['pct']:.2f}%" if b["pct"] is not None else "Pendiente T_base"
            md_lines.append(f"| {b['label']} | {b['completed']}/{b['total']} | {b['t_sec']:.2f}s | {pct_s} |")
    else:
        md_lines.append("Sin corridas de benchmark registradas aún.")

    md_lines.extend([
        "",
        "## 3. Detalle Completo de Trabajos",
        "| Job ID | Modelo | Configuración | Estado | Nodo (Intento) | Inicio | Fin | Métricas |",
        "|---|---|---|---|---|---|---|---|",
    ])
    for r in rows:
        md_lines.append(
            f"| `{r['job_id']}` | {r['model']} | {fmt_cfg(r['config'])} | {r['status']} | "
            f"{r['worker']} (#{r['attempt']}) | {fmt_ts(r['started'])} | {fmt_ts(r['finished'])} | {fmt_metrics(r['metrics'])} |"
        )

    md_path = REPORT_DIR / "REPORTE_GENERAL.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    # ---------------- 2. HTML IMPRIMIBLE A PDF ----------------
    plot_tags = []
    for img_name, caption in [
        ("reduccion_tiempo.png", "Reducción de Tiempo de Entrenamiento"),
        ("comparacion_lineal_vs_mlp.png", "Comparación Lineal vs MLP"),
        ("matriz_confusion_cnn.png", "Matriz de Confusión CNN"),
        ("muestras_nuscenes.png", "Muestras de Recortes nuScenes"),
    ]:
        if (ARTIFACTS_DIR / "plots" / img_name).exists():
            plot_tags.append(
                f'<div class="plot-card"><img src="../plots/{img_name}" alt="{caption}"><p>{caption}</p></div>'
            )

    table_rows_html = "\n".join(
        f"<tr>"
        f"<td class='mono'>{html.escape(r['job_id'])}</td>"
        f"<td><b>{html.escape(r['model'])}</b><br><small>{html.escape(fmt_cfg(r['config']))}</small></td>"
        f"<td><span class='st st-{r['status']}'>{r['status']}</span>"
        f"{' <span class=\"re\">REASIGNADO ×'+str(r['reassigned'])+'</span>' if r['reassigned'] else ''}</td>"
        f"<td class='mono'>{html.escape(r['worker'])} (#{r['attempt']})</td>"
        f"<td><small>Ini: {fmt_ts(r['started'])}<br>Fin: {fmt_ts(r['finished'])}</small></td>"
        f"<td>{html.escape(fmt_metrics(r['metrics']))}</td>"
        f"</tr>"
        for r in rows
    )

    bench_html = ""
    if t_base or bench_rows:
        b_trs = ""
        if t_base:
            b_trs += f"<tr><td><b>Baseline (Sin distribuir)</b></td><td>34/34</td><td>{t_base:.2f} s</td><td>—</td></tr>"
        for b in bench_rows:
            pct_s = f"<b>-{b['pct']:.2f}%</b>" if b["pct"] is not None else "Falta T_base"
            b_trs += f"<tr><td>{html.escape(b['label'])}</td><td>{b['completed']}/{b['total']}</td><td>{b['t_sec']:.2f} s</td><td>{pct_s}</td></tr>"
        bench_html = f"<h2>2. Tiempos y Reducción (%)</h2><table><thead><tr><th>Configuración</th><th>Trabajos</th><th>Tiempo</th><th>Reducción</th></tr></thead><tbody>{b_trs}</tbody></table>"

    html_doc = f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="UTF-8">
<title>Reporte General - Sistema Distribuido nuScenes</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; color: #0f172a; max-width: 1150px; margin: 30px auto; padding: 0 20px; line-height: 1.45; }}
  h1 {{ margin-bottom: 4px; }}
  h2 {{ margin-top: 32px; border-bottom: 2px solid #e2e8f0; padding-bottom: 6px; }}
  .meta {{ color: #475569; margin-bottom: 20px; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 12px; margin-bottom: 24px; }}
  .kpi {{ background: #f8fafc; border: 1px solid #cbd5e1; border-radius: 8px; padding: 12px 16px; }}
  .kpi small {{ color: #64748b; text-transform: uppercase; font-size: 0.75rem; }}
  .kpi b {{ display: block; font-size: 1.6rem; margin-top: 2px; }}
  .best-box {{ background: #f0f9ff; border: 1px solid #bae6fd; border-radius: 8px; padding: 14px 18px; }}
  .plots {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(420px, 1fr)); gap: 18px; margin-top: 16px; }}
  .plot-card {{ border: 1px solid #e2e8f0; border-radius: 8px; padding: 10px; text-align: center; background: #fff; }}
  .plot-card img {{ max-width: 100%; height: auto; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 12px; font-size: 0.85rem; }}
  th, td {{ border: 1px solid #cbd5e1; padding: 8px 10px; text-align: left; vertical-align: top; }}
  th {{ background: #f1f5f9; }}
  thead {{ display: table-header-group; }}
  .plot-card, .best-box, tr {{ break-inside: avoid; page-break-inside: avoid; }}
  .mono {{ font-family: ui-monospace, monospace; font-size: 0.8rem; }}
  .st {{ padding: 2px 7px; border-radius: 4px; font-weight: 600; font-size: 0.75rem; }}
  .st-COMPLETED {{ background: #dcfce7; color: #166534; }}
  .st-FAILED {{ background: #fee2e2; color: #991b1b; }}
  .re {{ background: #f3e8ff; color: #6b21a8; padding: 2px 6px; border-radius: 4px; font-size: 0.72rem; font-weight: 600; }}
  @media print {{
    .no-print {{ display: none; }}
    body {{ margin: 10px; }}
    .plots {{ display: block; }}
    .plot-card {{ margin-bottom: 18px; }}
  }}
</style>
</head>
<body>
  <div style="display:flex;justify-content:space-between;align-items:center;">
    <div>
      <h1>Reporte General del Sistema Distribuido</h1>
      <div class="meta">Generado el {now_str} · Nodos: {", ".join(sorted(workers_seen)) or "Ninguno"}</div>
    </div>
    <button class="no-print" onclick="window.print()" style="padding:10px 16px;background:#2563eb;color:#fff;border:none;border-radius:6px;cursor:pointer;font-weight:600;">Imprimir / Guardar PDF</button>
  </div>

  <div class="kpis">
    <div class="kpi"><small>Total Trabajos</small><b>{len(rows)}</b></div>
    <div class="kpi"><small>Completados</small><b style="color:#16a34a">{counts['COMPLETED']}</b></div>
    <div class="kpi"><small>Reasignaciones</small><b style="color:#d97706">{total_reassigned}</b></div>
    <div class="kpi"><small>Fallidos</small><b style="color:#dc2626">{counts['FAILED']}</b></div>
  </div>

  <h2>1. Mejores Configuraciones Encontradas</h2>
  <div class="best-box">
    <ul>
      <li><b>Mejor Regresión Lineal:</b> {html.escape(fmt_cfg(best_lin)) if best_lin else '—'} → {html.escape(fmt_metrics(best_lin)) if best_lin else ''}</li>
      <li><b>Mejor MLP:</b> {html.escape(fmt_cfg(best_mlp)) if best_mlp else '—'} → {html.escape(fmt_metrics(best_mlp)) if best_mlp else ''}</li>
      <li><b>Mejor CNN:</b> {html.escape(fmt_cfg(best_cnn)) if best_cnn else '—'} → {html.escape(fmt_metrics(best_cnn)) if best_cnn else ''}</li>
    </ul>
  </div>

  {bench_html}

  <h2>3. Gráficas Generadas</h2>
  <div class="plots">{''.join(plot_tags) or '<p>Ejecuta scripts/graficas.py primero.</p>'}</div>

  <h2>4. Tabla Completa de Entrenamientos</h2>
  <table>
    <thead><tr><th>Job ID</th><th>Modelo / Config</th><th>Estado</th><th>Nodo</th><th>Fecha y Hora</th><th>Métricas</th></tr></thead>
    <tbody>{table_rows_html}</tbody>
  </table>
</body>
</html>
"""
    html_path = REPORT_DIR / "REPORTE_GENERAL.html"
    html_path.write_text(html_doc, encoding="utf-8")

    print(f"[REPORTE] Generado Markdown: {md_path}")
    print(f"[REPORTE] Generado HTML (imprimible a PDF): {html_path}")


if __name__ == "__main__":
    main()