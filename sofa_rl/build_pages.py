"""
Build the static demo page served by GitHub Pages (docs/ at the repository root).

    python sofa_rl/build_pages.py

It reuses the Gradio app's 3D figure, so the page shows the same recorded SOFA insertions
(v2, v1, nominal schedule) with Play and a step slider, plus the results table and figures.
No server is needed to view it; running SOFA live still needs `python sofa_rl/app.py`.
"""
import html
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import app  # noqa: E402  (builds the Gradio UI object but does not launch it)

DOCS = os.path.join(os.path.dirname(HERE), 'docs')
REPO_URL = 'https://github.com/jaomaitun-ctrl/SoftRobot-Ventricle-PPO'

os.makedirs(DOCS, exist_ok=True)
for f in ('learning_curves.png', 'trajectories.png'):
    shutil.copy(os.path.join(HERE, 'figures', f), os.path.join(DOCS, f))

fig = app.figure(list(app.RUNS))
fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', height=640)
plot = fig.to_html(include_plotlyjs='cdn', full_html=False, auto_play=False, div_id='replay',
                   config=dict(displaylogo=False, responsive=True))

rows = []
for label in app.RUNS:
    rec = app.REC[label]
    dep, _, dev = app.metrics(rec, len(rec['rods']) - 1)
    ok = rec['goal_err'] <= 3
    rows.append(f'<tr><td><span class="sw" style="background:{app.RUNS[label][2]}"></span>{html.escape(label)}</td>'
                f'<td>{dep:.0f}</td><td>{rec["goal_err"]:.2f}</td><td>{dev:.2f}</td>'
                f'<td>{"✓ yes" if ok else "✕ no"}</td></tr>')
ev = app.ev
ev_head = ''.join(f'<th>{html.escape(h)}</th>' for h in ev['header'])
ev_rows = ''.join('<tr>' + ''.join(f'<td>{html.escape(c)}</td>' for c in r) + '</tr>' for r in ev['rows'])

page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Soft-Robot Ventricle PPO</title>
<style>
  :root {{ --bg:#ffffff; --ink:#16181d; --muted:#5b6170; --line:#e3e5ea; --card:#f6f7f9; --link:#1f6fd1; }}
  @media (prefers-color-scheme: dark) {{
    :root {{ --bg:#101216; --ink:#e8eaee; --muted:#a0a6b3; --line:#2a2e36; --card:#181b21; --link:#6aa8ff; }}
  }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; background:var(--bg); color:var(--ink);
         font:16px/1.55 -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif; }}
  main {{ max-width:1100px; margin:0 auto; padding:32px 16px 64px; }}
  h1 {{ font-size:1.9rem; line-height:1.2; margin:0 0 8px; }}
  h2 {{ font-size:1.25rem; margin:40px 0 8px; }}
  p {{ margin:8px 0; }}
  .muted {{ color:var(--muted); font-size:.92rem; }}
  a {{ color:var(--link); }}
  .links a {{ margin-right:16px; }}
  .card {{ background:#ffffff; border:1px solid var(--line); border-radius:10px; padding:8px; margin-top:12px; }}
  .scroll {{ overflow-x:auto; }}
  table {{ border-collapse:collapse; width:100%; font-size:.93rem; font-variant-numeric:tabular-nums; }}
  th, td {{ text-align:left; padding:8px 10px; border-bottom:1px solid var(--line); white-space:nowrap; }}
  th {{ color:var(--muted); font-weight:600; }}
  .sw {{ display:inline-block; width:12px; height:12px; border-radius:3px; margin-right:8px; vertical-align:-1px; }}
  img {{ max-width:100%; height:auto; display:block; background:#fff; border-radius:6px; }}
</style>
</head>
<body>
<main>
  <h1>Soft-robot navigation in the brain ventricles with deep RL</h1>
  <p>A two-section pneumatic soft robot enters at Kocher's point (rigid sheath along K → F) and is steered by a
     PPO policy to a target 80 mm along the planned path of patient 44 (right lateral ventricle), simulated in SOFA.
     <b>v1</b> rewards the tip only; <b>v2</b> also scores how far the robot body is from the path.</p>
  <p class="links"><a href="{REPO_URL}">Code and notebook on GitHub</a>
     <a href="https://raw.githubusercontent.com/jaomaitun-ctrl/SoftRobot-Ventricle-PPO/main/sofa_rl/summary.pdf">2-page summary (PDF)</a></p>

  <h2>3D replay</h2>
  <p class="muted">Recorded SOFA insertions with the deterministic policies. Press ▶ Play or drag the slider;
     drag to rotate, scroll to zoom, click a legend entry to hide or show it.</p>
  <div class="card">{plot}</div>
  <div class="scroll"><table>
    <tr><th>Controller</th><th>Inserted (mm)</th><th>Goal error (mm)</th><th>Body off path (mm)</th><th>Success (≤ 3 mm)</th></tr>
    {''.join(rows)}
  </table></div>

  <h2>Training and evaluation</h2>
  <img src="learning_curves.png" alt="Learning curves of PPO v1 and v2: success rate, goal error and body-to-path distance against training steps">
  <div class="scroll" style="margin-top:16px"><table><tr>{ev_head}</tr>{ev_rows}</table></div>
  <p class="muted">train = last 20k training steps; det = deterministic policy; eval = 30 new episodes with sampled
     actions (seed 7). Errors in mm. Results come from one anatomy used for both training and testing.</p>

  <h2>Trajectories</h2>
  <img src="trajectories.png" alt="Robot trajectories of v1, v2 and the nominal schedule relative to the planned path">

  <p class="muted" style="margin-top:40px">This page is static: it replays saved SOFA runs. To run SOFA live with a
     policy, clone the repository and start <code>python sofa_rl/app.py</code> (needs the SOFA build described in
     <code>sofa_rl/ENVIRONMENT.md</code>).</p>
</main>
</body>
</html>
"""
open(os.path.join(DOCS, 'index.html'), 'w').write(page)
open(os.path.join(DOCS, '.nojekyll'), 'w').close()
print('wrote', os.path.join(DOCS, 'index.html'), f'{os.path.getsize(os.path.join(DOCS, "index.html")) / 1e6:.1f} MB')
