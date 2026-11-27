"""Architecture figure of the BasicAnalysis desktop application (SVG)."""
import sys, textwrap
from xml.sax.saxutils import escape as esc

W, H = 1200, 790
NAVY = '#1f4e79'; BLUE = '#245887'; INK = '#1d1d1d'; MUTED = '#5b6573'
WHY = '#8a4b08'
out = []
def add(s): out.append(s)

def text(x, y, s, size=11.5, weight='normal', color=INK, style='normal', anchor='start'):
    add('<text x="%g" y="%g" font-size="%g" font-weight="%s" font-style="%s" fill="%s" text-anchor="%s">%s</text>'
        % (x, y, size, weight, style, color, anchor, esc(s)))

def lines(x, y, s, width, size=11, color=INK, style='normal', lh=None, weight='normal', anchor='start'):
    lh = lh or size * 1.3
    for i, l in enumerate(textwrap.wrap(s, width)):
        text(x, y + i * lh, l, size, weight, color, style, anchor)
    return y + len(textwrap.wrap(s, width)) * lh

def box(x, y, w, h, fill='#ffffff', stroke=BLUE, dashed=False, rx=8, sw=1.4):
    add('<rect x="%g" y="%g" width="%g" height="%g" rx="%g" fill="%s" stroke="%s" stroke-width="%g"%s/>'
        % (x, y, w, h, rx, fill, stroke, sw, ' stroke-dasharray="6 4"' if dashed else ''))

def header(x, y, w, label, fill=NAVY):
    add('<rect x="%g" y="%g" width="%g" height="34" rx="8" fill="%s"/>' % (x, y, w, fill))
    text(x + w / 2, y + 22, label, 14, 'bold', '#ffffff', anchor='middle')

def arrow(x1, y1, x2, y2, color=BLUE, dashed=False, both=False):
    add('<line x1="%g" y1="%g" x2="%g" y2="%g" stroke="%s" stroke-width="2"%s marker-end="url(#ah)"%s/>'
        % (x1, y1, x2, y2, color, ' stroke-dasharray="6 4"' if dashed else '',
           ' marker-start="url(#ahs)"' if both else ''))

def chip(x, y, w, h, title, body, why=None, dashed=False, fill='#f3f7fb', bw=None):
    box(x, y, w, h, fill=fill, dashed=dashed, rx=6, sw=1.2)
    text(x + 10, y + 19, title, 12.5, 'bold', NAVY)
    yy = lines(x + 10, y + 36, body, bw or int((w - 18) / 6.1), 10.8)
    if why:
        lines(x + 10, yy + 2, why, bw or int((w - 18) / 5.9), 10.3, WHY, 'italic')

add('<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" viewBox="0 0 %d %d" '
    'font-family="DejaVu Sans, Helvetica, Arial, sans-serif">' % (W, H, W, H))
add('<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
    '<path d="M0,0 L10,5 L0,10 z" fill="%s"/></marker>'
    '<marker id="ahs" viewBox="0 0 10 10" refX="1" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
    '<path d="M10,0 L0,5 L10,10 z" fill="%s"/></marker></defs>' % (BLUE, BLUE))
add('<rect width="%d" height="%d" fill="#ffffff"/>' % (W, H))

text(W / 2, 36, 'BasicAnalysis Desktop: architecture and technology choices', 18, 'bold', NAVY, anchor='middle')
# ---------------- Cluster column ----------------
CX, CW = 20, 290
box(CX, 60, CW, 640, fill='#f6f7f9', stroke='#9aa5b4')
header(CX, 60, CW, 'CLUSTER  (unchanged)', fill='#5b6b80')
chip(CX + 12, 108, CW - 24, 62, 'Traces', '.prv .pcf .row from Extrae or nsys2prv; large, stay here', fill='#ffffff')
arrow(CX + CW / 2, 170, CX + CW / 2, 190)
chip(CX + 12, 192, CW - 24, 112, 'BasicAnalysis core (Python)',
     'modelfactors.py + paramedir: metrics, performance models, CSV and HTML report',
     'Why: clusters have no GUI and users cannot install software; scripts as today', fill='#ffffff')
arrow(CX + CW / 2, 304, CX + CW / 2, 330)
box(CX + 12, 332, CW - 24, 250, fill='#ffffff', stroke=NAVY, sw=2)
text(CX + 22, 354, 'Results folder = the contract', 12.5, 'bold', NAVY)
y = 376
for t, d in [('results.json', 'every metric, trace and model; versioned schema (new, Phase 1)'),
             ('HTML report', 'static, single file: users without the app get everything'),
             ('CSV files', 'as today, for scripts and spreadsheets'),
             ('cfgs-report/', 'Paraver cfgs written for these traces')]:
    text(CX + 22, y, t, 11.5, 'bold')
    y = lines(CX + 22, y + 15, d, 42, 10.6, MUTED) + 8
lines(CX + 22, y + 4, 'Why: the app never needs the large traces or recomputes the metrics', 44, 10.3, WHY, 'italic')
lines(CX + 12, 610, 'Same results.json for the app, user scripts and the future MCP server.', 46, 10.5, MUTED, 'italic')


# ---------------- Laptop column ----------------
LX, LW = 388, 576
box(LX, 60, LW, 640, fill='#fbfcfe', stroke=NAVY, sw=2)
header(LX, 60, LW, 'LAPTOP: BasicAnalysis Desktop  (Tauri v2)')
lines(LX + 14, 112, 'Why Tauri: native installer that uses the system WebView (deb 4.3 MB, no bundled browser) '
      'and a Rust backend that can run the BSC tools; the same framework as MemDive (BSC).',
      96, 10.5, WHY, 'italic')

# front end
FY = 148
box(LX + 10, FY, LW - 20, 262, fill='#eef4fa', stroke=BLUE)
text(LX + 22, FY + 21, 'Front end: React app in the system WebView', 13, 'bold', NAVY)
text(LX + 22, FY + 38, 'WebKitGTK (Linux) · WKWebView (macOS) · WebView2 (Windows)', 10.5, color=MUTED)
cw, gap = 172, 10
xs = [LX + 20 + i * (cw + gap) for i in range(3)]
chips = [
    ('React 19', 'each view and panel is a component; shared selection', 'Why: ecosystem, docking libraries'),
    ('dockview', 'dockable panels: side by side, tabs, user layout', 'Why: several views at once (as MemDive)'),
    ('Plotly.js', 'zoomable scaling and counter plots', 'Why: same library as the HTML report'),
    ('KaTeX', 'formulas of the metrics in LaTeX', 'Why: fast, works offline'),
    ('definitions.yaml', 'metric guidance: meaning, causes, next steps', 'Why: one source for report and app'),
    ('Vite', 'build and dev server; same UI runs in a browser', 'Why: test without the backend'),
]
for i, (t, b, w) in enumerate(chips):
    chip(xs[i % 3], FY + 50 + (i // 3) * 98, cw, 90, t, b, w, fill='#ffffff', bw=27)
# views line
text(LX + 22, FY + 251, 'Views = the HTML report: menu of views, efficiency tables, threshold slider, metric details, scaling plots',
     10.3, color=INK)

# IPC band
IY = 430
box(LX + 10, IY, LW - 20, 52, fill='#fff7e6', stroke='#c98a1b', rx=6)
text(LX + 22, IY + 20, 'Tauri IPC: commands (invoke) + events', 12.5, 'bold', '#7a4f00')
text(LX + 22, IY + 40, 'open_results(path)   ·   open_paraver(results, trace, cfg)   ·   capabilities: only these', 10.8, color=INK)
arrow(LX + LW / 2 - 60, FY + 262, LX + LW / 2 - 60, IY, both=True)
arrow(LX + LW / 2 - 60, IY + 52, LX + LW / 2 - 60, 500, both=True)

# backend
BY = 500
box(LX + 10, BY, LW - 20, 190, fill='#eef4fa', stroke=BLUE)
text(LX + 22, BY + 21, 'Rust backend', 13, 'bold', NAVY)
lines(LX + 130, BY + 21, 'Why: does what a web page cannot (files, processes, SSH, MCP); kept small, metric logic stays in Python',
      70, 10.3, WHY, 'italic')
bw2 = (LW - 44) / 2
items = [
    ('Results', 'read results.json, check the schema', False),
    ('Processes', 'start tools with argument lists, no shell', False),
    ('Analysis project', 'runs, assessment, evidence (Phase 4)', True),
    ('SSH to the cluster', 'run and copy results back (Phase 7)', True),
    ('MCP server', 'project as tools for AI assistants (Phase 8)', True),
    ('Tool adapters', 'actions.yaml: loss -> tool -> result (3, 5)', True),
]
for i, (t, b, d) in enumerate(items):
    x = LX + 20 + (i % 2) * (bw2 + 4)
    yy = BY + 50 + (i // 2) * 46
    box(x, yy, bw2, 40, fill='#ffffff', dashed=d, rx=5, sw=1.1)
    text(x + 8, yy + 16, t, 11.5, 'bold', NAVY)
    text(x + 8, yy + 32, b, 10.3, color=MUTED)

# arrow results -> backend
arrow(CX + CW - 12, 560, 398, 560)
text(349, 546, 'scp / rsync', 10.5, 'bold', BLUE, anchor='middle')
text(349, 578, '(SSH: Phase 7)', 9.8, color=MUTED, anchor='middle')

# ---------------- Tools column ----------------
TX, TW = 1000, 180
box(TX, 60, TW, 640, fill='#f6f7f9', stroke='#9aa5b4')
header(TX, 60, TW, 'BSC TOOLS', fill='#5b6b80')
text(TX + TW / 2, 112, 'sidecars, not bundled;', 10.5, color=MUTED, anchor='middle')
text(TX + TW / 2, 126, 'paths in the settings', 10.5, color=MUTED, anchor='middle')
tools = [
    ('wxparaver + cfg', 'Open in Paraver from a metric (Phase 3, works)', False),
    ('paramedir', 'run cfgs, cut traces (3, 6)', True),
    ('Dimemas', 'network what-if for Communication (5)', True),
    ('Clustering', 'IPC x Instructions per region (5)', True),
    ('BasicAnalysis', 're-run on cut traces (6)', True),
    ('AI assistant', 'MCP client (8)', True),
]
for i, (t, b, d) in enumerate(tools):
    yy = 142 + i * 88
    chip(TX + 10, yy, TW - 20, 78, t, b, dashed=d, fill='#ffffff', bw=24)
arrow(LX + LW - 10, 600, TX + 10, 600, both=True)
text((LX + LW + TX) / 2 - 2, 590, 'run', 10.5, 'bold', BLUE, anchor='middle')

# ---------------- Legend ----------------
LY = 728
box(20, LY - 14, 26, 18, fill='#ffffff', rx=3, sw=1.2)
text(54, LY, 'in the prototype (feature/desktop-app)', 11)
box(330, LY - 14, 26, 18, fill='#ffffff', dashed=True, rx=3, sw=1.2)
text(364, LY, 'planned (phase of the design note)', 11)
text(640, LY, 'Why: reason for the technology choice', 11, style='italic', color=WHY)
text(20, LY + 30, 'Rule: the analysis stays on the cluster; the laptop explores results and orchestrates the BSC tools for the deeper analysis.',
     11, 'bold', NAVY)
add('</svg>')
open(sys.argv[1], 'w').write('\n'.join(out))
