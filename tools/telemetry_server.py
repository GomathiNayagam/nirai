"""Live telemetry page for `nirai watch --telemetry FILE`: samples this machine (CPU, RAM, CPU package power from RAPL if readable) every second and serves a page that follows the run.
usage: python3 tools/telemetry_server.py TELEMETRY.jsonl [--port 8765] [--pid WATCH_PID] [--snapshot out.html]
Serves on 127.0.0.1 only (open http://127.0.0.1:PORT on this machine, or tunnel the port). `--snapshot out.html` writes the page with the data so far embedded (one file, works offline) and exits.
Numbers on the page come only from the telemetry file and /proc, /sys: nothing is simulated."""
import argparse, json, os, threading, time, http.server

RAPL = "/sys/class/powercap/intel-rapl:0/energy_uj"
ap = argparse.ArgumentParser(); ap.add_argument("telemetry"); ap.add_argument("--port", type=int, default=8765); ap.add_argument("--pid", type=int, default=None); ap.add_argument("--snapshot"); ap.add_argument("--title", default="Nirai live replay")
a = ap.parse_args(); SYS = []; LOCK = threading.Lock()


def cpu_times():
    v = list(map(int, open("/proc/stat").readline().split()[1:])); return sum(v), v[3] + v[4]


def sampler():
    t0, i0 = cpu_times(); e0 = None; tp = time.time()
    while True:
        time.sleep(1); t1, i1 = cpu_times(); now = time.time(); cpu = 100 * (1 - (i1 - i0) / max(t1 - t0, 1)); t0, i0 = t1, i1
        mem = {l.split(":")[0]: int(l.split()[1]) for l in open("/proc/meminfo") if l.split(":")[0] in ("MemTotal", "MemAvailable")}; w = None
        try:
            e = int(open(RAPL).read())
            if e0 is not None and e >= e0: w = (e - e0) / 1e6 / (now - tp)
            e0, tp = e, now
        except Exception: pass
        rss = None
        if a.pid:
            try: rss = next(int(l.split()[1]) for l in open(f"/proc/{a.pid}/status") if l.startswith("VmRSS")) / 1e6
            except Exception: pass
        with LOCK: SYS.append(dict(t=now, cpu=round(cpu, 1), ram_gb=round((mem["MemTotal"] - mem["MemAvailable"]) / 1e6, 2), watts=None if w is None else round(w, 1), proc_gb=None if rss is None else round(rss, 2)))


def data():
    F = []
    if os.path.exists(a.telemetry):
        for l in open(a.telemetry):
            try: F.append(json.loads(l))
            except Exception: pass
    with LOCK: return dict(sys=SYS[-1800:], files=F, title=a.title, now=time.time())


PAGE = r"""<!doctype html><meta charset=utf-8><title>Nirai live replay</title><meta name=viewport content="width=device-width,initial-scale=1">
<style>:root{color-scheme:light dark;--b:#2a6fdb;--g:#1f9d63;--o:#d9822b;--r:#c8453b;--m:#8a8f98}body{font:14px system-ui,sans-serif;margin:0;padding:16px;max-width:1100px;margin:auto}h1{font-size:18px;margin:0 0 4px}.sub{color:var(--m);margin-bottom:12px}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(150px,45%),1fr));gap:8px;margin-bottom:12px}.c{border:1px solid #8884;border-radius:8px;padding:8px}.c b{display:block;font-size:22px}.c span{color:var(--m);font-size:12px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(480px,100%),1fr));gap:12px}.p{border:1px solid #8884;border-radius:8px;padding:8px}.p h2{font-size:13px;margin:0 0 4px}canvas{width:100%;height:170px}.lg span{margin-right:10px;font-size:12px}.lg i{display:inline-block;width:10px;height:10px;margin-right:4px}</style>
<h1 id=t></h1><div class=sub id=s></div><div class=cards id=cards></div><div class=grid>
<div class=p><h2>Machine: CPU % and CPU package power (W)</h2><canvas id=c1></canvas><div class=lg><span><i style=background:var(--b)></i>CPU %</span><span><i style=background:var(--o)></i>package W</span></div></div>
<div class=p><h2>Memory: whole machine and the watcher (GB)</h2><canvas id=c2></canvas><div class=lg><span><i style=background:var(--b)></i>machine used</span><span><i style=background:var(--g)></i>watch process</span></div></div>
<div class=p><h2>Reads per file: basecall / gate-skipped / redundant</h2><canvas id=c3></canvas><div class=lg><span><i style=background:var(--g)></i>basecall</span><span><i style=background:var(--r)></i>gate</span><span><i style=background:var(--o)></i>redundant</span></div></div>
<div class=p><h2>Basecalling avoided (cumulative % of signal)</h2><canvas id=c4></canvas></div>
<div class=p><h2>Seconds per file by stage</h2><canvas id=c5></canvas><div class=lg><span><i style=background:var(--r)></i>gate</span><span><i style=background:var(--b)></i>seed</span><span><i style=background:var(--o)></i>triage</span><span><i style=background:var(--g)></i>stack</span></div></div>
<div class=p><h2>Seconds from file finished to decision</h2><canvas id=c6></canvas></div></div>
<script>
const col=n=>getComputedStyle(document.body).getPropertyValue('--'+n);
function line(cv,series,xs){const d=devicePixelRatio||1,W=cv.width=cv.clientWidth*d,H=cv.height=cv.clientHeight*d,x=cv.getContext('2d');x.clearRect(0,0,W,H);x.font=11*d+'px system-ui';x.fillStyle=x.strokeStyle='#8888';
let mx=Math.max(1e-9,...series.flatMap(s=>s.y.filter(v=>v!=null)));x.fillText(mx.toFixed(mx<10?1:0),2,12*d);x.fillText('0',2,H-3);const n=Math.max(...series.map(s=>s.y.length),2);
for(const s of series){x.strokeStyle=col(s.c);x.lineWidth=1.6*d;x.beginPath();let st=false;s.y.forEach((v,i)=>{if(v==null)return;const X=28*d+(W-30*d)*i/(n-1),Y=H-14*d-(H-28*d)*v/mx;st?x.lineTo(X,Y):x.moveTo(X,Y);st=true});x.stroke()}}
function bars(cv,stack){const d=devicePixelRatio||1,W=cv.width=cv.clientWidth*d,H=cv.height=cv.clientHeight*d,x=cv.getContext('2d');x.clearRect(0,0,W,H);x.font=11*d+'px system-ui';x.fillStyle='#8888';
const n=stack[0].y.length;if(!n)return;const tot=Array.from({length:n},(_,i)=>stack.reduce((a,s)=>a+s.y[i],0)),mx=Math.max(1e-9,...tot);x.fillText(mx.toFixed(mx<10?1:0),2,12*d);const bw=(W-30*d)/n;
for(let i=0;i<n;i++){let b=H-14*d;for(const s of stack){const h=(H-28*d)*s.y[i]/mx;x.fillStyle=col(s.c);x.fillRect(28*d+i*bw,b-h,Math.max(1,bw-1),h);b-=h}}}
function draw(D){document.getElementById('t').textContent=D.title;const F=D.files,S=D.sys,L=F[F.length-1]||{};
const sum=k=>F.reduce((a,f)=>a+(f[k]||0),0),R=sum('reads'),B=sum('basecall'),G=sum('gate_skip'),Sa=sum('samples'),Sb=sum('samples_basecall');
const w=S.filter(s=>s.watts!=null),J=w.reduce((a,s)=>a+s.watts,0);
document.getElementById('s').textContent=`${F.length} files finished, ${R} reads decided. Machine samples every 1 s from /proc and RAPL; decisions from nirai watch.`;
const c=(a,b)=>`<div class=c><b>${a}</b><span>${b}</span></div>`;
document.getElementById('cards').innerHTML=c(R,'reads decided')+c(R?(100*B/R).toFixed(1)+'%':'-','reads to basecall')+c(R?(100*G/R).toFixed(1)+'%':'-','gate-skipped')+c(Sa?(100*(1-Sb/Sa)).toFixed(1)+'%':'-','signal not basecalled')+c(L.latency!=null?L.latency.toFixed(1)+' s':'-','last file: finish to decision')+c(L.stack_reads!=null?sum('stack_reads'):'-','reads called by Stack')+c(S.length?S[S.length-1].cpu+'%':'-','CPU now')+c(w.length?(J).toFixed(0)+' J':'-','package energy so far');
line(c1,[{y:S.map(s=>s.cpu),c:'b'},{y:S.map(s=>s.watts),c:'o'}]);line(c2,[{y:S.map(s=>s.ram_gb),c:'b'},{y:S.map(s=>s.proc_gb),c:'g'}]);
bars(c3,[{y:F.map(f=>f.basecall),c:'g'},{y:F.map(f=>f.gate_skip),c:'r'},{y:F.map(f=>f.redundant),c:'o'}]);let cs=0,cb=0;line(c4,[{y:F.map(f=>{cs+=f.samples;cb+=f.samples_basecall;return 100*(1-cb/cs)}),c:'g'}]);
bars(c5,[{y:F.map(f=>f.s_gate),c:'r'},{y:F.map(f=>f.s_seed),c:'b'},{y:F.map(f=>f.s_triage),c:'o'},{y:F.map(f=>f.s_stack),c:'g'}]);line(c6,[{y:F.map(f=>f.latency),c:'b'}])}
if(window.__DATA__)draw(window.__DATA__);else{const go=()=>fetch('data.json').then(r=>r.json()).then(draw).catch(()=>{});go();setInterval(go,2000)}
</script>"""


class H(http.server.BaseHTTPRequestHandler):
    def do_GET(s):
        if s.path.startswith("/data.json"): b = json.dumps(data()).encode(); ct = "application/json"
        else: b = PAGE.encode(); ct = "text/html; charset=utf-8"
        s.send_response(200); s.send_header("Content-Type", ct); s.send_header("Cache-Control", "no-store"); s.send_header("Content-Length", str(len(b))); s.end_headers(); s.wfile.write(b)
    def log_message(s, *x): pass


if __name__ == "__main__":
    threading.Thread(target=sampler, daemon=True).start()
    if a.snapshot:
        time.sleep(2); open(a.snapshot, "w").write(PAGE.replace("<script>", "<script>window.__DATA__=" + json.dumps(data()) + ";", 1)); print("wrote", a.snapshot)
    else:
        print(f"telemetry page: http://127.0.0.1:{a.port}", flush=True); http.server.ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()
