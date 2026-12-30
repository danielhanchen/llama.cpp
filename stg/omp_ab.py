#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""omp_ab.py --pk DIR --models DIR --out DIR : DIR/today (published CPU package) against DIR/new (same source, LLVM's libomp.dll).
Contents, same answers, speed (llama-bench), time to load, processor use after a reply, speed beside a busy program. Arms T1 N T2 (T1 = T2 = today).
Limits, fixed before the first run: N / today at least 0.98 in every speed cell, idle use not higher (0.1 CPU seconds of slack over 10 s)."""
import argparse, ctypes, glob, json, os, re, statistics as st, subprocess, sys, time, urllib.request
A = argparse.ArgumentParser(); A.add_argument("--pk", required=True); A.add_argument("--models", required=True); A.add_argument("--out", required=True)
A.add_argument("--rounds", type=int, default=4); A.add_argument("--minutes", type=float, default=70); A.add_argument("--quick", action="store_true"); A.add_argument("--threads", default="", help="only these thread settings, by the start of their name"); a = A.parse_args(); a.out = os.path.abspath(a.out)
WIN = os.name == "nt"; X = ".exe" if WIN else ""; T0 = time.time(); os.makedirs(a.out, exist_ok=True)
D = {"T1": os.path.abspath(a.pk + "/today"), "T2": os.path.abspath(a.pk + "/today"), "N": os.path.abspath(a.pk + "/new")}
if not WIN: D = {k: os.path.dirname(glob.glob(v + "/**/llama-server", recursive=True)[0]) for k, v in D.items()}
R = {"cells": {}, "load": {}, "idle": {}, "notes": [], "host": dict(cpu=os.environ.get("PROCESSOR_IDENTIFIER"), logical=os.cpu_count(), arch=os.environ.get("PROCESSOR_ARCHITECTURE"))}; BAD = []
LOG = open(a.out + "/ab.log", "a", encoding="utf-8")
def say(*x): s = " ".join(map(str, x)); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()
def save(): json.dump(R, open(a.out + "/ab.json", "w"), indent=1)
def left(): return a.minutes * 60 - (time.time() - T0)
def run(arm, tool, args, env=None, to=1800): return subprocess.run([os.path.join(D[arm], tool + X), *args], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=to, env={**os.environ, **(env or {})}, cwd=D[arm])
def ps(c): return subprocess.run(["powershell", "-NoProfile", "-Command", c], capture_output=True, text=True, errors="replace").stdout.strip()
def cpu_s(p):
    if not WIN: f = open(f"/proc/{p.pid}/stat").read().rsplit(")", 1)[1].split(); return (int(f[11]) + int(f[12])) / os.sysconf("SC_CLK_TCK")
    t = [ctypes.c_ulonglong() for _ in range(4)]; assert ctypes.windll.kernel32.GetProcessTimes(ctypes.c_void_p(int(p._handle)), *map(ctypes.byref, t)); return (t[2].value + t[3].value) / 1e7
models = sorted(glob.glob(os.path.abspath(a.models) + "/*.gguf"), key=os.path.getsize); assert models; small = models[0]; mid = models[min(1, len(models) - 1)]

# 1. contents
if WIN:
    n = {f.lower() for f in os.listdir(D["N"])}; t = {f.lower() for f in os.listdir(D["T1"])}
    say("files only in today:", sorted(t - n), "| only in new:", sorted(n - t))
    for need in ("libomp.dll", "license-llvm-openmp", "license", "third_party_licenses.txt"):
        if need not in n: BAD.append("missing in the new package: " + need)
    if any(f.startswith("libomp140") for f in n): BAD.append("libomp140 is in the new package")
    for k in ("T1", "N"):
        who = [f for f in sorted(os.listdir(D[k])) if f.lower().endswith((".dll", ".exe")) and b"libomp140" in open(os.path.join(D[k], f), "rb").read().lower()]; say(k, "files that name libomp140:", who)
        if k == "N" and who: BAD.append("a new file asks for libomp140: " + ",".join(who))
        for f in glob.glob(D[k] + "/libomp*.dll"):
            b = open(f, "rb").read(); say(k, os.path.basename(f), len(b), "version:", ps(f"(Get-Item '{f}').VersionInfo | Select-Object FileVersion,ProductVersion,FileDescription,CompanyName | Format-List").replace("\r\n", " ").replace("\n", " "), "| signature:", ps(f"(Get-AuthenticodeSignature '{f}').Status"),
                "| build texts:", sorted({m.decode("ascii", "replace") for m in re.findall(rb"(?:LLVM OMP version[ -~]{0,40}|clang version [ -~]{3,40}|20[12]\d[01]\d[0-3]\d)", b)})[:6])

# 2. variables: what the runtime says about them itself
b0 = ["-m", small, "-p", "16", "-n", "4", "-r", "1", "-t", "2"]
for k in ("T1", "N"):
    for name, env in (("no variable set", {}), ("KMP_BLOCKTIME=0", {"KMP_BLOCKTIME": "0"}), ("OMP_WAIT_POLICY=PASSIVE OMP_NUM_THREADS=3", {"OMP_WAIT_POLICY": "PASSIVE", "OMP_NUM_THREADS": "3"})):
        r = run(k, "llama-bench", b0, {"KMP_SETTINGS": "1", "KMP_VERSION": "1", **env}); s = r.stdout + r.stderr; open(f"{a.out}/kmp_{k}_{len(env)}_{name[:3]}.txt", "w", encoding="utf-8").write(s)
        eff = s.split("Effective settings")[-1]; g = lambda v: (re.findall(rf"{v}\s*=\s*'?([^'\r\n]*)'?", eff) or ["-"])[0]
        v = {x: g(x) for x in ("KMP_BLOCKTIME", "OMP_WAIT_POLICY", "OMP_NUM_THREADS", "KMP_LIBRARY")}; R["notes"].append([k, name, v, r.returncode]); r.returncode and BAD.append(f"{k} {name}: exit {r.returncode}"); say("VARIABLES", k, name, "->", v, "exit", r.returncode, "|", " / ".join(re.findall(r"LLVM OMP[^\r\n]*", s)[:3]))

# 3. answers, time to load, use after a reply
def post(u, b): return json.loads(urllib.request.urlopen(urllib.request.Request(u, json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=600).read())
Q = ["The capital of France is", "def fibonacci(n):", "Water boils at"]; ANS = {}
def server(k, model, rnd, port=18099):
    L = open(f"{a.out}/server_{k}_{rnd}.log", "w"); t = time.time(); p = subprocess.Popen([os.path.join(D[k], "llama-server" + X), "-m", model, "--port", str(port), "-c", "4096", "-np", "1", *(["-t", "2"] if a.quick else [])], stdout=L, stderr=L, cwd=D[k])
    try:
        while True:
            try: urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2); break
            except Exception:
                if p.poll() is not None or time.time() - t > 180: raise RuntimeError(f"{k}: server did not start")
                time.sleep(0.02)
        load = time.time() - t; out = []
        for q in Q: out.append(post(f"http://127.0.0.1:{port}/completion", {"prompt": q, "n_predict": 64, "temperature": 0, "seed": 1, "cache_prompt": False})["content"])
        c0, w0 = cpu_s(p), time.time(); time.sleep(0.5); c1 = cpu_s(p); time.sleep(9.5); c2 = cpu_s(p)
        if WIN and rnd == 0: m = ps(f"(Get-Process -Id {p.pid}).Modules | Where-Object ModuleName -like 'libomp*' | ForEach-Object FileName"); say(k, "OpenMP runtime in the process:", m); (k == "N" and not m.lower().endswith("\\new\\libomp.dll")) and BAD.append("wrong runtime loaded: " + m)
        return load, c1 - c0, c2 - c1, out
    finally: p.kill(); p.wait(); L.close()
ORD = [["T1", "N", "T2"], ["N", "T2", "T1"], ["T2", "T1", "N"], ["T1", "N", "T2"], ["T2", "N", "T1"], ["N", "T1", "T2"]]
for rnd in range(a.rounds):
    for k in ORD[rnd % 6]:
        l, i0, i1, o = server(k, mid, rnd); R["load"].setdefault(k, []).append(l); R["idle"].setdefault(k, []).append([i0, i1]); ANS.setdefault(k, []).append(o); say("SERVER", k, "round", rnd, "load %.2f s, CPU seconds after the reply: first 0.5 s %.2f, next 9.5 s %.3f" % (l, i0, i1)); save()
if any(len(x) < 10 for v in ANS.values() for o in v for x in o): BAD.append("an answer is too short")
if any(o != ANS["T1"][0] for v in ANS.values() for o in v): BAD.append("answers differ between today and new")
say("ANSWERS", "equal" if len({json.dumps(o) for v in ANS.values() for o in v}) == 1 else "DIFFER", "|", ANS["N"][0][0][:80].replace("\n", " "))

# 4. speed
n = os.cpu_count(); TH = [("default", []), ("all%d" % n, ["-t", str(n)])] + ([("4", ["-t", "4"])] if n != 4 else []); P, G = "512,4096", "128"
if a.threads: TH = [t for t in TH if t[0].startswith(tuple(a.threads.split(",")))]; assert TH
if a.quick: TH, P, G = [("2", ["-t", "2"])], "32,64", "8"
def bench(k, m, t, rnd, busy=False):
    P1 = P.split(",")[0] if busy else P; rep = "3" if os.path.getsize(m) < 1e9 else "1"
    r = run(k, "llama-bench", ["-m", m, "-p", P1, "-n", G, "-r", rep, "-o", "json", *t[1]])
    if r.returncode: raise RuntimeError(f"{k} llama-bench exit {r.returncode}: {r.stderr[-400:]}")
    for j in json.loads(r.stdout[r.stdout.index("["):]):
        c = f"{os.path.basename(m)[:-5]} | {'busy, ' if busy else ''}threads {t[0]} ({j['n_threads']}) | {'read %d' % j['n_prompt'] if j['n_prompt'] else 'write %d' % j['n_gen']}"; R["cells"].setdefault(c, {}).setdefault(k, {})[str(rnd)] = j["avg_ts"]
last = 0.0
for rnd in range(a.rounds):
    t1 = time.time()
    if left() < last * 1.05: say("STOP: no time for round", rnd); break
    for m in models:
        for t in TH:
            for k in ORD[rnd % 6]: bench(k, m, t, rnd)
            save()
    B = [subprocess.Popen([sys.executable, "-c", "while 1: pass"]) for _ in range(max(1, n // 2) if not a.quick else 1)]
    try:
        for k in ORD[rnd % 6]: bench(k, mid, TH[0], rnd, True)
    finally: [p.kill() for p in B]
    last = time.time() - t1; save(); say("round", rnd, "done after %.0f min" % ((time.time() - T0) / 60))

# 5. verdict
say("| cell | today | new | new / today: median (rounds) | today / today |\n|---|---:|---:|---|---|"); med = st.median
for c, v in R["cells"].items():
    rs = sorted(set(v.get("T1", {})) & set(v.get("T2", {})) & set(v.get("N", {})))
    if not rs: continue
    q = [2 * v["N"][r] / (v["T1"][r] + v["T2"][r]) for r in rs]; aa = [v["T2"][r] / v["T1"][r] for r in rs]; m = med(q); f = "" if m >= 0.98 else " UNDER 0.98"
    if f: BAD.append(f"{c}: {m:.3f}")
    say(f"| {c} | {med([x for k in ('T1', 'T2') for x in v[k].values()]):.1f} | {med(v['N'].values()):.1f} | {m:.3f} ({min(q):.3f} to {max(q):.3f}, {len(rs)}){f} | {med(aa):.3f} ({min(aa):.3f} to {max(aa):.3f}) |")
ld = {k: med(v) for k, v in R["load"].items()}; say("LOAD seconds", {k: round(v, 2) for k, v in ld.items()}); 
for i, w in ((0, "first 0.5 s"), (1, "next 9.5 s")):
    x = {k: med([y[i] for y in v]) for k, v in R["idle"].items()}; say("IDLE CPU seconds,", w, {k: round(v, 3) for k, v in x.items()})
    if x["N"] > max(x["T1"], x["T2"]) + 0.1: BAD.append(f"idle use higher ({w}): {x}")
R["bad"] = BAD; save(); say("VERDICT", "PASS" if not BAD else "MISS: " + " ; ".join(BAD)); sys.exit(1 if BAD else 0)
