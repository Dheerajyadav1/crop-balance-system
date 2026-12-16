"""Reproducible closed-loop HTTP benchmark of a locally managed API only."""
import argparse
import asyncio
from collections import Counter
from contextlib import closing
import ctypes
from datetime import datetime, timezone
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import socket
import sqlite3
import subprocess
import sys
import tempfile
from time import perf_counter, sleep

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import httpx
import numpy as np
from app.models.pipeline import sha256
from app.utils.schema import SUPPORTED_SEASONS


def hardware():
    data={"os":platform.platform(),"python":platform.python_version(),
          "processor":platform.processor(),"logical_cpus":os.cpu_count(),"memory_bytes":None}
    if os.name=="nt":
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                data["cpu_model"]=winreg.QueryValueEx(key,"ProcessorNameString")[0].strip()
            class MemoryStatus(ctypes.Structure):
                _fields_=[("length",ctypes.c_ulong),("load",ctypes.c_ulong)]+[(name,ctypes.c_ulonglong) for name in
                    ("total_physical","available_physical","total_pagefile","available_pagefile","total_virtual","available_virtual","available_extended")]
            status=MemoryStatus(); status.length=ctypes.sizeof(status)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                data["memory_bytes"]=status.total_physical
        except (OSError,AttributeError):
            data["hardware_note"]="Some hardware details unavailable; no values inferred"
    return data


def workloads():
    return [
        {"name":"predict","endpoint":"/predict","payload":{"crop":"Rice","season":"kharif","year":2026,"area":10}},
        *[{"name":f"simulate_{count}","endpoint":"/simulate","payload":{"area":10,"year":2026,"scenarios":pairs}}
          for count,pairs in ((1,[{"crop":"Rice","season":"kharif"}]),
                             (3,[{"crop":"Wheat","season":"rabi"},{"crop":"Maize","season":"kharif"},{"crop":"Rice","season":"kharif"}]),
                             (10,[{"crop":crop,"season":season} for crop,season in SUPPORTED_SEASONS.items()]))]
    ]


def summarize(samples,elapsed):
    times=np.array([row["seconds"]*1000 for row in samples])
    succeeded=sum(row["success"] for row in samples)
    return {"requests":len(samples),"successful":succeeded,"failed":len(samples)-succeeded,
        "error_rate_percent":100*(len(samples)-succeeded)/len(samples),"duration_seconds":elapsed,
        "requests_per_second":len(samples)/elapsed,"successful_requests_per_second":succeeded/elapsed,
        "latency_ms":{"mean":float(times.mean()),"p50":float(np.percentile(times,50)),
                      "p95":float(np.percentile(times,95)),"p99":float(np.percentile(times,99)),"max":float(times.max())},
        "status_counts":dict(Counter(str(row["status"]) for row in samples)),
        "error_counts":dict(Counter(row["error"] for row in samples if row["error"]))}


def response_ok(response,workload):
    if response.status_code!=200: return False
    try:
        body=response.json()
        if workload["endpoint"]=="/predict":
            return isinstance(body["status"],list) and len(body["status"])==1 and np.isfinite(body["total_production"])
        return len(body["scenarios"])==len(workload["payload"]["scenarios"]) and body["ranked"] is False
    except (ValueError,KeyError,TypeError):
        return False


async def measure(base_url,workload,concurrency,requests,warmup):
    limits=httpx.Limits(max_connections=concurrency,max_keepalive_connections=concurrency)
    async with httpx.AsyncClient(base_url=base_url,timeout=30,limits=limits,trust_env=False) as client:
        for _ in range(warmup):
            response=await client.post(workload["endpoint"],json=workload["payload"])
            if not response_ok(response,workload): raise RuntimeError("Warm-up failed; benchmark aborted")
        queue=iter(range(requests)); samples=[]
        async def worker():
            for _ in queue:
                start=perf_counter(); status="exception"; error=None; success=False
                try:
                    response=await client.post(workload["endpoint"],json=workload["payload"])
                    status=response.status_code; success=bool(response_ok(response,workload))
                    if not success: error=f"HTTP_{status}" if status!=200 else "invalid_response"
                except httpx.HTTPError as exc:
                    error=type(exc).__name__
                samples.append({"seconds":perf_counter()-start,"status":status,"success":success,"error":error})
        start=perf_counter()
        await asyncio.gather(*(worker() for _ in range(concurrency)))
        elapsed=perf_counter()-start
    return {**workload,"concurrency":concurrency,"warmup_requests_excluded":warmup,
            **summarize(samples,elapsed)}


def seed_database(path):
    # Synthetic load records only, not agricultural training data or a model metric.
    connection=sqlite3.connect(path)
    connection.execute('''CREATE TABLE farmers (id INTEGER PRIMARY KEY, year INTEGER, area FLOAT,
        production FLOAT, yield_per_ha FLOAT, irrigation FLOAT, crop VARCHAR, season VARCHAR)''')
    for column in ("id", "year", "crop", "season"):
        connection.execute(f"CREATE INDEX ix_farmers_{column} ON farmers ({column})")
    rows=[(2024+i%3,1.,float(i%5+1),float(i%5+1),None,crop,season)
          for crop,season in SUPPORTED_SEASONS.items() for i in range(100)]
    connection.executemany('INSERT INTO farmers (year,area,production,yield_per_ha,irrigation,crop,season) VALUES (?,?,?,?,?,?,?)',rows)
    connection.commit(); connection.close()


def database_snapshot(path):
    with closing(sqlite3.connect(path)) as db:
        return {"farmers":db.execute('SELECT * FROM farmers ORDER BY id').fetchall(),
                "confirmations":db.execute('SELECT * FROM confirmation_requests ORDER BY key_hash').fetchall()}


def stop_server(process):
    if process is None or process.poll() is not None:
        return
    if os.name == "nt":
        # Windows venv redirectors can spawn a real interpreter child. Stop only
        # the owned server's process tree, not every python.exe on the machine.
        result = subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
            capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW)
        if result.returncode != 0 and process.poll() is None:
            raise RuntimeError("Could not stop the owned benchmark process tree")
        process.wait(timeout=10)
    else:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)


def run(requests=100,concurrencies=(1,4,8),warmup=5,output=None):
    if requests<1 or warmup<1 or not concurrencies or any(c<1 or c>requests for c in concurrencies):
        raise ValueError("Positive request/warmup counts and concurrency <= requests required")
    started=datetime.now(timezone.utc).isoformat()
    with tempfile.TemporaryDirectory(prefix="crop-api-benchmark-") as folder:
        folder=Path(folder); database=folder/"benchmark.db"; seed_database(database)
        with socket.socket() as probe:
            probe.bind(("127.0.0.1",0)); port=probe.getsockname()[1]
        base_url=f"http://127.0.0.1:{port}"
        env=dict(os.environ,DATABASE_URL="sqlite:///"+database.as_posix())
        for key in ("COVERAGE_PROCESS_START","COV_CORE_SOURCE","COV_CORE_CONFIG","COV_CORE_DATAFILE"):
            env.pop(key,None)
        process=None
        with (folder/"server.log").open('w',encoding='utf-8') as logfile:
            try:
                process=subprocess.Popen([sys.executable,"-m","uvicorn","app.main:app","--host","127.0.0.1",
                    "--port",str(port),"--workers","1","--no-access-log"],cwd=ROOT,env=env,stdout=logfile,stderr=subprocess.STDOUT,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name=="nt" else 0)
                ready=False; probes=0
                with httpx.Client(trust_env=False,timeout=2) as client:
                    for _ in range(120):
                        if process.poll() is not None: raise RuntimeError("Local API exited during startup; inspect local model readiness")
                        probes+=1
                        try:
                            if client.get(base_url+"/ready").status_code==200:
                                ready=True; break
                        except httpx.HTTPError:
                            pass
                        sleep(.25)
                if not ready: raise RuntimeError("Local API did not become ready within the startup limit")
                before=database_snapshot(database)
                results=[]
                for workload in workloads():
                    for concurrency in concurrencies:
                        result=asyncio.run(measure(base_url,workload,concurrency,requests,warmup))
                        results.append(result)
                        print(f"{workload['name']} c={concurrency}: {result['successful']}/{requests} successful, "
                              f"{result['requests_per_second']:.2f} req/s, P95={result['latency_ms']['p95']:.2f} ms",flush=True)
                assert database_snapshot(database)==before,"Benchmark endpoints changed database records"
                artifact_info={}
                for name in ("demand","yield"):
                    path=ROOT/f"app/persisted_models/{name}.pkl"
                    metadata=json.loads(path.with_suffix('.json').read_text())
                    artifact_info[name]={"algorithm":metadata["algorithm"],"sha256":sha256(path),
                        "training_years":metadata["partitions"]["train"]["years"],"hyperparameters":metadata["hyperparameters"]}
                report={"started_at_utc":started,"finished_at_utc":datetime.now(timezone.utc).isoformat(),
                    "hardware":hardware(),"versions":{n:version(n) for n in ("fastapi","uvicorn","httpx","sqlalchemy","numpy","pandas","scikit-learn")},
                    "server":{"host":"127.0.0.1","workers":1,"access_logging":False,"coverage_instrumentation":False,
                              "client_and_server_same_machine":True,"startup_readiness_probes_excluded":probes},
                    "database":{"type":"temporary file-backed SQLite","seed_rows":1000,"seed_is_synthetic":True,
                                "years":[2024,2025,2026],"crop_count":10,"records_unchanged":True,"remote_access":False},
                    "models":artifact_info,"method":{"workload":"fixed request count, closed loop, no think time or retries",
                        "concurrency_levels":list(concurrencies),"requests_per_case":requests,"warmup_per_case":warmup,
                        "latency_scope":"Client dispatch to full response and shape validation, including serialization/network/server queueing; excludes waiting for a worker",
                        "percentiles":"NumPy linear interpolation, all attempted requests including failures",
                        "ordering":"predict then simulate_1/3/10; concurrency ascending, one run per case",
                        "limit":"Local small-sample diagnostic, not production scalability; client shares CPU with server"},
                    "totals":{"measured_requests":sum(r['requests'] for r in results),"successful":sum(r['successful'] for r in results),
                              "failed":sum(r['failed'] for r in results),"warmup_requests_excluded":len(results)*warmup},
                    "results":results}
                output=Path(output) if output else ROOT/"reports/api_benchmark.json"
                output.parent.mkdir(parents=True,exist_ok=True)
                output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8')
                return report
            finally:
                stop_server(process)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description="Start and benchmark only a private local API with temporary SQLite storage")
    parser.add_argument('--requests',type=int,default=100)
    parser.add_argument('--concurrency',type=int,nargs='+',default=[1,4,8])
    parser.add_argument('--warmup',type=int,default=5)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    run(args.requests,tuple(args.concurrency),args.warmup,args.output)
