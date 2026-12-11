"""End-to-end smoke test of the six model endpoints in the running FastAPI container."""
import argparse
import json
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
import time

import httpx
from PIL import Image


def expect_ok(response):
    if response.status_code != 200:
        raise AssertionError(f"HTTP {response.status_code}: {response.text[:300]}")


def cnn(client):
    image = BytesIO()
    Image.new("RGB",(32,32),(120,120,120)).save(image,format="PNG")
    r=client.post("/cnn/predict",files={"file":("test.png",image.getvalue(),"image/png")})
    expect_ok(r)
    data=r.json()
    assert "predicted_class" in data and "confidence" in data, data
    return {"status_code":r.status_code,"response":data}


def image_model(client,path):
    r=client.get(path)
    expect_ok(r)
    with Image.open(BytesIO(r.content)) as image:
        size=list(image.size); fmt=image.format; image.verify()
    assert fmt=="PNG", f"Expected PNG, got {fmt}"
    return {"status_code":r.status_code,"image_format":fmt,"image_size":size,
            "bytes":len(r.content)}


def sft(client):
    r=client.post("/generate_with_llm",json={"start_word":"What is machine learning?","length":40})
    expect_ok(r)
    data=r.json()
    assert isinstance(data.get("generated_text"),str) and data["generated_text"].strip(), data
    return {"status_code":r.status_code,"response":data}


def rl(client):
    r=client.post("/generate_with_rl",json={"start_word":"Are all mammals vertebrates?","length":96,"mode":"greedy"})
    expect_ok(r)
    data=r.json()
    assert data.get("model")=="gpt2_rl_v3",data
    assert isinstance(data.get("generated_text"),str) and data["generated_text"].strip(),data
    assert data.get("format_ok") is True,data
    return {"status_code":r.status_code,"response":data}


def run_tests(client):
    cases=[
        ("CNN","POST /cnn/predict",cnn),
        ("GAN","GET /gan/generate",lambda c:image_model(c,"/gan/generate")),
        ("EBM","GET /ebm/generate",lambda c:image_model(c,"/ebm/generate")),
        ("Diffusion","GET /diffusion/generate",lambda c:image_model(c,"/diffusion/generate")),
        ("GPT-2 SFT","POST /generate_with_llm",sft),
        ("GPT-2 RL V3","POST /generate_with_rl",rl),
    ]
    results=[]
    for model,endpoint,test in cases:
        started=time.monotonic()
        print(f"Testing {model}: {endpoint}...",flush=True)
        try:
            detail=test(client)
            result={"model":model,"endpoint":endpoint,"passed":True,**detail}
        except Exception as exc:
            result={"model":model,"endpoint":endpoint,"passed":False,"error":str(exc)}
        result["seconds"]=round(time.monotonic()-started,3)
        results.append(result)
        print(("PASS" if result["passed"] else "FAIL")+" | "+json.dumps(result,ensure_ascii=False),flush=True)
    return results


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-url",default="http://127.0.0.1:8001")
    p.add_argument("--output",type=Path,default=Path(__file__).resolve().parent/"evaluation"/"docker_test.json")
    a=p.parse_args()
    with httpx.Client(base_url=a.base_url,timeout=180) as client:
        try:
            response=client.get("/openapi.json")
            expect_ok(response)
        except Exception as exc:
            p.error(f"Cannot reach {a.base_url}. Start Docker and wait for startup: {exc}")
        results=run_tests(client)
    passed=sum(r["passed"] for r in results)
    report={"base_url":a.base_url,"tested_at":datetime.now(timezone.utc).isoformat(),
            "passed":passed,"total":len(results),"results":results}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print(f"SUMMARY: {passed}/{len(results)} endpoints passed")
    print(f"Report saved in: {a.output}")
    if passed!=len(results):
        raise SystemExit(1)


if __name__=="__main__":
    main()
