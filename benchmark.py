"""Measure independent side questions from an unchanged parent, separately from follow-ups."""
import argparse
import fleet_config
import asyncio
import hashlib
import json
import secrets
import re
import time
from fleet import ROOT, branch, metrics, read_thread, receipt, run, session


def digest(turns):
    return hashlib.sha256(json.dumps(turns,sort_keys=True).encode()).hexdigest()


async def benchmark(host, lines, named):
    gpu, cpu = [f"qwen4-{host}-{kind}" for kind in ("gpu","cpu")]
    sample = secrets.randbelow(8000) + 1000
    mode = "named" if named else "ordinary"
    work = ROOT/"runs"/f"{host}-{mode}-{int(time.time())}"
    work.mkdir(mode=0o700, parents=True)
    print(work, flush=True)
    def log(**row):
        with (work/"results.jsonl").open("a") as f:
            print(json.dumps(row), file=f)
        if "receipt" in row:
            r = row["receipt"]
            print(row["case"],r["workers"], row["reuse_pct"],"% reused",r["evaluated"],"evaluated",
                  r["elapsed_ms"],"ms",r["cc"],"CC", "correct" if row["correct"] else "CHECK ANSWER",flush=True)
    async with session(work) as c:
        parent = await branch(c,work,gpu)
        checks = []
        formats = []
        async def ask(label,thread,model,prompt,expect):
            start = time.monotonic()
            turn, answer = await run(c, thread, prompt, lambda t:log(started=label,thread=thread,turn=t))
            wall = round(time.monotonic()-start,3)
            r = await receipt(thread,turn)
            if r["workers"] != [model]:
                raise RuntimeError(f"Bad worker {r['workers']} expected {model}")
            formats.append(answer.strip()==expect)
            # Keep exact-format failures visible even for a correct answer in a sentence.
            checks.append(formats[-1] or (expect.isdigit() and re.findall(r"\d+",answer)==[expect]
                           and answer.strip() in {f"The batch number is {expect}.", f"Batch number: {expect}"}))
            log(case=label,parent=parent,receipt=r,wall_seconds=wall,correct=checks[-1],exact_format=formats[-1],
                expected=expect,answer=answer,**metrics(r))
            return turn
        rows = "\n".join(f"Record {i:04d}  sample {i*3%57:02d}  status passed" for i in range(lines))
        prompt = (f"Batch number {sample}. The following records all belong to that batch.\n{rows}\n"
                  f"The batch number is {sample}. Remember it. Use no tools. Reply only READY.")
        anchor = await ask("source",parent,gpu,prompt,"READY")
        if named:
            parent = await branch(c,work,gpu,parent,anchor)
            await c.request("thread/name/set",dict(threadId=parent,name=f"Batch {sample}"))
            anchor = await ask("prepare",parent,gpu,f"QCodex saved tip v1 {parent}\nKeep the preceding conversation as the starting point for side questions. Reply with only READY. Use no tools.","READY")
        original = digest((await read_thread(c,parent))["turns"])
        children = set()
        for label, model in [("first_cpu",cpu),("sibling_cpu",cpu),("sibling_gpu",gpu)]:
            child = await branch(c,work,model,parent,anchor,side=True)
            if child in children:
                raise RuntimeError("Duplicate sibling")
            children.add(child)
            log(parent=parent,anchor=anchor,child=child,case=label)
            question = "What is the batch number? Reply with just the four digits. Use no tools."
            if label == "sibling_cpu":
                question = "Return just the batch number as four digits. No tools."
            await ask(label,child,model,question,str(sample))
            if label == "first_cpu":
                await ask("followup_cpu",child,cpu,"Repeat only the four digits.",str(sample))
            if digest((await read_thread(c,parent))["turns"]) != original:
                raise RuntimeError("Parent modified")
        log(complete=True,parent_unchanged=True,distinct_children=len(children),answers_passed=all(checks),format_passed=all(formats))
        if not all(checks):
            raise RuntimeError("Output mismatch. Check the saved answers.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host",choices=sorted(fleet_config.load().readers))
    parser.add_argument("--lines",type=int,default=320)
    parser.add_argument("--named",action="store_true")
    args=parser.parse_args()
    if not 1 <= args.lines <= 2000:
        parser.error("--lines must be between 1 and 2000")
    asyncio.run(asyncio.wait_for(benchmark(args.host,args.lines,args.named),3600))
