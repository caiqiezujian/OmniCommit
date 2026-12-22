"""复用语义切分任务的离线 vLLM 配置。每组卡常驻一个实例，按批断点续跑。"""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import multiprocessing as mp
import os
from queue import Empty
import signal
from time import monotonic

from artifacts import batch_file, digest, encoded, identity, load, read_candidates, save
from switch_rules import SYSTEM_PROMPT, RETRY, parse_response

MODEL_LEN = 8192
ENGINE = dict(dtype="bfloat16", gpu_memory_utilization=0.90, max_model_len=MODEL_LEN,
              max_num_seqs=512, max_num_batched_tokens=32768, enable_prefix_caching=True,
              enable_chunked_prefill=True, limit_mm_per_prompt={"image": 0, "video": 0},
              distributed_executor_backend="mp", trust_remote_code=False, seed=42)


def create_engine(model, tp):
    # 只有子进程在指定本组卡号后才导入 vLLM。
    from vllm import LLM, SamplingParams
    llm = LLM(model=str(model), tokenizer=str(model), tensor_parallel_size=tp, **ENGINE)
    return llm, llm.get_tokenizer(), SamplingParams


def generate(items, engine):
    llm, tokenizer, sampling = engine
    rows = [dict(source_line=item["source_line"]) for item in items]
    pending = list(range(len(items)))
    counts = Counter()
    for attempt in range(2):
        prompts, params, submitted = [], [], []
        for i in pending:
            item = items[i]
            messages = [{"role": "system", "content": SYSTEM_PROMPT + (RETRY if attempt else "")},
                        {"role": "user", "content": item["text"]}]
            ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                enable_thinking=False)
            if not isinstance(ids, list):
                ids = ids["input_ids"]
            if ids and isinstance(ids[0], list):
                if len(ids) != 1:
                    raise RuntimeError("chat template 返回了多条输入")
                ids = ids[0]
            left = MODEL_LEN - len(ids)
            # 不裁掉前文或最后一个语种。上下文不足的样本保留原标点。
            if left < 12 + 8 * len(item["boundaries"]):
                rows[i].update(error=f"整段文本超过上下文预算，输入 {len(ids)} tokens")
                continue
            cap = 32 + 16 * len(item["boundaries"])
            params.append(sampling(temperature=0.2 if attempt else 0.0, top_p=0.95 if attempt else 1.0,
                                   max_tokens=min(left, cap * (1 + attempt)), seed=42+attempt,
                                   skip_special_tokens=True))
            prompts.append({"prompt_token_ids": ids})
            submitted.append(i)
        if not submitted:
            break
        counts["requests"] += len(submitted)
        if attempt:
            counts["retries"] += len(submitted)
        results = llm.generate(prompts, sampling_params=params, use_tqdm=False)
        if len(results) != len(submitted):
            raise RuntimeError("vLLM 返回数量不匹配，本批未提交")
        pending = []
        for i, result in zip(submitted, results):
            text = ""
            try:
                if not result.outputs:
                    raise ValueError("模型返回空结果")
                completion = result.outputs[0]
                text = completion.text or ""
                if completion.finish_reason != "stop":
                    raise ValueError(f"模型未正常结束 ({completion.finish_reason})")
                labels = parse_response(text, items[i]["boundaries"])
            except (ValueError, RecursionError) as exc:
                rows[i].update(error=str(exc)[:300], raw=text[:1024])
                pending.append(i)
            else:
                rows[i] = dict(source_line=items[i]["source_line"], labels=labels)
                counts.update(labels.values())
    counts["failed"] = sum("error" in row for row in rows)
    return rows, dict(counts)


def load_batch(work, job, signature):
    packet = load(batch_file(work, job))
    checksum = packet.pop("checksum")
    if (packet["signature"] != signature or packet["job"] != job
            or len(packet["rows"]) != job["count"] or digest(encoded(packet)) != checksum):
        raise RuntimeError(f"第 {job['id']} 批断点损坏或配置不符")
    return packet


def worker(model, group, work, signature, tasks, completed, factory):
    if hasattr(os, "setsid"):
        os.setsid()
    os.environ.update(CUDA_VISIBLE_DEVICES=group, VLLM_WORKER_MULTIPROC_METHOD="spawn",
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", VLLM_NO_USAGE_STATS="1",
                      TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="1")
    print(f"[GPU {group}] 加载 {model}", flush=True)
    engine = factory(model, len(group.split(",")))
    while True:
        job = tasks.get()
        if job is None:
            return
        start = monotonic()
        rows, counts = generate(read_candidates(work, job), engine)
        packet = dict(signature=signature, job=job, counts=counts, rows=rows)
        packet["checksum"] = digest(encoded(packet))
        save(batch_file(work, job), packet)
        print(f"[GPU {group}] 第 {job['id']+1} 批，{len(rows):,} 条，"
              f"重试 {counts.get('retries', 0)}，保留原文的失败行 {counts['failed']}，"
              f"{monotonic()-start:.1f} 秒", flush=True)
        completed.put((job["id"], counts))


def stop_workers(processes):
    for p in processes:
        try:
            # 只结束本次 worker 建立的进程组及其张量并行子进程。
            if hasattr(os, "killpg"):
                os.killpg(p.pid, signal.SIGTERM)
            elif p.is_alive():
                p.terminate()
        except ProcessLookupError:
            if p.is_alive():
                p.terminate()
    for p in processes:
        p.join(timeout=10)
        if p.is_alive():
            p.kill()
            p.join()


def run_groups(args, pending, signature, stats, manifest, factory):
    ctx = mp.get_context("spawn")
    tasks, completed = ctx.Queue(), ctx.Queue()
    processes = []
    processed = manifest["counts"]["candidates"] - sum(j["count"] for j in pending)
    jobs = manifest["jobs"]
    try:
        for group in args.gpu_groups[:len(pending)]:
            p = ctx.Process(target=worker, name=f"punctuation-{group}",
                            args=(args.model, group, args.work_dir, signature, tasks, completed, factory))
            p.start()
            processes.append(p)
        for job in pending:
            tasks.put(job)
        for _ in processes:
            tasks.put(None)
        start = last = monotonic()
        while len(stats) < len(jobs):
            for p in processes:
                if p.exitcode not in (None, 0):
                    raise RuntimeError(f"{p.name} 退出码 {p.exitcode}，修复后重跑 infer 可续传")
            try:
                idx, counts = completed.get(timeout=2)
            except Empty:
                if not any(p.is_alive() for p in processes):
                    raise RuntimeError("GPU 进程已结束但尚有未确认批次，请重跑 infer")
                if monotonic() - last < 20:
                    continue
            else:
                stats[idx] = counts
                processed += jobs[idx]["count"]
            last = monotonic()
            print(f"[推理] {processed:,}/{manifest['counts']['candidates']:,} 条，"
                  f"{len(stats)}/{len(jobs)} 批，本次 {last-start:.0f} 秒", flush=True)
        for p in processes:
            p.join()
            if p.exitcode != 0:
                raise RuntimeError(f"{p.name} 退出码 {p.exitcode}")
    except BaseException:
        stop_workers(processes)
        raise
    finally:
        tasks.cancel_join_thread()
        tasks.close()
        completed.close()


def infer(args, manifest, factory=create_engine):
    work, model = args.work_dir, args.model
    groups = [s.split(",") for s in args.gpu_groups]
    ids = [g for group in groups for g in group]
    if (not groups or any(not g.isdigit() or str(int(g)) != g for g in ids)
            or len(ids) != len(set(ids)) or len({len(group) for group in groups}) != 1):
        raise ValueError("GPU 分组要求每组卡数相同且卡号不重复，如 --gpu-groups 0,1 2,3")
    jobs = manifest["jobs"]
    if jobs and not (model / "config.json").is_file():
        raise ValueError(f"找不到本地 Qwen 模型 {model}/config.json")
    files = [identity(p) for p in sorted(model.iterdir()) if p.is_file() and
             p.suffix in (".json", ".safetensors", ".jinja", ".model", ".bin")] if jobs else []
    settings = dict(version=1, plan=manifest["signature"], model=str(model), files=files,
                    prompt=SYSTEM_PROMPT, retry=RETRY, engine=ENGINE, tp=len(groups[0]))
    signature = digest(encoded(settings))
    config = work / "engine.json"
    if config.exists() and load(config) != settings:
        raise ValueError("模型、计划或 Prompt 已变更，请换新的 --work-dir")
    (work / "batches").mkdir(exist_ok=True)
    save(config, settings)

    def saved(job):
        if batch_file(work, job).exists():
            return load_batch(work, job, signature)["counts"]
        return None

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        stats = {i: s for i, s in enumerate(pool.map(saved, jobs)) if s is not None}
    pending = [job for job in jobs if job["id"] not in stats]
    print(f"[断点] 已完成 {len(stats):,} 批，待运行 {len(pending):,} 批", flush=True)
    if pending:
        run_groups(args, pending, signature, stats, manifest, factory)
    totals = Counter()
    for item in stats.values():
        totals.update(item)
    report = dict(plan=manifest["signature"], signature=signature, counts=totals,
                  incomplete=[stats[i].get("INCOMPLETE", 0) for i in range(len(jobs))])
    save(work / "inference.json", report)
    print(f"[推理完成] {dict(totals)}", flush=True)
    return report
