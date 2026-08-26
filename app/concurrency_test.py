#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
并发测试脚本：压测 /api/process 接口

示例：
python concurrency_test.py \
  --url http://127.0.0.1:5000/api/process \
  --requests 100 \
  --concurrency 10 \
  --post-level 1
"""

import argparse
import json
import statistics
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime


def percentile(values, p):
    if not values:
        return 0.0
    if len(values) == 1:
        return values[0]
    s = sorted(values)
    k = (len(s) - 1) * p
    f = int(k)
    c = min(f + 1, len(s) - 1)
    if f == c:
        return s[f]
    return s[f] + (s[c] - s[f]) * (k - f)


def build_payload(index, post_level, name_prefix, request_prefix):
    now_ms = int(time.time() * 1000)
    return {
        "name": f"{name_prefix}{index}",
        "appointId": f"{request_prefix}-task-{index}",
        "planId": f"{request_prefix}-plan-{index}",
        "speakId": f"{request_prefix}-speak-{index}",
        "postLevel": post_level,
        "content": [
            {
                "speakerItem": {"name": f"{name_prefix}{index}"},
                "start": now_ms,
                "end": now_ms + 5000,
                "result": "我推荐李四，该同志政治素质好，工作能力强，群众认可度高。",
                "resultTemp": "",
                "words": [],
                "id": index,
                "msgtype": "text"
            }
        ]
    }


def send_one(url, timeout, payload, req_id, start_event=None):
    # 可选：等待统一起跑信号，尽量“同时发起”
    if start_event is not None:
        start_event.wait()

    start = time.perf_counter()
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url=url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            cost = time.perf_counter() - start
            try:
                body_json = json.loads(body)
            except Exception:
                body_json = None

            ok = resp.status == 200 and isinstance(body_json, dict) and body_json.get("success") is True
            # “服务接收到请求”的判定：拿到了HTTP响应（2xx/4xx都算已到达服务）
            received_by_service = True
            err = ""
            if not ok:
                if isinstance(body_json, dict) and body_json.get("error"):
                    err = str(body_json.get("error"))
                else:
                    err = f"HTTP {resp.status} / body={body[:200]}"

            task_id_in_response = ""
            if isinstance(body_json, dict):
                task_id_in_response = str(body_json.get("taskId", ""))

            request_task_id = str(payload.get("appointId", ""))
            task_id_matched = bool(task_id_in_response) and task_id_in_response == request_task_id
            return {
                "id": req_id,
                "ok": ok,
                "status": resp.status,
                "cost": cost,
                "error": err,
                "received_by_service": received_by_service,
                "request_task_id": request_task_id,
                "response_task_id": task_id_in_response,
                "task_id_matched": task_id_matched,
            }
    except urllib.error.HTTPError as e:
        cost = time.perf_counter() - start
        body = e.read().decode("utf-8", errors="replace") if hasattr(e, "read") else ""
        return {
            "id": req_id,
            "ok": False,
            "status": e.code,
            "cost": cost,
            "error": f"HTTPError {e.code}: {body[:200]}",
            "received_by_service": True,
            "request_task_id": str(payload.get("appointId", "")),
            "response_task_id": "",
            "task_id_matched": False,
        }
    except Exception as e:
        cost = time.perf_counter() - start
        return {
            "id": req_id,
            "ok": False,
            "status": 0,
            "cost": cost,
            "error": f"Exception: {e}",
            "received_by_service": False,
            "request_task_id": str(payload.get("appointId", "")),
            "response_task_id": "",
            "task_id_matched": False,
        }


def main():
    parser = argparse.ArgumentParser(description="并发压测 /api/process 接口")
    parser.add_argument("--url", default="http://127.0.0.1:5000/api/process", help="接口地址")
    parser.add_argument("--requests", type=int, default=50, help="总请求数")
    parser.add_argument("--concurrency", type=int, default=10, help="并发数")
    parser.add_argument("--timeout", type=int, default=180, help="单请求超时时间(秒)")
    parser.add_argument("--post-level", type=int, default=1, choices=[1, 2, 3, 4], help="postLevel 场景")
    parser.add_argument("--name-prefix", default="并发测试用户", help="姓名前缀")
    parser.add_argument(
        "--strict-start",
        action="store_true",
        help="启用后并发任务先就绪，再统一同时起跑（适合测试并发10同时发）",
    )
    args = parser.parse_args()

    if args.requests <= 0 or args.concurrency <= 0:
        raise ValueError("--requests 和 --concurrency 必须大于 0")

    print("=" * 80)
    print("并发测试开始")
    print(f"时间: {datetime.now().isoformat()}")
    print(f"URL: {args.url}")
    print(f"总请求数: {args.requests}")
    print(f"并发数: {args.concurrency}")
    print(f"postLevel: {args.post_level}")
    print(f"超时: {args.timeout}s")
    print(f"统一起跑: {'开启' if args.strict_start else '关闭'}")
    print("=" * 80)

    t0 = time.perf_counter()
    results = []
    lock = threading.Lock()
    request_prefix = f"load{int(time.time())}"
    start_event = threading.Event() if args.strict_start else None

    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = []
        for i in range(1, args.requests + 1):
            payload = build_payload(i, args.post_level, args.name_prefix, request_prefix)
            futures.append(pool.submit(send_one, args.url, args.timeout, payload, i, start_event))

        if start_event is not None:
            # 给线程池一点时间把任务排队就绪，再统一放行
            time.sleep(0.2)
            start_event.set()

        done = 0
        for fu in as_completed(futures):
            r = fu.result()
            with lock:
                results.append(r)
                done += 1
                if done % 10 == 0 or done == args.requests:
                    print(f"进度: {done}/{args.requests}")

    total_cost = time.perf_counter() - t0
    costs = [x["cost"] for x in results]
    ok_list = [x for x in results if x["ok"]]
    fail_list = [x for x in results if not x["ok"]]
    service_received = [x for x in results if x.get("received_by_service")]
    service_not_received = [x for x in results if not x.get("received_by_service")]
    task_id_matched = [x for x in results if x.get("task_id_matched")]

    qps = len(results) / total_cost if total_cost > 0 else 0.0
    success_rate = (len(ok_list) / len(results) * 100.0) if results else 0.0

    print("\n" + "=" * 80)
    print("测试结果")
    print("=" * 80)
    print(f"总耗时: {total_cost:.3f}s")
    print(f"吞吐(QPS): {qps:.2f}")
    print(f"成功: {len(ok_list)}")
    print(f"失败: {len(fail_list)}")
    print(f"成功率: {success_rate:.2f}%")
    print(f"服务已接收(有HTTP响应): {len(service_received)}/{len(results)}")
    print(f"响应taskId与请求appointId一致: {len(task_id_matched)}/{len(results)}")

    if costs:
        print("\n耗时统计(秒):")
        print(f"  min: {min(costs):.3f}")
        print(f"  mean: {statistics.mean(costs):.3f}")
        print(f"  p50: {percentile(costs, 0.50):.3f}")
        print(f"  p95: {percentile(costs, 0.95):.3f}")
        print(f"  p99: {percentile(costs, 0.99):.3f}")
        print(f"  max: {max(costs):.3f}")

    if fail_list:
        print("\n失败明细(最多前10条):")
        for item in fail_list[:20]:
            print(f"  id={item['id']}, status={item['status']}, cost={item['cost']:.3f}s, error={item['error']}")

    if service_not_received:
        print("\n未确认服务接收(网络/超时/连接异常，最多前10条):")
        for item in service_not_received[:10]:
            print(
                f"  id={item['id']}, req_task={item['request_task_id']}, "
                f"status={item['status']}, error={item['error']}"
            )

    print("=" * 80)


if __name__ == "__main__":
    main()
