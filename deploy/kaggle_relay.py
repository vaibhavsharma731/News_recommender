"""Kaggle side of the V2-C relay. This worker has no database credentials."""
import hashlib

import requests

from src import compute_control


class Relay:
    def __init__(self, url, key, run):
        self.url = url
        self.headers = {"X-NewsRec-Run": run, "X-NewsRec-Key": key}
        self.published = False

    def call(self, action, *, index=0, raw=None, timeout=45, **values):
        response = requests.post(self.url + "/" + action, params={"index": index},
                                 headers=self.headers, data=raw, json=values if raw is None else None,
                                 allow_redirects=False, timeout=(10, timeout))
        if response.status_code == 403:
            raise InterruptedError("Job access revoked")
        if response.status_code != 200:
            raise RuntimeError("V2-C relay failed during " + action)
        return response.content if action == "csv" else response.json()

    def claim(self, engine, key, role):
        if role != "v2c":
            raise ValueError("Invalid relay role")
        return self.call("claim")

    def tick(self, engine, key, metrics, running):
        try:
            return self.call("tick", running=running, metrics=metrics, timeout=10)["action"]
        except InterruptedError:
            return "stop"

    def finish(self, engine, key, result, metrics):
        if not self.published:
            try:
                self.call("finish", result=result, metrics=metrics)
            except InterruptedError:
                pass  # Off or an already committed publication revoked this key.

    def download(self, engine, job, path):
        digest = hashlib.sha256()
        with path.open("wb") as out:
            for index in range((job["bytes"] + 2**20 - 1) // 2**20):
                chunk = self.call("csv", index=index)
                out.write(chunk)
                digest.update(chunk)
        if path.stat().st_size != job["bytes"] or digest.hexdigest() != job["digest"]:
            raise ValueError("Incomplete CSV")

    @compute_control.managed("v2c")
    def build(self, job, path, metrics):
        from live_pipline_v2 import build

        version = build.recipe()
        parts = seen = staged = 0
        digest = hashlib.sha256()

        def existing(ids):
            return self.call("hashes", ids=ids, recipe=version)

        def send(block):
            nonlocal parts
            self.call("block", index=parts, raw=bytes(block))
            digest.update(block)
            parts += 1

        worker = build.connect()
        try:
            if build.verify_worker(worker).get("v2c_version") != 1:
                raise ValueError("Expected a V2-C worker")
            metrics["phase"] = "Preparing articles"
            for records in build.read_csv(path, job["batch"]):
                compute_control.boundary("v2c")
                metrics["phase"] = "Embedding and extracting entities"
                block = bytearray()
                for row in build.infer(None, records, worker, strict=True, existing=existing):
                    line = build.serialize_row(row).encode()
                    if block and len(block) + len(line) > 8 * 2**20:
                        send(block)
                        block.clear()
                    block.extend(line)
                    staged += 1
                if block:
                    send(block)
                seen += len(records)
                metrics.update(processed=seen, staged=staged, phase="Preparing articles")
        finally:
            worker.close()
        compute_control.boundary("v2c")
        metrics["phase"] = "Publishing articles and grouping events"
        result = self.call("publish", parts=parts, input=seen, staged=staged, recipe=version,
                           digest=digest.hexdigest(), timeout=job["minutes"] * 60)
        self.published = True
        metrics.update(result)
