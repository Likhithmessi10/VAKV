import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def env():
    return json.load(open(os.path.join(HERE, "results", "environment.json")))


def gpu_mem_mb():
    return env().get("gpu_mem_mb", 4096)
