"""Shared helpers and base classes for test_stubbed*.py (split for the 100-line limit)."""
"""ferrum_model.py, ferrum_tasks.py and make_task_data.py's CLI guard against fake `lighteval`
modules, so they are exercised without LightEval installed. Plain stdlib."""


import atexit
import importlib.util
import io
import json
import os
import runpy
import sys
import types
import unittest
import urllib.error
import urllib.request
from unittest import mock


HERE = os.path.dirname(os.path.abspath(__file__))


class Rec:
    """Keyword-only record standing in for Doc / ModelResponse / LightevalTaskConfig."""
    def __init__(self, **kw):
        self.__dict__.update(kw)


def fake_lighteval():
    def mod(name, **attrs):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        return m

    metrics = types.SimpleNamespace(word_perplexity="wp", byte_perplexity="bp", bits_per_byte="bpb", loglikelihood_acc="acc")
    sampling = types.SimpleNamespace(GENERATIVE="gen", LOGPROBS="lp")
    cached = lambda _method: (lambda f: f)  # noqa: E731
    cache = type("SampleCache", (), {"__init__": lambda self, config: setattr(self, "config", config)})
    return {
        "lighteval": mod("lighteval"),
        "lighteval.models": mod("lighteval.models"),
        "lighteval.models.abstract_model": mod("lighteval.models.abstract_model", LightevalModel=object),
        "lighteval.models.model_output": mod("lighteval.models.model_output", ModelResponse=Rec),
        "lighteval.tasks": mod("lighteval.tasks"),
        "lighteval.tasks.requests": mod("lighteval.tasks.requests", Doc=Rec, SamplingMethod=sampling),
        "lighteval.tasks.lighteval_task": mod("lighteval.tasks.lighteval_task", LightevalTaskConfig=Rec),
        "lighteval.utils": mod("lighteval.utils"),
        "lighteval.utils.cache_management": mod("lighteval.utils.cache_management", SampleCache=cache, cached=cached),
        "lighteval.metrics": mod("lighteval.metrics"),
        "lighteval.metrics.metrics": mod("lighteval.metrics.metrics", Metrics=metrics),
    }


def load(name):
    with mock.patch.dict(sys.modules, fake_lighteval()):
        spec = importlib.util.spec_from_file_location("stub_" + name, os.path.join(HERE, name + ".py"))
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
    return m


class FakeResp:
    def __init__(self, body):
        self.body = body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self):
        return json.dumps(self.body).encode()


class TasksTestBase(unittest.TestCase):
    pass


class ModelTestBase(unittest.TestCase):
    def setUp(self):
        self.fm = load("ferrum_model")
        env = {"FERRUM_URL": "http://h:1/", "FERRUM_BATCH": "2", "FERRUM_CACHE_DIR": "/nonexistent-cache"}
        p = mock.patch.dict(os.environ, env)
        p.start()
        self.addCleanup(p.stop)
        os.environ.pop("FERRUM_TOKEN", None)
        self.cfg = Rec()
        self.m = self.fm.FerrumModel(self.cfg)


class UsageTestBase(unittest.TestCase):
    pass
