import subprocess

import pytest
import requests

from aprsynth import server
from aprsynth.models import ModelConfig


class FakeProcess:
    def __init__(self, exit_code=None, hangs=False):
        self.exit_code = exit_code
        self.hangs = hangs
        self.calls = []

    def poll(self):
        return self.exit_code

    def terminate(self):
        self.calls.append("terminate")

    def kill(self):
        self.calls.append("kill")
        self.hangs = False

    def wait(self, timeout=None):
        if self.hangs:
            raise subprocess.TimeoutExpired("vllm", timeout)


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    monkeypatch.setattr(server.time, "sleep", lambda seconds: None)


def test_model_settings_reach_the_command_and_the_environment():
    model = ModelConfig(
        name="model",
        api_key="key",
        serve={"port": 9000, "max_model_len": 4096, "cuda_visible_devices": "0,1"},
    )
    config = server.server_config_from_model(model)

    command = server.build_vllm_command(config)
    environment = server.build_vllm_environment(config)

    assert command[:3] == ["vllm", "serve", "model"]
    assert command[command.index("--port") + 1] == "9000"
    assert command[command.index("--max-model-len") + 1] == "4096"
    assert command[command.index("--api-key") + 1] == "key"
    assert environment["CUDA_VISIBLE_DEVICES"] == "0,1"


def test_launched_models_use_the_serving_port():
    model = ModelConfig(name="model", serve={"require_launch": True, "port": 9000})

    assert server.with_launch_base_url(model).base_url == "http://localhost:9000/v1"


def test_waiting_ends_when_the_server_answers(monkeypatch):
    responses = [requests.ConnectionError(), 200]

    def fake_get(url, timeout):
        response = responses.pop(0)
        if isinstance(response, Exception):
            raise response
        result = requests.Response()
        result.status_code = response
        return result

    monkeypatch.setattr(server.requests, "get", fake_get)

    assert server.wait_until_ready("http://host/v1", timeout=5, process=FakeProcess())
    assert not responses


def test_waiting_stops_if_the_server_process_dies():
    process = FakeProcess(exit_code=1)

    assert not server.wait_until_ready("http://host/v1", timeout=5, process=process)


def test_start_launches_vllm_and_writes_its_log(monkeypatch, tmp_path):
    commands = []

    def fake_popen(command, **options):
        commands.append(command)
        return FakeProcess()

    monkeypatch.setattr(server.shutil, "which", lambda name, path: "/bin/vllm")
    monkeypatch.setattr(server.subprocess, "Popen", fake_popen)
    log_file = tmp_path / "logs" / "vllm.log"
    config = server.VLLMServerConfig(model="model", log_file=str(log_file))

    running = server.start_vllm_process(config)
    running.stop()

    assert commands[0][0] == "/bin/vllm"
    assert log_file.exists()
    assert running.log_handle.closed


def test_start_fails_clearly_without_vllm(monkeypatch):
    monkeypatch.setattr(server.shutil, "which", lambda name, path: None)

    with pytest.raises(RuntimeError, match="vllm executable not found"):
        server.start_vllm_process(server.VLLMServerConfig(model="model"))


def test_server_that_does_not_terminate_is_killed():
    process = FakeProcess(hangs=True)

    server.RunningVLLMServer(process=process).stop()

    assert process.calls == ["terminate", "kill"]
