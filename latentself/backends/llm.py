import os

from . import post


class OutputLimitExceeded(ValueError):
    """The inference server stopped before returning a complete response."""


class LocalLLM:
    def __init__(self):
        if os.environ.get("LATENTSELF_LLM", "local") != "local":
            raise ValueError("batch inference requires LATENTSELF_LLM=local")
        self.url = os.environ.get("LATENTSELF_LLM_URL", "http://127.0.0.1:8000/v1").rstrip("/")
        self.model = os.environ.get("LATENTSELF_LLM_MODEL", "qwen3.8-27b")

    def chat(self, messages, images=(), json_schema=None, max_tokens=None):
        import json
        messages = list(messages)
        if images:
            content = [{"type": "image_url", "image_url": {"url": image}} for image in images]
            content.append({"type": "text", "text": messages[-1]["content"]})
            messages[-1] = {**messages[-1], "content": content}
        payload = dict(model=self.model, messages=messages, temperature=0.2,
                       chat_template_kwargs={"enable_thinking": False})
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if json_schema:
            payload["response_format"] = {"type": "json_schema",
                                          "json_schema": {"name": "result", "schema": json_schema}}
        choice = post(self.url + "/chat/completions", payload, timeout=300)["choices"][0]
        if choice.get("finish_reason") == "length":
            raise OutputLimitExceeded(f"incomplete model response: output or context limit reached (max_tokens={max_tokens})")
        result = choice["message"]["content"]
        return json.loads(result) if json_schema else result


CODEX = "/Applications/ChatGPT.app/Contents/Resources/codex-cli/CodexCLI.app/Contents/MacOS/codex"


class CodexLLM:
    """A chat backend that runs `codex exec` once per request.

    The conversation material goes through stdin; Codex runs read-only in an empty folder, so the
    only output is the structured last message. Opt in with LATENTSELF_LLM=codex.
    """

    def __init__(self, model=None, effort=None):
        self.model = model or os.environ.get("LATENTSELF_CODEX_MODEL", "gpt-6.2-sol")
        self.effort = effort or os.environ.get("LATENTSELF_CODEX_EFFORT", "medium")
        self.binary = os.environ.get("LATENTSELF_CODEX", CODEX)

    def chat(self, messages, images=(), json_schema=None, max_tokens=None):
        import json
        import subprocess
        import tempfile
        from pathlib import Path
        from . import InferenceUnavailable
        if images:
            raise ValueError("the Codex backend does not take images")
        system = "\n".join(m["content"] for m in messages if m["role"] == "system")
        data = "\n\n".join(m["content"] for m in messages if m["role"] != "system")
        prompt = (system + "\n\n不要运行命令或读取文件，只根据 <stdin> 中的材料直接回答。"
                  + ("按给定 JSON schema 输出。" if json_schema else ""))
        with tempfile.TemporaryDirectory(prefix="lself-codex-") as tmp:
            out = Path(tmp) / "out.txt"
            cmd = [self.binary, "exec", "-m", self.model, "-c", f"model_reasoning_effort={json.dumps(self.effort)}",
                   "-s", "read-only", "--skip-git-repo-check", "--ephemeral", "-C", tmp, "-o", str(out)]
            if json_schema:
                (Path(tmp) / "schema.json").write_text(json.dumps(json_schema))
                cmd += ["--output-schema", str(Path(tmp) / "schema.json")]
            try:
                run = subprocess.run(cmd + [prompt], input=data, capture_output=True, text=True, timeout=900)
            except subprocess.TimeoutExpired as exc:
                raise OSError("codex exec timed out") from exc
            if run.returncode or not out.exists():
                tail = (run.stderr or run.stdout)[-400:]
                if any(s in tail.lower() for s in ("rate limit", "usage limit", "quota", "401", "unauthorized")):
                    raise InferenceUnavailable(f"codex unavailable: {tail}")
                raise OSError(f"codex exec failed ({run.returncode}): {tail}")
            result = out.read_text()
        return json.loads(result) if json_schema else result
