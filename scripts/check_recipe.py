"""Chapter 18: pass the printed DSML example through three real protocol adapters.

Requires Python >= 3.10 with deepseek-recipe==0.2.0. Model output and usage are
synthetic. The test never calls an inference server or runs the named tool.
"""
from importlib.metadata import version
import json
from pathlib import Path
import re

from deepseek_recipe import (
    ChatCompletionRequest, ConversionOptions, DeepseekV41Encoding,
    InferenceChunk, InferenceFinishReason, MessagesRequest, PromptUsage,
    ResponsesRequest, StreamProcessor,
)

MODEL = "DeepSeek-V4.1-Flash"
CHAPTER = next((Path(__file__).resolve().parents[1] / "textbook").glob("18_*.md"))


def events(adapter, request, parts):
    converted = adapter(dict(model=MODEL, **request)).convert(ConversionOptions())
    prompt = DeepseekV41Encoding().render_conversation(converted.conversation).prompt
    assert "run_tests" in prompt and prompt.endswith("<think>")
    generator = adapter.chunk_generator(converted, "demo", MODEL)
    stream = StreamProcessor(generator, converted.parsing_options)
    try:
        chunks = stream.push(InferenceChunk.ready(system_fingerprint="demo", prompt_usage=PromptUsage(prompt_tokens=4)))
        for text in parts:
            chunks.extend(stream.push(InferenceChunk.text(text, token_count=1)))
        chunks.extend(stream.push(InferenceChunk.finish(InferenceFinishReason.Stop)))
        chunks.extend(stream.finish())
        return [json.loads(chunk.to_json()) for chunk in chunks]
    finally:
        stream.close()


def read_call(adapter, output):
    # This example has exactly one tool call. For concurrent calls, group by ID/index first.
    if adapter is ChatCompletionRequest:
        choices = [c for event in output for c in event["choices"]]
        blocks = [t["function"] for c in choices for t in c["delta"].get("tool_calls", [])]
        pieces = [b["arguments"] for b in blocks]
        name = "".join(b.get("name", "") for b in blocks)
        assert any(c["finish_reason"] == "tool_calls" for c in choices)
    elif adapter is ResponsesRequest:
        name, = [e["item"]["name"] for e in output if e["type"] == "response.output_item.added"
                 and e["item"]["type"] == "function_call"]
        pieces = [e["delta"] for e in output if e["type"] == "response.function_call_arguments.delta"]
        assert any(e["type"] == "response.completed" for e in output)
    else:
        name, = [e["content_block"]["name"] for e in output if e["type"] == "content_block_start"
                 and e["content_block"]["type"] == "tool_use"]
        pieces = [e["delta"]["partial_json"] for e in output if e["type"] == "content_block_delta"
                  and e["delta"]["type"] == "input_json_delta"]
        assert any(e["type"] == "message_delta" and e["delta"]["stop_reason"] == "tool_use" for e in output)
    return name, json.loads("".join(pieces))


def main():
    if not __debug__ or version("deepseek-recipe") != "0.2.0":
        raise SystemExit("Use deepseek-recipe==0.2.0 and enable assertions")
    md = CHAPTER.read_text(encoding="utf-8")
    tool = json.loads(re.search(r"```json\n(.+?)\n```", md, re.S).group(1))
    block = re.search(r"```text\n(.+?)\n```", md, re.S).group(1)
    text = "</think>\n\n" + block
    f = tool["function"]
    messages = [dict(role="user", content="运行月报测试")]
    cases = [
        (ChatCompletionRequest, dict(messages=messages, tools=[tool])),
        (ResponsesRequest, dict(input=messages, tools=[dict(type="function", **f)])),
        (MessagesRequest, dict(messages=messages, max_tokens=128, tools=[
            dict(name=f["name"], description=f["description"], input_schema=f["parameters"])])),
    ]
    for adapter, body in cases:
        for parts in ([text], list(text)):
            name, args = read_call(adapter, events(adapter, body, parts))
            assert name == "run_tests" and args == {"suite": "monthly", "limit": 2}
            assert type(args["limit"]) is int
        print(adapter.__name__, "whole/character chunks OK", name, args)


if __name__ == "__main__":
    main()
