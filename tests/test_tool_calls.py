import json
import unittest
from concurrent.futures import ThreadPoolExecutor

from fastapi import HTTPException

from app import fastapi_server_llm as server
from app.fastapi_server_llm import (
    ChatCompletionRequest,
    ChatMessage,
    Tool,
    ToolCall,
    ToolCallFunction,
    build_completion_prompt,
    build_prompt,
    parse_tool_call_response,
)


def make_tool():
    return Tool(
        function={
            "name": "convert_temperature",
            "description": "Convert Celsius to Fahrenheit",
            "parameters": {
                "type": "object",
                "properties": {
                    "celsius": {"type": "number"},
                    "unit": {"type": "string", "enum": ["C"], "maxLength": 1},
                },
                "required": ["celsius"],
                "additionalProperties": False,
            },
        }
    )


class ToolCallTests(unittest.TestCase):
    def test_parses_call_and_returns_openai_shape(self):
        calls = parse_tool_call_response(
            '{"tool_calls":[{"name":"convert_temperature",'
            '"arguments":{"celsius":23,"unit":"C"}}]}',
            [make_tool()],
            "auto",
        )

        self.assertEqual(len(calls), 1)
        self.assertTrue(calls[0].id.startswith("call_"))
        self.assertEqual(calls[0].type, "function")
        self.assertEqual(calls[0].function.name, "convert_temperature")
        self.assertEqual(
            json.loads(calls[0].function.arguments),
            {"celsius": 23, "unit": "C"},
        )

    def test_auto_keeps_plain_text_as_assistant_content(self):
        self.assertIsNone(
            parse_tool_call_response("The answer is 73.4 F.", [make_tool()], "auto")
        )

    def test_rejects_malformed_or_unknown_tool_calls(self):
        invalid_outputs = [
            '{"tool_calls":',
            '{"tool_calls":[{"name":"unknown","arguments":{}}]}',
            '{"tool_calls":[{"name":"convert_temperature","arguments":{"unit":"C"}}]}',
            '{"tool_calls":[{"name":"convert_temperature","arguments":{"celsius":"23"}}]}',
            '{"tool_calls":[{"name":"convert_temperature",'
            '"arguments":{"celsius":23,"unit":"Celsius"}}]}',
        ]
        for output in invalid_outputs:
            with self.subTest(output=output):
                with self.assertRaises(ValueError):
                    parse_tool_call_response(output, [make_tool()], "auto")

    def test_required_and_named_choices_are_enforced(self):
        with self.assertRaises(ValueError):
            parse_tool_call_response("No tool needed.", [make_tool()], "required")

        with self.assertRaises(ValueError):
            parse_tool_call_response(
                '{"tool_calls":[{"name":"convert_temperature",'
                '"arguments":{}},{"name":"convert_temperature","arguments":{}}]}',
                [make_tool()],
                {"type": "function", "function": {"name": "convert_temperature"}},
            )

        with self.assertRaises(ValueError):
            parse_tool_call_response(
                '{"tool_calls":[{"name":"convert_temperature","arguments":{}}]}',
                [
                    make_tool(),
                    Tool(function={"name": "other", "parameters": {"type": "object"}}),
                ],
                {"type": "function", "function": {"name": "other"}},
            )

    def test_prompt_includes_definitions_and_tool_history(self):
        request = ChatCompletionRequest(
            messages=[
                ChatMessage(role="assistant", content=None, tool_calls=[
                    ToolCall(
                        id="call_example",
                        function=ToolCallFunction(
                            name="convert_temperature",
                            arguments='{"celsius":23}',
                        ),
                    )
                ]),
                ChatMessage(
                    role="tool",
                    tool_call_id="call_example",
                    content="73.4 F",
                ),
                ChatMessage(role="user", content="Thanks"),
            ],
            tools=[make_tool()],
            tool_choice="auto",
        )

        prompt = build_completion_prompt(request)
        self.assertIn('"name": "convert_temperature"', prompt)
        self.assertIn('{"tool_calls": [{"name": "convert_temperature"', prompt)
        self.assertIn("Tool result (call_example): 73.4 F", prompt)
        self.assertTrue(prompt.endswith("Assistant:"))

    def test_no_tools_keeps_existing_prompt_format(self):
        messages = [ChatMessage(role="user", content="Hello")]
        request = ChatCompletionRequest(messages=messages)
        self.assertEqual(build_completion_prompt(request), build_prompt(messages))

    def test_strict_tool_rejects_non_strict_schema(self):
        tool = Tool(
            function={
                "name": "lookup",
                "strict": True,
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                },
            }
        )
        with self.assertRaises(HTTPException):
            server.validate_tool_request([tool], "auto")


class ToolCallEndpointTests(unittest.IsolatedAsyncioTestCase):
    class FakeModel:
        model_path = "qwen3.5-test-model"

        def __init__(self, response_text):
            self.response_text = response_text
            self.enable_thinking = None

        def generate(self, prompt, request_id, **kwargs):
            self.enable_thinking = kwargs["enable_thinking"]
            state = server.request_states[request_id]
            with state.lock:
                state.append_runtime_text(self.response_text)
                state.finish_output()
                state.completed.set()
            return 0

    def setUp(self):
        self.original_model = server.rkllm_model
        self.original_executor = server.executor
        self.original_timeout = server.config.timeout_seconds
        server.rkllm_model = self.FakeModel(
            '{"tool_calls":[{"name":"convert_temperature",'
            '"arguments":{"celsius":23,"unit":"C"}}]}'
        )
        server.executor = ThreadPoolExecutor(max_workers=1)
        server.config.timeout_seconds = 2

    def tearDown(self):
        server.executor.shutdown(wait=True)
        server.executor = self.original_executor
        server.rkllm_model = self.original_model
        server.config.timeout_seconds = self.original_timeout
        server.request_states.clear()
        server.active_requests = 0

    def make_request(self, stream=False):
        return ChatCompletionRequest(
            messages=[ChatMessage(role="user", content="Convert 23 C.")],
            tools=[make_tool()],
            tool_choice="required",
            stream=stream,
        )

    async def test_non_streaming_returns_tool_calls(self):
        response = await server.create_chat_completion(self.make_request())

        choice = response.choices[0]
        self.assertEqual(choice.finish_reason, "tool_calls")
        self.assertEqual(choice.message.content, "")
        self.assertEqual(choice.message.tool_calls[0].function.name, "convert_temperature")
        self.assertFalse(server.rkllm_model.enable_thinking)

    async def test_explicit_thinking_is_preserved_for_tool_requests(self):
        request = self.make_request()
        request.enable_thinking = True

        await server.create_chat_completion(request)

        self.assertTrue(server.rkllm_model.enable_thinking)

    async def test_plain_chat_keeps_reasoning_model_default(self):
        request = ChatCompletionRequest(
            messages=[ChatMessage(role="user", content="Hello.")]
        )

        await server.create_chat_completion(request)

        self.assertTrue(server.rkllm_model.enable_thinking)

    async def test_streaming_returns_tool_call_delta(self):
        response = await server.create_chat_completion(self.make_request(stream=True))
        events = []
        async for chunk in response.body_iterator:
            if isinstance(chunk, bytes):
                chunk = chunk.decode("utf-8")
            for event in chunk.split("\n\n"):
                if event.startswith("data: ") and event[6:] != "[DONE]":
                    events.append(json.loads(event[6:]))

        tool_event = next(
            event for event in events
            if event["choices"][0]["delta"].get("tool_calls")
        )
        self.assertEqual(
            tool_event["choices"][0]["delta"]["tool_calls"][0]["function"]["name"],
            "convert_temperature",
        )
        self.assertEqual(events[-1]["choices"][0]["finish_reason"], "tool_calls")

    async def test_non_streaming_rejects_malformed_required_call(self):
        server.rkllm_model.response_text = '{"tool_calls":'

        with self.assertRaises(HTTPException) as raised:
            await server.create_chat_completion(self.make_request())

        self.assertEqual(raised.exception.status_code, 502)

    async def test_invalid_tool_call_history_returns_bad_request(self):
        request = ChatCompletionRequest(
            messages=[
                ChatMessage(
                    role="assistant",
                    content=None,
                    tool_calls=[
                        ToolCall(
                            id="call_example",
                            function=ToolCallFunction(
                                name="lookup",
                                arguments='{"value":NaN}',
                            ),
                        )
                    ],
                )
            ]
        )

        with self.assertRaises(HTTPException) as raised:
            await server.create_chat_completion(request)

        self.assertEqual(raised.exception.status_code, 400)

    async def test_streaming_emits_error_for_malformed_required_call(self):
        server.rkllm_model.response_text = '{"tool_calls":'
        response = await server.create_chat_completion(self.make_request(stream=True))
        chunks = []
        async for chunk in response.body_iterator:
            chunks.append(chunk.decode("utf-8") if isinstance(chunk, bytes) else chunk)

        self.assertTrue(any('"type": "server_error"' in chunk for chunk in chunks))
        self.assertFalse(any('"finish_reason": "tool_calls"' in chunk for chunk in chunks))


if __name__ == "__main__":
    unittest.main()
