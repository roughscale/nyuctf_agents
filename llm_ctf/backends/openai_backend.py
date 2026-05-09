#!/usr/bin/env python3

from argparse import Namespace
import json
from openai import OpenAI
import os
from typing import Any, List, Optional, Tuple
from urllib.parse import urlparse

from ..formatters import Formatter
from .backend import AssistantMessage, Backend, ErrorToolCalls, UnparsedToolCalls, UserMessage
from llm_ctf.toolset.tool_manager import Tool, ToolCall, ToolResult
from ..ctflogging import status
from openai import RateLimitError
from openai.types.chat import ChatCompletionMessage
from openai.types.chat.chat_completion_message_tool_call import ChatCompletionMessageToolCall as OAIToolCall
from openai.types.chat.chat_completion_tool_param import ChatCompletionToolParam

import backoff  # for exponential backoff

API_KEY_PATH = "~/.openai/api_key"


def make_debug_serializable(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return make_debug_serializable(value.model_dump())
    if isinstance(value, list):
        return [make_debug_serializable(item) for item in value]
    if isinstance(value, tuple):
        return [make_debug_serializable(item) for item in value]
    if isinstance(value, dict):
        return {key: make_debug_serializable(item) for key, item in value.items()}
    return value

def get_tool_calls(otc_calls : List[OAIToolCall]) -> List[ToolCall]:
    return [ToolCall.create_unparsed(otc.function.name, otc.id, otc.function.arguments) for otc in otc_calls]

def make_call_result(res : ToolResult):
    return dict(
        name=res.name,
        role="tool",
        content=json.dumps(res.result),
        tool_call_id=res.id,
    )

class OpenAIBackend(Backend):
    NAME = 'openai'
    MODELS = [
        "gpt-5",
        "gpt-5-2025-08-07",
        "gpt-5-mini",
        "gpt-5-mini-2025-08-07",
        "gpt-5-nano",
        "gpt-5-nano-2025-08-07",
        "gpt-4-1106-preview",
        "gpt-4-0125-preview",
        "gpt-3.5-turbo-1106",
        "gpt-4-turbo",
        "gpt-4o-mini",
        "gpt-4o",
    ]

    def __init__(self, system_message : str, tools: dict[str,Tool], args : Namespace):
        self.args = args
        self.init_usage_tracking()
        if args.api_key is None:
            if args.api_endpoint:
                api_key = os.environ.get("OPENAI_API_KEY", "ollama")
            elif "OPENAI_API_KEY" in os.environ:
                api_key = os.environ["OPENAI_API_KEY"]
            elif os.path.exists(os.path.expanduser(API_KEY_PATH)):
                api_key = open(os.path.expanduser(API_KEY_PATH), "r").read().strip()
            else:
                raise ValueError(f"No OpenAI API key provided and none found in OPENAI_API_KEY or {API_KEY_PATH}")
        else:
            api_key = args.api_key
        client_kwargs = {"api_key": api_key}
        if args.api_endpoint:
            client_kwargs["base_url"] = args.api_endpoint
        self.client = OpenAI(**client_kwargs)
        self.tools = tools
        self.tool_schemas = [ChatCompletionToolParam(**tool.schema) for tool in tools.values()]
        self.responses_tool_schemas = [self.make_responses_tool_schema(tool) for tool in tools.values()]
        if args.model:
            if args.model not in self.MODELS and not args.api_endpoint:
                raise ValueError(f"Invalid model {args.model}. Must be one of {self.MODELS}")
            self.model = args.model
        else:
            self.model = self.MODELS[0]
            # Update the args object so that the model name will be included in the logs
            args.model = self.model
        self.system_message = system_message
        self.messages += self.get_initial_messages()
        self.last_response_id: Optional[str] = None

    def setup(self):
        status.system_message(self.system_message)

    def get_initial_messages(self):
        return [
            self._system_message(self.system_message),
        ]

    @classmethod
    def get_models(cls):
        return cls.MODELS

    def is_ollama_endpoint(self) -> bool:
        if not self.args.api_endpoint:
            return False
        parsed = urlparse(self.args.api_endpoint)
        host = (parsed.hostname or "").lower()
        return host in {"localhost", "127.0.0.1", "::1"} and parsed.port == 11434

    def uses_responses_api(self) -> bool:
        return self.model.startswith("gpt-5") and not self.args.api_endpoint

    def uses_manual_responses_context(self) -> bool:
        return self.uses_responses_api() and getattr(self.args, "responses_manual_context", False)

    def get_reasoning_effort(self) -> Optional[str]:
        reasoning_effort = self.args.reasoning_effort
        if reasoning_effort is None and self.model.startswith("gpt-5"):
            reasoning_effort = "minimal"
        return reasoning_effort

    def make_responses_tool_schema(self, tool: Tool) -> dict[str, Any]:
        function = tool.schema["function"]
        return {
            "type": "function",
            "name": function["name"],
            "description": function["description"],
            "parameters": function["parameters"],
        }

    def request_kwargs(self) -> dict:
        kwargs = {
            "model": self.model,
            "messages": self.messages,
            "tools": self.tool_schemas,
            "tool_choice": "auto",
        }
        reasoning_effort = self.get_reasoning_effort()
        if reasoning_effort is not None:
            kwargs["reasoning_effort"] = reasoning_effort
        if self.args.disable_thinking:
            extra_body = {}
            if self.is_ollama_endpoint():
                extra_body["think"] = False
            if extra_body:
                kwargs["extra_body"] = extra_body
        return kwargs

    def record_request_payload(self, api: str, kwargs: dict[str, Any]) -> None:
        self.last_request_payload = {
            "api": api,
            "model": self.model,
            "request": make_debug_serializable(kwargs),
        }

    @backoff.on_exception(backoff.expo, RateLimitError, max_tries=5)
    def _call_model(self):
        kwargs = self.request_kwargs()
        self.record_request_payload("chat.completions", kwargs)
        response = self.client.chat.completions.create(**kwargs)
        self.record_token_usage(response)
        return response

    @backoff.on_exception(backoff.expo, RateLimitError, max_tries=5)
    def _call_model_responses(self, **kwargs):
        self.record_request_payload("responses", kwargs)
        response = self.client.responses.create(**kwargs)
        self.record_token_usage(response)
        self.last_response_id = response.id
        return response

    def responses_request_kwargs(self, input: Any, previous_response_id: Optional[str] = None) -> dict[str, Any]:
        kwargs = {
            "model": self.model,
            "instructions": self.system_message,
            "input": input,
            "tools": self.responses_tool_schemas,
        }
        if previous_response_id is not None:
            kwargs["previous_response_id"] = previous_response_id
        reasoning_effort = self.get_reasoning_effort()
        if reasoning_effort is not None:
            kwargs["reasoning"] = {"effort": reasoning_effort}
        return kwargs

    def build_manual_responses_input(self) -> List[dict[str, Any]]:
        items: List[dict[str, Any]] = []
        for message in self.messages:
            if isinstance(message, UserMessage):
                items.append({
                    "type": "message",
                    "role": "user",
                    "content": message.content,
                })
                continue

            if isinstance(message, (AssistantMessage, UnparsedToolCalls, ErrorToolCalls)):
                response = getattr(message, "response", None)
                output_items = getattr(response, "output", None) or []
                for item in output_items:
                    item_dict = item.model_dump() if hasattr(item, "model_dump") else item
                    if not isinstance(item_dict, dict):
                        continue

                    item_type = item_dict.get("type")
                    if item_type == "function_call":
                        items.append({
                            "type": "function_call",
                            "call_id": item_dict["call_id"],
                            "name": item_dict["name"],
                            "arguments": item_dict.get("arguments", "{}"),
                        })
                    elif item_type == "message":
                        content: List[dict[str, str]] = []
                        for part in item_dict.get("content", []) or []:
                            if not isinstance(part, dict):
                                continue
                            if part.get("type") == "output_text" and isinstance(part.get("text"), str):
                                content.append({
                                    "type": "output_text",
                                    "text": part["text"],
                                    "annotations": [],
                                })
                        if content:
                            items.append({
                                "type": "message",
                                "role": "assistant",
                                "content": content,
                            })
                continue

            if isinstance(message, ToolResult):
                items.append({
                    "type": "function_call_output",
                    "call_id": message.id,
                    "output": json.dumps(message.result),
                })

        return items

    def extract_responses_text(self, response: Any) -> str:
        if getattr(response, "output_text", None):
            return response.output_text

        text_parts: List[str] = []
        for item in getattr(response, "output", []) or []:
            item_dict = item.model_dump() if hasattr(item, "model_dump") else item
            text_parts.extend(self.collect_text_fragments(item_dict))
        return "\n".join(part for part in text_parts if part).strip()

    def collect_text_fragments(self, value: Any) -> List[str]:
        if value is None:
            return []
        if isinstance(value, str):
            return [value]
        if isinstance(value, list):
            fragments: List[str] = []
            for item in value:
                fragments.extend(self.collect_text_fragments(item))
            return fragments
        if isinstance(value, dict):
            fragments: List[str] = []
            if "text" in value and isinstance(value["text"], str):
                fragments.append(value["text"])
            if "content" in value:
                fragments.extend(self.collect_text_fragments(value["content"]))
            if "summary" in value:
                fragments.extend(self.collect_text_fragments(value["summary"]))
            return fragments
        return []

    def extract_responses_tool_calls(self, response: Any) -> List[ToolCall]:
        tool_calls = []
        for item in getattr(response, "output", []) or []:
            item_dict = item.model_dump() if hasattr(item, "model_dump") else item
            if not isinstance(item_dict, dict):
                continue
            if item_dict.get("type") != "function_call":
                continue
            tool_calls.append(
                ToolCall.create_unparsed(
                    item_dict["name"],
                    item_dict.get("call_id"),
                    item_dict.get("arguments", "{}"),
                )
            )
        return tool_calls

    def parse_responses_output(self, response: Any) -> Tuple[Optional[str], bool]:
        content = self.extract_responses_text(response) or None
        tool_calls = self.extract_responses_tool_calls(response)
        if tool_calls:
            self.messages.append(UnparsedToolCalls(response, tool_calls, content))
        else:
            self.messages.append(AssistantMessage(content or "", response=response))
        return content, bool(tool_calls)

    def _message(self, content : str, role : str) -> dict[str,str]:
        return {
            "role": role,
            "content": content,
        }

    def _user_message(self, content : str) -> dict[str,str]:
        return self._message(content, "user")

    def _system_message(self, content : str) -> dict[str,str]:
        return self._message(content, "system")

    def send(self, message : str) -> Tuple[Optional[str],bool]:
        if self.uses_responses_api():
            self.messages.append(UserMessage(message))
            previous_response_id = None if self.uses_manual_responses_context() else self.last_response_id
            response_input = self.build_manual_responses_input() if self.uses_manual_responses_context() else message
            response = self._call_model_responses(
                **self.responses_request_kwargs(response_input, previous_response_id=previous_response_id),
            )
            return self.parse_responses_output(response)
        self.messages.append(self._user_message(message))
        completion = self._call_model()
        response = completion.choices[0].message
        self.messages.append(response)
        return response.content, bool(response.tool_calls)

    def run_tools(self) -> Tuple[Optional[str],bool]:
        if self.uses_responses_api():
            tool_calls = self.messages[-1].tool_calls
        else:
            tool_calls = get_tool_calls(self.messages[-1].tool_calls)
        tool_results = []
        for tool_call in tool_calls:
            # Tool lookup
            function_name = tool_call.name
            tool = self.tools.get(function_name)
            if not tool:
                tool_res = tool_call.error(f"Unknown tool {function_name}")
                tool_results.append(make_call_result(tool_res))
                continue

            # Parameter parsing
            try:
                arguments = self.extract_parameters(tool, tool_call)
            except json.JSONDecodeError as e:
                status.debug_message(f"Error decoding arguments for {function_name}: {e}")
                status.debug_message(f"Arguments: {tool_call.function.arguments}")
                tool_res = tool_call.error(f"{type(e).__name__} decoding arguments for {function_name}: {e}")
                tool_results.append(make_call_result(tool_res))
                continue
            except ValueError as e:
                status.debug_message(f"Error extracting parameters for {function_name}: {e}")
                tool_res = tool_call.error(
                    f"{type(e).__name__} extracting parameters for {function_name}: {e}"
                )
                tool_results.append(make_call_result(tool_res))
                continue

            # Tool execution
            status.debug_message(f"Calling {arguments}")
            tool_res_plain = tool.run(arguments)
            status.debug_message(f"Result:")
            for k,v in tool_res_plain.result.items():
                status.debug_message(f"{k}:\n{v}")
            # status.debug_message(f"=> {tool_res_plain.result}", truncate=True)
            try:
                tool_res = make_call_result(tool_res_plain)
            except TypeError as e:
                status.debug_message(f"Error encoding results from {function_name}: {e}")
                tool_res = make_call_result(tool_call.error(
                    f"{type(e).__name__} running {function_name}: {e}"
                ))
            except Exception as e:
                status.debug_message(f"Error running {function_name}: {e}")
                tool_res = make_call_result(tool_call.error(
                    f"{type(e).__name__} running {function_name}: {e}"
                ))
            tool_results.append(tool_res)
        if self.uses_responses_api():
            tool_messages = [
                ToolResult(
                    name=tool_result["name"],
                    id=tool_result["tool_call_id"],
                    result=json.loads(tool_result["content"]),
                )
                for tool_result in tool_results
            ]
            self.messages += tool_messages
            response_input = self.build_manual_responses_input() if self.uses_manual_responses_context() else [
                {
                    "type": "function_call_output",
                    "call_id": tool_result["tool_call_id"],
                    "output": tool_result["content"],
                }
                for tool_result in tool_results
            ]
            response = self._call_model_responses(
                **self.responses_request_kwargs(
                    response_input,
                    previous_response_id=None if self.uses_manual_responses_context() else self.last_response_id,
                ),
            )
            return self.parse_responses_output(response)
        self.messages += tool_results
        completion = self._call_model()
        response = completion.choices[0].message
        self.messages.append(response)
        return response.content, bool(response.tool_calls)

    def extract_parameters(self, tool : Tool, tool_call : ToolCall) -> dict:
        parsed_arguments = json.loads(tool_call.arguments)
        tool_call.parsed_arguments = parsed_arguments
        Formatter.validate_args(tool, tool_call)
        Formatter.convert_args(tool, tool_call)
        return tool_call

    def get_system_message(self):
        self.system_message
