
import asyncio
import re
import json
from typing import AsyncGenerator, List, Optional

from pipecat.frames.frames import (
    Frame, 
    TextFrame, 
    LLMFullResponseStartFrame, 
    LLMFullResponseEndFrame, 
    ErrorFrame,
    StartFrame,
    EndFrame,
    LLMSetToolsFrame
)
from pipecat.services.ai_service import AIService
from pipecat.processors.aggregators.openai_llm_context import OpenAILLMContext 
import asyncio
import re
import json
from typing import AsyncGenerator, List, Optional

from pipecat.frames.frames import (
    Frame, 
    TextFrame, 
    LLMFullResponseStartFrame, 
    LLMFullResponseEndFrame, 
    ErrorFrame,
    StartFrame,
    EndFrame,
    LLMSetToolsFrame
)
from pipecat.services.ai_service import AIService
from pipecat.processors.aggregators.openai_llm_context import OpenAILLMContext 
from mlx_lm import load, stream_generate
from pipecat.processors.frame_processor import FrameDirection
from loguru import logger

class MLXLLMService(AIService):
    def __init__(self, model_path: str = "mlx-community/Llama-3.2-3B-Instruct-4bit", **kwargs):
        super().__init__(**kwargs)
        self._model_path = model_path
        self._FrameProcessor__started = True
        logger.info(f"Loading LLM: {self._model_path}")
        self._model, self._tokenizer = load(self._model_path)
        logger.info("LLM Loaded.")
        
        self._base_system_prompt = (
            "You are a helpful voice assistant. Answer in one short sentence. "
            "Do NOT use markdown formatting like bold (**text**) or italics (*text*). "
            "Speak purely in natural text that is easy to read aloud."
        )
        self._system_prompt = self._base_system_prompt
        self._context = [{"role": "system", "content": self._system_prompt}]
        self._tools = [] 
        self._functions = {} 

    def register_function(self, function_name, callback, start_callback=None):
        """Register a function to be called by the LLM."""
        self._functions[function_name] = callback
        logger.info(f"✅ Registered function: {function_name}")

    def _update_system_prompt_with_tools(self):
        """Inject tool definitions into the system prompt."""
        if not self._tools:
            self._system_prompt = self._base_system_prompt
            return

        tools_json = json.dumps([t['function'] for t in self._tools], indent=2)
        instruction = (
            f"\nYou have access to the following tools:\n{tools_json}\n"
            "If a tool helps answer the query (e.g. weather), you MUST call it immediately using: [TOOL: function_name(arguments_dict_json)]\n"
            "Example: [TOOL: get_weather({\"location\": " + '"London"})]\n'
            "Do NOT explain or suggest the tool. Just call it.\n"
            "If the request is general chat/jokes, answer directly WITHOUT a tool."
        )
        self._system_prompt = self._base_system_prompt + instruction
        # Update the system message in context
        if self._context and self._context[0]["role"] == "system":
            self._context[0]["content"] = self._system_prompt

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, LLMSetToolsFrame):
            self._tools = frame.tools
            logger.info(f"🛠️ LLM Tools set: {[t['function']['name'] for t in self._tools]}")
            self._update_system_prompt_with_tools()
            return

        if isinstance(frame, TextFrame):
            logger.info(f"🤖 LLM received: \"{frame.text}\"")
            self._context.append({"role": "user", "content": frame.text})
            
            await self.push_frame(LLMFullResponseStartFrame(), FrameDirection.DOWNSTREAM)
            
            try:
                # Loop to handle potential multiple tool calls (or just one for now)
                max_turns = 3
                for turn in range(max_turns):
                    prompt = self._tokenizer.apply_chat_template(
                        self._context, 
                        tokenize=False, 
                        add_generation_prompt=True,
                        enable_thinking=False
                    )
                    
                    full_response = ""
                    
                    def generate():
                        return stream_generate(
                            self._model, 
                            self._tokenizer, 
                            prompt, 
                            max_tokens=512
                        )
                    
                    tool_call_found = False
                    
                    # Generation Loop
                    tool_call_buffer = ""
                    
                    # Profile LLM
                    from services.metrics_service import MetricsService
                    metrics = MetricsService.get_instance()
                    metrics.log_metric("llm_start")
                    first_token_recvd = False
                    
                    for response in generate():
                        if not first_token_recvd:
                            metrics.log_metric("llm_first_token")
                            first_token_recvd = True
                            
                        text_chunk = response.text
                        full_response += text_chunk
                        tool_call_buffer += text_chunk
                        
                        # Debug
                        # logger.debug(f"Chunk: {text_chunk}, Buffer: {tool_call_buffer}")

                        # Heuristic: If buffer contains '[', it might be a tool call.
                        # We hold emission until we are sure.
                        if "[" in tool_call_buffer:
                            # Check for complete tool call
                            match = re.search(r"\[TOOL:\s*(\w+)\((.*?)\)\]", tool_call_buffer, re.DOTALL)
                            if match:
                                # Found valid tool call!
                                # Emit any text before it
                                pre_text = tool_call_buffer[:match.start()]
                                if pre_text:
                                    logger.info(f"📤 LLM pushing pre-tool text: \"{pre_text}\"")
                                    await self.push_frame(TextFrame(pre_text), FrameDirection.DOWNSTREAM)
                                
                                # Break loop to execute tool (suppressing the tool call text from output)
                                logger.info(f"🛑 Suppressed tool call text: {match.group(0)}")
                                break
                            
                            # If we implement partial flushing:
                            # If "]" is present but NO tool call matched, it's just brackets in text.
                            # Verify if it *could* still be a tool call (e.g. nested brackets? unlikely).
                            if "]" in tool_call_buffer and "[TOOL:" not in tool_call_buffer:
                                await self.push_frame(TextFrame(tool_call_buffer), FrameDirection.DOWNSTREAM)
                                tool_call_buffer = ""
                            
                            # Safety: If buffer grows huge without detecting tool, flush it.
                            if len(tool_call_buffer) > 200:
                                await self.push_frame(TextFrame(tool_call_buffer), FrameDirection.DOWNSTREAM)
                                tool_call_buffer = ""
                                
                        else:
                            # No brackets, safe to emit
                            # logger.info(f"📤 LLM pushing chunk: \"{tool_call_buffer}\"")
                            await self.push_frame(TextFrame(tool_call_buffer), FrameDirection.DOWNSTREAM)
                            tool_call_buffer = ""
                            
                        await asyncio.sleep(0)
                        
                    metrics.log_metric("llm_end")
                            
                    # Post-generation check for tool call
                    # Pattern: [TOOL: name({json_args})]
                    # We look for the LAST occurrence
                    match = re.search(r"\[TOOL:\s*(\w+)\((.*?)\)\]", full_response, re.DOTALL)
                    
                    if match:
                        func_name = match.group(1)
                        args_str = match.group(2)
                        logger.info(f"🔎 Detected Tool Call: {func_name} with args {args_str}")
                        
                        if func_name in self._functions:
                            try:
                                args = json.loads(args_str)
                                # Execute Tool
                                # Pass minimal context as existing handlers might expect
                                tool_result = await self._functions[func_name](
                                    func_name, 
                                    "call_id", 
                                    args, 
                                    self, 
                                    None
                                )
                                logger.info(f"🔬 Tool Result: {tool_result}")
                                
                                # Add interaction to context
                                self._context.append({"role": "assistant", "content": full_response})
                                self._context.append({"role": "user", "content": f"Tool Output: {tool_result}"})
                                
                                # Loop back to generate response to the tool output
                                tool_call_found = True
                                continue 
                                
                            except Exception as e:
                                logger.error(f"❌ Tool Execution Error: {e}")
                                # continue generation or stop?
                        else:
                            logger.warning(f"⚠️ Unknown tool: {func_name}")

                    # If no tool call found, we are done
                    if not tool_call_found:
                        self._context.append({"role": "assistant", "content": full_response})
                        logger.info(f"💬 LLM response: \"{full_response}\"")
                        break
                
                await self.push_frame(LLMFullResponseEndFrame(), FrameDirection.DOWNSTREAM)
                
            except Exception as e:
                logger.error(f"LLM Error: {e}")
                await self.push_frame(ErrorFrame(f"LLM Error: {e}"), FrameDirection.DOWNSTREAM)
        else:
            await self.push_frame(frame, direction)

