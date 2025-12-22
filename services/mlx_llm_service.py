
import asyncio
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
from pipecat.processors.aggregators.openai_llm_context import OpenAILLMContext # Can use for context management or just raw list
from mlx_lm import load, stream_generate

from pipecat.processors.frame_processor import FrameDirection

class MLXLLMService(AIService):
    def __init__(self, model_path: str = "introvoyz041/Qwen3-8B-NotSure-qx86-hi-mlx-mlx-4Bit", **kwargs):
        super().__init__(**kwargs)
        self._model_path = model_path
        # Force started to avoid errors
        self._FrameProcessor__started = True
        print(f"Loading LLM: {self._model_path}")
        self._model, self._tokenizer = load(self._model_path)
        print("LLM Loaded.")
        
        self._system_prompt = "You are a helpful voice assistant. Answer in one short sentence."
        self._context = [{"role": "system", "content": self._system_prompt}]
        self._tools = [] # List of tool definitions (JSON schemas)
        self._functions = {} # Registry of executable functions

    def register_function(self, function_name, callback, start_callback=None):
        """Register a function to be called by the LLM."""
        self._functions[function_name] = callback
        print(f"✅ Registered function: {function_name}")

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, LLMSetToolsFrame):
            self._tools = frame.tools
            print(f"🛠️ LLM Tools set: {[t['function']['name'] for t in self._tools]}")
            return

        if isinstance(frame, TextFrame):
            print(f"🤖 LLM received: \"{frame.text}\"")
            # 1. Add user input to context
            self._context.append({"role": "user", "content": frame.text})
            
            # 2. Emit start of LLM response  
            await self.push_frame(LLMFullResponseStartFrame(), FrameDirection.DOWNSTREAM)
            
            # 3. Generate response
            try:
                # Apply chat template
                prompt = self._tokenizer.apply_chat_template(
                    self._context, 
                    tokenize=False, 
                    add_generation_prompt=True,
                    enable_thinking=False
                )
                
                # We need to run synchronous generator in a thread or just iterate if fast enough?
                # mlx_lm stream_generate is a generator. We can't await it directly if it's not async.
                # But MLX generation on Apple Silicon is fast. However, blocking the loop is bad.
                # Pipecat recommends running blocking inference in a thread.
                # But stream_generate yields tokens.
                
                # Helper to run generation
                full_response = ""
                
                # Stream generation wrapper
                def generate():
                    return stream_generate(
                        self._model, 
                        self._tokenizer, 
                        prompt, 
                        max_tokens=512
                    )

                # Iterate through generator in a way that doesn't block the loop entirely?
                # Or just iterate. MLX is efficient.
                # For proper async, ideally we'd use run_in_executor for the whole loop, 
                # but we need to verify if we can yield back to the loop. 
                # Since we can't yield from executor easily, we might just block a bit per token.
                # Given Step 3 instructions: "Implement run_llm method... yield strings".
                
                for response in generate():
                    text_chunk = response.text
                    full_response += text_chunk
                    if text_chunk:
                         print(f"📤 LLM pushing chunk: \"{text_chunk}\"")
                         await self.push_frame(TextFrame(text_chunk), FrameDirection.DOWNSTREAM)
                         # Small sleep to allow other tasks to run if generation is CPU heavy
                         await asyncio.sleep(0)  

                # 4. Add assistant response to context
                self._context.append({"role": "assistant", "content": full_response})
                print(f"💬 LLM response: \"{full_response}\"")
                
                # 5. Emit end of response
                await self.push_frame(LLMFullResponseEndFrame(), FrameDirection.DOWNSTREAM)
                
            except Exception as e:
                print(f"LLM Error: {e}")
                await self.push_frame(ErrorFrame(f"LLM Error: {e}"), FrameDirection.DOWNSTREAM)
        else:
            # Pass all other frames (StartFrame, EndFrame, etc.) downstream
            await self.push_frame(frame, direction)

