import asyncio
import unittest
from unittest.mock import MagicMock, patch
from pipecat.frames.frames import (
    TextFrame, 
    LLMSetToolsFrame, 
    FunctionCallResultFrame,
    LLMFullResponseStartFrame,
    LLMFullResponseEndFrame,
    FunctionCallFromLLM,
    FunctionCallsStartedFrame
)
from services.mlx_llm_service import MLXLLMService
from pipecat.processors.frame_processor import FrameDirection

class TestMLXLLMService(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        # Mock MLX load
        with patch("services.mlx_llm_service.load") as mock_load:
            self.mock_model = MagicMock()
            self.mock_tokenizer = MagicMock()
            mock_load.return_value = (self.mock_model, self.mock_tokenizer)
            self.service = MLXLLMService(model_path="mock-model")
            # Clear default start frame
            self.service.push_frame = MagicMock(side_effect=self.service.push_frame)

    async def test_set_tools(self):
        tools = [{"name": "get_weather", "description": "Get weather"}]
        frame = LLMSetToolsFrame(tools=tools)
        await self.service.process_frame(frame, FrameDirection.DOWNSTREAM)
        self.assertEqual(self.service._tools, tools)

    @patch("services.mlx_llm_service.stream_generate")
    async def test_tool_call_parsing(self, mock_stream_generate):
        # Simulate model outputting a tool call
        mock_response = MagicMock()
        mock_response.text = '<tool_call>{"name": "get_weather", "arguments": {"location": "London"}}</tool_call>'
        mock_stream_generate.return_value = [mock_response]
        
        self.service._tools = [{"name": "get_weather"}]
        
        # Capture pushed frames
        pushed_frames = []
        async def mock_push(frame, direction=FrameDirection.DOWNSTREAM):
            pushed_frames.append(frame)
        self.service.push_frame = mock_push
        
        # Process a text frame to trigger generation
        await self.service.process_frame(TextFrame("What is the weather in London?"), FrameDirection.DOWNSTREAM)
        
        # Verify that FunctionCallsStartedFrame was pushed
        has_started = any(isinstance(f, FunctionCallsStartedFrame) for f in pushed_frames)
        self.assertTrue(has_started)
        
        # Verify tool call details
        tool_call_frame = next(f for f in pushed_frames if isinstance(f, FunctionCallsStartedFrame))
        self.assertEqual(tool_call_frame.function_calls[0].function_name, "get_weather")
        self.assertEqual(tool_call_frame.function_calls[0].arguments, {"location": "London"})

    @patch("services.mlx_llm_service.stream_generate")
    async def test_tool_result_handling(self, mock_stream_generate):
        # Mock generation after tool result
        mock_response = MagicMock()
        mock_response.text = "The weather in London is sunny."
        mock_stream_generate.return_value = [mock_response]
        
        # Capture pushed frames
        pushed_frames = []
        async def mock_push(frame, direction=FrameDirection.DOWNSTREAM):
            pushed_frames.append(frame)
        self.service.push_frame = mock_push
        
        # Simulate receiving tool result
        result_frame = FunctionCallResultFrame(
            function_name="get_weather",
            tool_call_id="call_123",
            arguments={"location": "London"},
            result="Sunny, 20°C"
        )
        
        await self.service.process_frame(result_frame, FrameDirection.DOWNSTREAM)
        
        # Verify context was updated
        self.assertEqual(self.service._context[-2]["role"], "tool")
        self.assertEqual(self.service._context[-2]["content"], "Sunny, 20°C")
        
        # Verify text response was pushed
        has_text = any(isinstance(f, TextFrame) and f.text == "The weather in London is sunny." for f in pushed_frames)
        self.assertTrue(has_text)

if __name__ == "__main__":
    unittest.main()
