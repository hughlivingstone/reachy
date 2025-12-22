import asyncio
import unittest
from unittest.mock import MagicMock, patch
import json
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

class TestMLXLLMServiceInterleaved(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        # Mock MLX load
        with patch("services.mlx_llm_service.load") as mock_load:
            self.mock_model = MagicMock()
            self.mock_tokenizer = MagicMock()
            mock_load.return_value = (self.mock_model, self.mock_tokenizer)
            self.service = MLXLLMService(model_path="mock-model")
            # Clear default start frame
            self.service.push_frame = MagicMock(side_effect=self.service.push_frame)

    @patch("services.mlx_llm_service.stream_generate")
    async def test_interleaved_parsing(self, mock_stream_generate):
        # Simulate interleaved tokens: Text, Tool Start, JSON, Tool End, More Text
        chunks = [
            MagicMock(text="I'll dance "),
            MagicMock(text="for you. "),
            MagicMock(text="<tool_call>"),
            MagicMock(text='{"name": "dance", '),
            MagicMock(text='"arguments": {}}'),
            MagicMock(text="</tool_call>"),
            MagicMock(text=" Here I go!")
        ]
        mock_stream_generate.return_value = chunks
        
        self.service._tools = [{"name": "dance"}]
        
        pushed_frames = []
        async def mock_push(frame, direction=FrameDirection.DOWNSTREAM):
            pushed_frames.append(frame)
        self.service.push_frame = mock_push
        
        await self.service.process_frame(TextFrame("Can you dance while talking?"), FrameDirection.DOWNSTREAM)
        
        # Verify sequence of frames
        # 1. Start Frame
        # 2. Text: "I'll dance for you. "
        # 3. Tool Call: dance
        # 4. Text: " Here I go!"
        # 5. End Frame
        
        text_frames = "".join([f.text for f in pushed_frames if isinstance(f, TextFrame)])
        self.assertIn("I'll dance for you. ", text_frames)
        self.assertIn(" Here I go!", text_frames)
        
        tool_call_frames = [f for f in pushed_frames if isinstance(f, FunctionCallsStartedFrame)]
        # Pipecat broadcasts FunctionCallsStartedFrame both upstream and downstream
        self.assertEqual(len(tool_call_frames), 2)
        self.assertEqual(tool_call_frames[0].function_calls[0].function_name, "dance")

    @patch("services.mlx_llm_service.stream_generate")
    async def test_partial_tag_handling(self, mock_stream_generate):
        # Simulate tokens splitting the tag
        chunks = [
            MagicMock(text="Wait for it... <too"),
            MagicMock(text="l_call>"),
            MagicMock(text='{"name": "test"}'),
            MagicMock(text="</tool_call>")
        ]
        mock_stream_generate.return_value = chunks
        self.service._tools = [{"name": "test"}]
        
        pushed_frames = []
        async def mock_push(frame, direction=FrameDirection.DOWNSTREAM):
            pushed_frames.append(frame)
        self.service.push_frame = mock_push
        
        await self.service.process_frame(TextFrame("test"), FrameDirection.DOWNSTREAM)
        
        text_frames = "".join([f.text for f in pushed_frames if isinstance(f, TextFrame)])
        self.assertIn("Wait for it... ", text_frames)
        
        tool_call_frames = [f for f in pushed_frames if isinstance(f, FunctionCallsStartedFrame)]
        self.assertEqual(len(tool_call_frames), 2)

if __name__ == "__main__":
    unittest.main()
