import asyncio
import unittest
import sys

# Add path to find services/bot
sys.path.append(".")

from bot import clipboard_tool

class TestClipboardTool(unittest.IsolatedAsyncioTestCase):
    async def test_clipboard_copy_read(self):
        print("\n--- Testing Clipboard Tool ---")
        
        test_content = "Antigravity Test Content 123"
        
        # 1. Copy
        print(f"Copying: {test_content}")
        result = await clipboard_tool("clip", "call_1", {"action": "copy", "content": test_content}, None, None)
        self.assertEqual(result, "Copied to clipboard.")
        
        # 2. Read
        print("Reading...")
        result = await clipboard_tool("clip", "call_2", {"action": "read"}, None, None)
        self.assertIn(test_content, result)
        print(f"Read result: {result}")

if __name__ == "__main__":
    unittest.main()
