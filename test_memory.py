import asyncio
import unittest
import sys
import os

# Add path to find services/bot
sys.path.append(".")

from bot import memory_tool

class TestMemoryTool(unittest.IsolatedAsyncioTestCase):
    async def test_memory_functionality(self):
        print("\n--- Testing Memory Tool ---")
        
        # Clean up
        if os.path.exists("memories.txt"):
            os.remove("memories.txt")
            
        # 1. Read empty
        print("Reading empty...")
        result = await memory_tool("mem", "call_1", {"action": "read"}, None, None)
        self.assertEqual(result, "No memories found.")
        
        # 2. Save
        print("Saving memory...")
        result = await memory_tool("mem", "call_2", {"action": "save", "content": "The answer is 42."}, None, None)
        self.assertEqual(result, "Memory saved.")
        
        # 3. Read back
        print("Reading back...")
        result = await memory_tool("mem", "call_3", {"action": "read"}, None, None)
        self.assertIn("The answer is 42.", result)
        
        # Clean up
        if os.path.exists("memories.txt"):
            os.remove("memories.txt")
            
        print("Test complete.")

if __name__ == "__main__":
    unittest.main()
