import asyncio
import unittest
import sys

# Add path to find services/bot
sys.path.append(".")

from bot import timer_tool

class TestTimerTool(unittest.IsolatedAsyncioTestCase):
    async def test_timer_tool(self):
        print("\n--- Testing Timer Tool ---")
        
        # Set timer for 2 seconds
        print("Setting timer for 2 seconds...")
        result = await timer_tool("timer", "call_1", {"seconds": 2, "message": "Test timer finished"}, None, None)
        print(f"Result: {result}")
        
        self.assertIn("Timer set for 2 seconds", result)
        
        # Wait for timer to fire (visually/audibly)
        print("Waiting for 3 seconds to allow timer to fire...")
        await asyncio.sleep(3)
        print("Test complete.")

if __name__ == "__main__":
    unittest.main()
