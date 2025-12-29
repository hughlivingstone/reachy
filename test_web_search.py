import asyncio
import unittest
import sys

# Add path to find services/bot
sys.path.append(".")

# Import the function to test
from bot import get_web_search

class TestWebSearch(unittest.IsolatedAsyncioTestCase):
    async def test_get_web_search_basic(self):
        print("\n--- Testing Web Search Tool ---")
        # Mock args
        args = {"query": "current python version"}
        
        # Call function
        # We pass None for services/context as they aren't used in the search function currently
        result = await get_web_search("get_web_search", "call_1", args, None, None)
        
        print(f"Search Result:\n{result}")
        
        # Verify structure
        self.assertIsInstance(result, str)
        if "Error" not in result:
            # Check for either [NEWS] or [WEB] tag
            is_valid = "[NEWS]" in result or "[WEB]" in result
            self.assertTrue(is_valid, f"Result did not contain [NEWS] or [WEB]: {result}")
            self.assertIn("Snippet:", result)
        else:
            self.fail(f"Search failed with error: {result}")

if __name__ == "__main__":
    unittest.main()
