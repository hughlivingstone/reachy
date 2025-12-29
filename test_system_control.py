import asyncio
import unittest
import sys

# Add path to find services/bot
sys.path.append(".")

from bot import system_control

class TestSystemControl(unittest.IsolatedAsyncioTestCase):
    async def test_volume_control(self):
        print("\n--- Testing System Control Tool ---")
        
        # 1. Set Volume to 25%
        print("Setting volume to 25%...")
        result = await system_control("ctrl", "call_1", {"action": "set_volume", "value": "25"}, None, None)
        print(f"Result: {result}")
        self.assertIn("Volume set to 25%", result)
        
        # 2. Mute
        print("Muting...")
        result = await system_control("ctrl", "call_2", {"action": "mute", "value": "true"}, None, None)
        print(f"Result: {result}")
        self.assertIn("System muted: True", result)
        
        # 3. Unmute
        print("Unmuting...")
        result = await system_control("ctrl", "call_3", {"action": "mute", "value": "false"}, None, None)
        print(f"Result: {result}")
        self.assertIn("System muted: False", result)

    async def test_invalid_input(self):
        result = await system_control("ctrl", "call_9", {"action": "invalid", "value": "0"}, None, None)
        self.assertIn("Unknown action", result)

if __name__ == "__main__":
    unittest.main()
