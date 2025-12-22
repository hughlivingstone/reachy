import pipecat.transports.daily
import inspect

print("Contents of pipecat.transports.daily:")
for name, obj in inspect.getmembers(pipecat.transports.daily):
    print(name)

try:
    from pipecat.transports.daily import DailyParams
    print("\nSuccessfully imported DailyParams from pipecat.transports.daily")
except ImportError:
    print("\nFailed to import DailyParams from pipecat.transports.daily")

# Check if it's in a submodule
import pkgutil
print("\nSubmodules:")
for loader, module_name, is_pkg in pkgutil.walk_packages(pipecat.transports.daily.__path__):
    print(module_name)
