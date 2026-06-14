import sys
from medagent.app import demo

def main():
    if len(sys.argv) > 1 and sys.argv[1] == "start":
        demo.launch()
    else:
        print("Usage: medagent start")