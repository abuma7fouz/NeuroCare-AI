import sys
import traceback
import runpy

try:
    print("Starting wrapper...")
    runpy.run_path('automation/cli.py', run_name='__main__')
except Exception as e:
    print("Caught exception:")
    traceback.print_exc()
