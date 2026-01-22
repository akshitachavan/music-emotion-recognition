"""
Quick demonstration of the MER pipeline status.
"""
import subprocess
import sys

print("="*70)
print("Running Music Emotion Recognition Pipeline...")
print("="*70)
print()

result = subprocess.run(
    [sys.executable, "main.py"],
    capture_output=True,
    text=True,
    encoding='utf-8'
)

print(result.stdout)
if result.stderr:
    print("STDERR:", result.stderr)

print()
print("="*70)
print(f"Exit Code: {result.returncode}")
print("="*70)
