import json
from pathlib import Path

lines = Path("data/processed/amc_tagged.jsonl").read_text(encoding="utf-8").splitlines()
print(str(len(lines)) + " tagged records\n")
for i, line in enumerate(lines, 1):
    p = json.loads(line)
    print("=" * 70)
    print("#" + str(i) + "  topic=" + str(p["topic"]) + "  difficulty=" + str(p["difficulty"]))
    print("subtopic : " + str(p["subtopic"]))
    print("concepts : " + str(p["concepts"]))
    print("problem  : " + p["problem"])
    print()
