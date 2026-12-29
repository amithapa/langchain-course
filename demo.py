import os
import time

from dotenv import load_dotenv
from langsmith import Client, traceable

load_dotenv(override=True)

client = Client()


@traceable(name="LangSmith Connection Test")
def test_trace():
    return {"status": "success"}


result = test_trace()

print("Result:", result)

# Allow background trace processing
time.sleep(3)

# Query LangSmith for the uploaded run
runs = list(
    client.list_runs(
        project_name=os.getenv("LANGSMITH_PROJECT"),
        filter='eq(name, "LangSmith Connection Test")',
        limit=5,
    )
)

print(f"Runs found: {len(runs)}")

for run in runs:
    print(run.id, run.name, run.status)
    print("Run ID:", run.id)
    print("Run Name:", run.name)
    # print("Project:", run.session_name)
    print("Project ID:", run.session_id)
    print("Start Time:", run.start_time)
