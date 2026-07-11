from pathlib import Path
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ibmq_experiment import load_dotenv_from_project
from opkv.http_client import build_http_client_from_environment

load_dotenv_from_project(Path(__file__).resolve().parent.parent)
client = build_http_client_from_environment()
for service in client.list_services():
    print(
        f"{service.get('alias','?'):42} | type={service.get('type','?'):22} | "
        f"name={service.get('name','?')} | tasks={service.get('task_class_names_list')}"
    )
