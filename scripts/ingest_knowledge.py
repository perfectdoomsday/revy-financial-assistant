
from revy.config import PROJECT_ROOT
from revy.knowledge_base import ingest_directory

if __name__ == "__main__":
    count = ingest_directory(PROJECT_ROOT / "knowledge_base")
    print(f"Indexed {count} chunks from {PROJECT_ROOT / 'knowledge_base'}")
