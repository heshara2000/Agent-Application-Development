"""Create the Pinecone document index used by this prototype."""

import os

from dotenv import load_dotenv
from pinecone import Pinecone, SchemaBuilder

load_dotenv()


def main() -> None:
    api_key = os.getenv("PINECONE_API_KEY")
    name = os.getenv("PINECONE_INDEX_NAME", "enterprise-knowledge")
    cloud = os.getenv("PINECONE_CLOUD", "aws")
    region = os.getenv("PINECONE_REGION", "us-east-1")
    if not api_key:
        raise SystemExit("Set PINECONE_API_KEY before creating the index.")

    client = Pinecone(api_key=api_key)
    existing = client.list_indexes().names()
    if name in existing:
        print(f"Index '{name}' already exists; leaving it unchanged.")
        return
    schema = (
        SchemaBuilder()
        .add_string_field(name="title", full_text_search=True)
        .add_string_field(
            name="chunk_text",
            full_text_search=True,
            embed={
                "model": "llama-text-embed-v2",
                "dimension": 1024,
                "metric": "cosine",
                "write_parameters": {"input_type": "passage", "truncate": "END"},
                "read_parameters": {"input_type": "query", "truncate": "END"},
            },
        )
        .build()
    )
    client.indexes.create(
        name=name,
        deployment={"deployment_type": "managed", "cloud": cloud, "region": region},
        schema=schema,
    )
    print(f"Created document index '{name}'. Wait until it is ready, then run python -m src.ingest.")


if __name__ == "__main__":
    main()



# from pinecone import Pinecone

# pc = Pinecone(api_key="********-****-****-****-************")
# index = pc.Index("quickstart")
