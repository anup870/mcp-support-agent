import os

# the fake OpenAI server in test_openai_path.py runs on localhost; never send that through a proxy
os.environ["NO_PROXY"] = ",".join(filter(None, [os.environ.get("NO_PROXY"), "127.0.0.1", "localhost"]))
os.environ["no_proxy"] = os.environ["NO_PROXY"]
