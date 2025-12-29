from duckduckgo_search import DDGS
import json

def test_search():
    query = "highest selling video game 2024"
    print(f"Testing query: '{query}'")
    
    print("\n--- TEXT Search ---")
    try:
        results = list(DDGS().text(query, max_results=5))
        for r in results:
            print(f"- {r.get('title')}: {r.get('href')}")
    except Exception as e:
        print(f"Text Error: {e}")

    print("\n--- NEWS Search ---")
    try:
        results = list(DDGS().news(query, max_results=5))
        for r in results:
            print(f"- {r.get('title')}: {r.get('url')}")
    except Exception as e:
        print(f"News Error: {e}")

if __name__ == "__main__":
    test_search()
