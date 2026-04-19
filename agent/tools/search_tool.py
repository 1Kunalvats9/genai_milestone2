import os
import time
from langchain_tavily import TavilySearch


def web_search(query: str, max_results: int = 5) -> list[dict]:
    try:
        tool = TavilySearch(max_results=max_results, topic="general")
        raw = tool.invoke({"query": query})
        
        results = []
        for r in raw:
            results.append({
                "title": r.get("title", ""),
                "url": r.get("url", ""),
                "snippet": r.get("content", ""),
            })
        return results
    except Exception as e:
        print(f"Search failed for '{query}': {e}")
        time.sleep(2)
        try:
            tool = TavilySearch(max_results=max_results, topic="general")
            raw = tool.invoke({"query": query})
            return [{"title": r.get("title", ""), "url": r.get("url", ""), "snippet": r.get("content", "")} for r in raw]
        except Exception:
            return []
