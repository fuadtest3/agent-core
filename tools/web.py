"""
Web Search & Scraping Tool
Fetches web content, performs searches, and scrapes data.
"""

import asyncio
import re
from typing import Dict, List, Optional, Any
from urllib.parse import urlparse, parse_qs, urljoin, quote

import httpx
from bs4 import BeautifulSoup

from config import settings


class WebTool:
    """
    Web operations: search, scrape, fetch URLs.
    Uses httpx for async HTTP and BeautifulSoup for parsing.
    """

    def __init__(self):
        self.name = "web"
        self.description = "Search web, scrape websites, fetch URLs"
        self.capabilities = [
            "web_search",
            "web_scrape",
            "fetch_url",
            "extract_links",
        ]
        self.input_schema = {
            "type": "object",
            "properties": {
                "operation": {
                    "type": "string",
                    "enum": ["search", "scrape", "fetch", "links"],
                    "description": "Web operation to perform",
                },
                "url": {
                    "type": "string",
                    "description": "URL to fetch or scrape",
                },
                "query": {
                    "type": "string",
                    "description": "Search query",
                },
                "max_results": {
                    "type": "integer",
                    "description": "Maximum results to return",
                    "default": 5,
                },
                "extract_text": {
                    "type": "boolean",
                    "description": "Extract main text content",
                    "default": True,
                },
            },
            "required": ["operation"],
        }
        self._client = None

    async def _get_client(self) -> httpx.AsyncClient:
        """Get or create HTTP client."""
        if self._client is None:
            self._client = httpx.AsyncClient(
                timeout=settings.WEB_SEARCH_TIMEOUT,
                follow_redirects=True,
                headers={
                    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                                  "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
                    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                    "Accept-Language": "en-US,en;q=0.5,ar;q=0.3",
                },
            )
        return self._client

    async def execute(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Execute a web operation.
        
        Args:
            input_data: Dict with operation type and parameters
            
        Returns:
            Dict with operation results
        """
        operation = input_data.get("operation", "")

        operations = {
            "search": self._web_search,
            "scrape": self._web_scrape,
            "fetch": self._fetch_url,
            "links": self._extract_links,
        }

        if operation not in operations:
            return {
                "success": False,
                "error": f"Unknown operation '{operation}'. Available: {', '.join(operations.keys())}",
                "output": None,
            }

        try:
            result = await operations[operation](input_data)
            return {
                "success": True,
                "output": result,
                "error": None,
            }
        except Exception as e:
            return {
                "success": False,
                "output": None,
                "error": str(e),
            }

    async def _web_search(self, input_data: Dict) -> Dict:
        """
        Perform a web search using DuckDuckGo (no API key needed).
        Falls back to scraping search results.
        """
        query = input_data.get("query", "")
        max_results = input_data.get("max_results", 5)

        if not query:
            raise ValueError("Search query is required")

        client = await self._get_client()

        try:
            # Try DuckDuckGo HTML search
            url = f"https://html.duckduckgo.com/html/?q={quote(query)}"
            response = await client.get(url)
            response.raise_for_status()

            soup = BeautifulSoup(response.text, "lxml")
            results = []

            # Parse DuckDuckGo results
            for result in soup.select(".result")[:max_results]:
                title_elem = result.select_one(".result__title a")
                snippet_elem = result.select_one(".result__snippet")

                if title_elem:
                    title = title_elem.get_text(strip=True)
                    link = title_elem.get("href", "")
                    # DuckDuckGo redirects through their own URLs
                    if "uddg=" in str(link):
                        parsed = urlparse(str(link))
                        params = parse_qs(parsed.query)
                        link = params.get("uddg", [""])[0]

                    snippet = snippet_elem.get_text(strip=True) if snippet_elem else ""

                    results.append({
                        "title": title,
                        "url": link,
                        "snippet": snippet,
                    })

            return {
                "query": query,
                "results": results,
                "count": len(results),
                "source": "duckduckgo",
            }

        except Exception as e:
            # Fallback: return error with suggestion
            return {
                "query": query,
                "results": [],
                "count": 0,
                "source": "error",
                "error": f"Search failed: {str(e)}",
                "suggestion": "Try using 'fetch' operation with a specific URL instead",
            }

    async def _web_scrape(self, input_data: Dict) -> Dict:
        """
        Scrape content from a URL.
        Extracts main text content, title, and metadata.
        """
        url = input_data.get("url", "")
        extract_text = input_data.get("extract_text", True)

        if not url:
            raise ValueError("URL is required for scraping")

        # Validate URL
        parsed = urlparse(url)
        if not parsed.scheme or not parsed.netloc:
            raise ValueError(f"Invalid URL: {url}")

        client = await self._get_client()
        response = await client.get(url)
        response.raise_for_status()

        soup = BeautifulSoup(response.text, "lxml")

        # Extract title
        title = ""
        if soup.title:
            title = soup.title.get_text(strip=True)

        # Extract meta description
        meta_desc = ""
        meta_tag = soup.find("meta", attrs={"name": "description"})
        if meta_tag:
            meta_desc = meta_tag.get("content", "")

        # Extract main content
        content = ""
        if extract_text:
            # Remove script and style elements
            for script in soup(["script", "style", "nav", "footer", "header"]):
                script.decompose()

            # Get text from main content areas
            for selector in ["article", "main", ".content", "#content", ".post", ".article"]:
                main_content = soup.select_one(selector)
                if main_content:
                    content = main_content.get_text(separator="\n", strip=True)
                    break

            if not content:
                content = soup.get_text(separator="\n", strip=True)

            # Clean up whitespace
            content = re.sub(r'\n\s*\n', '\n\n', content)
            # Limit content length
            if len(content) > 10000:
                content = content[:10000] + "\n\n... [content truncated]"

        return {
            "url": url,
            "title": title,
            "meta_description": meta_desc,
            "content": content,
            "content_length": len(content),
            "status_code": response.status_code,
        }

    async def _fetch_url(self, input_data: Dict) -> Dict:
        """
        Fetch raw content from a URL.
        Returns headers, status, body, and parsed title.
        """
        url = input_data.get("url", "")

        if not url:
            raise ValueError("URL is required")

        client = await self._get_client()
        response = await client.get(url)
        response.raise_for_status()

        content_type = response.headers.get("content-type", "")
        content = response.text

        # Parse title from HTML
        title = ""
        if "text/html" in content_type:
            try:
                soup = BeautifulSoup(content, "lxml")
                if soup.title:
                    title = soup.title.get_text(strip=True)
            except Exception:
                pass

        # Limit content
        if len(content) > 50000:
            content = content[:50000] + "\n\n... [content truncated]"

        return {
            "url": url,
            "title": title,
            "status_code": response.status_code,
            "headers": dict(response.headers),
            "content_type": content_type,
            "content": content,
            "content_length": len(content),
        }

    async def _extract_links(self, input_data: Dict) -> Dict:
        """
        Extract all links from a webpage.
        """
        url = input_data.get("url", "")

        if not url:
            raise ValueError("URL is required")

        client = await self._get_client()
        response = await client.get(url)
        response.raise_for_status()

        soup = BeautifulSoup(response.text, "lxml")
        links = []

        for link in soup.find_all("a", href=True):
            href = link.get("href", "")
            text = link.get_text(strip=True)

            # Skip empty or javascript links
            if not href or href.startswith("javascript:"):
                continue

            # Convert relative URLs to absolute
            if not href.startswith(("http://", "https://")):
                href = urljoin(url, href)

            links.append({
                "url": href,
                "text": text[:100] if text else "",
            })

        # Remove duplicates
        seen = set()
        unique_links = []
        for link in links:
            if link["url"] not in seen:
                seen.add(link["url"])
                unique_links.append(link)

        return {
            "url": url,
            "links": unique_links[:50],  # Limit to 50 links
            "total": len(unique_links),
        }

    async def close(self):
        """Close the HTTP client."""
        if self._client:
            await self._client.aclose()
            self._client = None
