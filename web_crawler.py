"""
Web Crawler for RAG using crawl4ai and BeautifulSoup
"""
import asyncio
import aiohttp
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse
from typing import List, Dict, Any, Set, Optional
import re
from pathlib import Path
import json
import hashlib
import config

# Try to import crawl4ai, fall back to basic crawling if not available
try:
    from crawl4ai import AsyncWebCrawler
    from crawl4ai.async_configs import BrowserConfig, CrawlerRunConfig
    HAS_CRAWL4AI = True
except ImportError:
    HAS_CRAWL4AI = False
    print("⚠️ crawl4ai not installed, using basic HTTP crawler")


class WebCrawler:
    """
    Async web crawler for extracting content from websites
    """
    
    def __init__(self):
        self.crawled_urls: Set[str] = set()
        self.content_cache_dir = config.CRAWL_DIR
        
    def _get_cache_path(self, url: str) -> Path:
        """Get cache file path for a URL"""
        url_hash = hashlib.md5(url.encode()).hexdigest()
        return self.content_cache_dir / f"{url_hash}.json"
    
    def _normalize_url(self, url: str) -> str:
        """Normalize URL by removing trailing slashes and fragments"""
        parsed = urlparse(url)
        # Remove fragment and trailing slash
        normalized = f"{parsed.scheme}://{parsed.netloc}{parsed.path.rstrip('/')}"
        if parsed.query:
            normalized += f"?{parsed.query}"
        return normalized
    
    async def _fetch_with_aiohttp(self, url: str, session: aiohttp.ClientSession) -> Optional[str]:
        """Fetch URL content using aiohttp"""
        try:
            async with session.get(url, timeout=aiohttp.ClientTimeout(total=config.CRAWL_TIMEOUT)) as response:
                if response.status == 200:
                    return await response.text()
        except Exception as e:
            print(f"⚠️ Error fetching {url}: {e}")
        return None
    
    def _extract_text_from_html(self, html: str, url: str) -> Dict[str, Any]:
        """Extract clean text from HTML"""
        soup = BeautifulSoup(html, 'html.parser')
        
        # Remove script and style elements
        for element in soup(['script', 'style', 'nav', 'footer', 'header', 'aside', 'form']):
            element.decompose()
        
        # Get title
        title = soup.title.string if soup.title else urlparse(url).path
        
        # Get meta description
        meta_desc = ""
        meta_tag = soup.find('meta', attrs={'name': 'description'})
        if meta_tag:
            meta_desc = meta_tag.get('content', '')
        
        # Get main content
        # Try to find main content area
        main_content = soup.find('main') or soup.find('article') or soup.find('div', class_=re.compile(r'content|main|article', re.I))
        
        if main_content:
            text = main_content.get_text(separator='\n', strip=True)
        else:
            text = soup.get_text(separator='\n', strip=True)
        
        # Clean up text
        lines = [line.strip() for line in text.split('\n') if line.strip()]
        text = '\n'.join(lines)
        
        # Extract links for further crawling
        links = []
        for link in soup.find_all('a', href=True):
            href = link['href']
            absolute_url = urljoin(url, href)
            if self._is_valid_url(absolute_url, url):
                links.append(absolute_url)
        
        return {
            "url": url,
            "title": title,
            "description": meta_desc,
            "text": text,
            "links": links[:50]  # Limit links
        }
    
    def _is_valid_url(self, url: str, base_url: str) -> bool:
        """Check if URL should be crawled"""
        try:
            parsed = urlparse(url)
            base_parsed = urlparse(base_url)
            
            # Must be same domain
            if parsed.netloc != base_parsed.netloc:
                return False
            
            # Must be HTTP/HTTPS
            if parsed.scheme not in ('http', 'https'):
                return False
            
            # Skip common non-content paths
            skip_patterns = [
                r'/login', r'/logout', r'/signin', r'/signup', r'/register',
                r'/cart', r'/checkout', r'/admin', r'/api/', r'/static/',
                r'\.(pdf|doc|docx|xls|xlsx|ppt|pptx|zip|tar|gz|mp3|mp4|avi|mov)$'
            ]
            for pattern in skip_patterns:
                if re.search(pattern, parsed.path, re.I):
                    return False
            
            return True
        except:
            return False
    
    async def crawl_url(self, url: str) -> Optional[Dict[str, Any]]:
        """
        Crawl a single URL and extract content
        """
        url = self._normalize_url(url)
        
        # Check cache
        cache_path = self._get_cache_path(url)
        if cache_path.exists():
            try:
                with open(cache_path, 'r') as f:
                    return json.load(f)
            except:
                pass
        
        if HAS_CRAWL4AI:
            try:
                browser_config = BrowserConfig(verbose=False, headless=True)
                run_config = CrawlerRunConfig(
                    word_count_threshold=0,  # Get all content
                    exclude_external_links=True,
                    remove_overlay_elements=True,
                    delay_before_return_html=2.0,  # Wait for JS to render
                    wait_until="networkidle"  # Wait for network to be idle
                )
                
                async with AsyncWebCrawler(config=browser_config) as crawler:
                    result = await crawler.arun(url=url, config=run_config)
                    
                    if result.success:
                        # Get text content - prefer markdown, fallback to cleaned_html
                        text_content = ""
                        if hasattr(result, 'markdown') and result.markdown and len(result.markdown) > 10:
                            text_content = result.markdown
                        elif hasattr(result, 'cleaned_html') and result.cleaned_html:
                            # Extract text from cleaned HTML
                            soup = BeautifulSoup(result.cleaned_html, 'html.parser')
                            text_content = soup.get_text(separator='\n', strip=True)
                        elif hasattr(result, 'text') and result.text:
                            text_content = result.text
                        
                        # Get links
                        links = []
                        if hasattr(result, 'links') and result.links:
                            if isinstance(result.links, dict):
                                links = list(result.links.get('internal', []))
                            else:
                                links = result.links
                        
                        content = {
                            "url": url,
                            "title": result.title if hasattr(result, 'title') and result.title else url,
                            "text": text_content,
                            "links": links[:50] if links else []
                        }
                        
                        # Cache result
                        with open(cache_path, 'w') as f:
                            json.dump(content, f)
                        
                        return content
            except Exception as e:
                print(f"⚠️ crawl4ai error for {url}, falling back to basic: {e}")
        
        # Fallback to basic HTTP crawling
        async with aiohttp.ClientSession() as session:
            html = await self._fetch_with_aiohttp(url, session)
            if html:
                content = self._extract_text_from_html(html, url)
                
                # Cache result
                with open(cache_path, 'w') as f:
                    json.dump(content, f)
                
                return content
        
        return None
    
    async def crawl_site(
        self,
        start_url: str,
        max_depth: int = config.MAX_CRAWL_DEPTH,
        max_pages: int = config.MAX_PAGES_PER_SITE
    ) -> List[Dict[str, Any]]:
        """
        Crawl a website starting from a URL
        
        Args:
            start_url: Starting URL
            max_depth: Maximum crawl depth
            max_pages: Maximum pages to crawl
            
        Returns:
            List of crawled page contents
        """
        results = []
        to_crawl = [(start_url, 0)]  # (url, depth)
        crawled = set()
        
        while to_crawl and len(results) < max_pages:
            current_batch = []
            next_batch = []
            
            # Get batch of URLs at current depth
            while to_crawl and len(current_batch) < 5:
                url, depth = to_crawl.pop(0)
                if url not in crawled and depth <= max_depth:
                    current_batch.append((url, depth))
                    crawled.add(url)
            
            # Crawl batch concurrently
            tasks = [self.crawl_url(url) for url, _ in current_batch]
            batch_results = await asyncio.gather(*tasks)
            
            for (url, depth), result in zip(current_batch, batch_results):
                if result:
                    results.append(result)
                    print(f"✅ Crawled: {url[:60]}...")
                    
                    # Add discovered links if not at max depth
                    if depth < max_depth:
                        for link in result.get("links", [])[:10]:
                            # Handle if link is a dict (crawl4ai format)
                            if isinstance(link, dict):
                                link_url = link.get('href', link.get('url', ''))
                            else:
                                link_url = str(link) if link else ''
                            
                            if link_url and link_url not in crawled:
                                to_crawl.append((link_url, depth + 1))
        
        print(f"\n📊 Crawled {len(results)} pages from {start_url}")
        return results


# Singleton instance
web_crawler = WebCrawler()


def crawl_website(url: str, max_depth: int = 2, max_pages: int = 20) -> List[Dict[str, Any]]:
    """
    Synchronous wrapper for crawling a website
    """
    import nest_asyncio
    nest_asyncio.apply()
    
    loop = asyncio.get_event_loop()
    return loop.run_until_complete(web_crawler.crawl_site(url, max_depth, max_pages))
