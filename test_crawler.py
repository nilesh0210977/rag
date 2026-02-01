"""Test script for web crawler"""
import asyncio
from crawl4ai import AsyncWebCrawler
from crawl4ai.async_configs import BrowserConfig, CrawlerRunConfig

async def test_crawl():
    print('Testing crawl4ai with wait...')
    browser_config = BrowserConfig(verbose=True, headless=True)
    run_config = CrawlerRunConfig(
        word_count_threshold=0,
        exclude_external_links=True,
        delay_before_return_html=3.0,
        wait_until="networkidle"  # Wait for network to be idle
    )
    
    async with AsyncWebCrawler(config=browser_config) as crawler:
        result = await crawler.arun(url='https://docs.searchunify.com', config=run_config)
        print(f'Success: {result.success}')
        if result.success:
            html = result.html if hasattr(result, 'html') else ''
            print(f'HTML length: {len(html)}')
            
            md = result.markdown if hasattr(result, 'markdown') else ''
            print(f'Markdown length: {len(md)}')
            
            cleaned = result.cleaned_html if hasattr(result, 'cleaned_html') else ''
            print(f'Cleaned HTML length: {len(cleaned)}')
            
            if md and len(md) > 10:
                print(f'\nMarkdown preview:\n{md[:1000]}...')
            elif html:
                print(f'\nHTML preview:\n{html[:1000]}...')

if __name__ == "__main__":
    asyncio.run(test_crawl())
