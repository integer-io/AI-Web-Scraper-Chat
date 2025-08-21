import requests
from bs4 import BeautifulSoup
import re
from urllib.parse import urljoin, urlparse
import time
import streamlit as st

class WebScraper:
    def __init__(self):
        self.headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        }
        self.session = requests.Session()
        self.session.headers.update(self.headers)
    
    def scrape_url(self, url, max_chars=5000):
        """Scrape content from a single URL"""
        try:
            response = self.session.get(url, timeout=10)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Remove script and style elements
            for script in soup(["script", "style", "nav", "footer", "header"]):
                script.decompose()
            
            # Extract text content
            text = soup.get_text()
            
            # Clean up text
            lines = (line.strip() for line in text.splitlines())
            chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
            text = ' '.join(chunk for chunk in chunks if chunk)
            
            # Limit text length
            if len(text) > max_chars:
                text = text[:max_chars] + "..."
            
            return {
                'url': url,
                'title': soup.title.string if soup.title else 'No Title',
                'content': text,
                'success': True,
                'error': None
            }
            
        except Exception as e:
            return {
                'url': url,
                'title': None,
                'content': None,
                'success': False,
                'error': str(e)
            }
    
    def search_and_scrape(self, query, num_results=3):
        """Simulate search and scrape results (you can integrate with real search APIs)"""
        # This is a simplified version - you can integrate with Google Custom Search API
        sample_urls = [
            "https://en.wikipedia.org/wiki/" + query.replace(" ", "_"),
            f"https://www.google.com/search?q={query.replace(' ', '+')}"
        ]
        
        results = []
        for url in sample_urls[:num_results]:
            result = self.scrape_url(url)
            if result['success']:
                results.append(result)
            time.sleep(1)  # Be respectful to servers
        
        return results
