#!/usr/bin/env python3
"""
Book API wrapper for searching external book databases.
Uses Open Library API as primary source (no API key needed).
"""

import requests
from typing import List, Dict, Optional
from functools import lru_cache
import time

class BookAPIClient:
    """Client for fetching book data from external APIs."""

    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update({'User-Agent': 'BookMatch/1.0'})
        self.cache = {}

    @lru_cache(maxsize=1000)
    def search_books(self, query: str, limit: int = 10) -> List[Dict]:
        """
        Search for books using Open Library API.

        Args:
            query: Search query (title, author, etc.)
            limit: Maximum number of results

        Returns:
            List of book dictionaries
        """
        if not query or len(query) < 2:
            return []

        try:
            url = "https://openlibrary.org/search.json"
            params = {
                'q': query,
                'limit': limit,
                'fields': 'key,title,author_name,first_publish_year,isbn,cover_i,ratings_average,ratings_count'
            }

            response = self.session.get(url, params=params, timeout=5)
            response.raise_for_status()

            data = response.json()
            books = []

            for doc in data.get('docs', []):
                book = {
                    'title': doc.get('title', 'Unknown'),
                    'authors': ', '.join(doc.get('author_name', ['Unknown'])),
                    'year': doc.get('first_publish_year'),
                    'isbn': doc.get('isbn', [None])[0] if doc.get('isbn') else None,
                    'cover_url': self._get_cover_url(doc.get('cover_i')),
                    'rating': doc.get('ratings_average'),
                    'ratings_count': doc.get('ratings_count'),
                    'openlibrary_key': doc.get('key')
                }
                books.append(book)

            return books

        except requests.RequestException as e:
            print(f"Error searching books: {e}")
            return []

    def get_book_details(self, openlibrary_key: str) -> Optional[Dict]:
        """
        Get detailed information about a book.

        Args:
            openlibrary_key: Open Library work key (e.g., "/works/OL27482W")

        Returns:
            Book details dict or None
        """
        try:
            url = f"https://openlibrary.org{openlibrary_key}.json"
            response = self.session.get(url, timeout=5)
            response.raise_for_status()

            data = response.json()

            # Extract description
            description = data.get('description', '')
            if isinstance(description, dict):
                description = description.get('value', '')

            # Extract cover IDs
            covers = data.get('covers', [])
            cover_url = self._get_cover_url(covers[0]) if covers else None

            book = {
                'title': data.get('title', 'Unknown'),
                'description': description,
                'subjects': data.get('subjects', []),
                'cover_url': cover_url,
                'first_publish_date': data.get('first_publish_date')
            }

            return book

        except requests.RequestException as e:
            print(f"Error fetching book details: {e}")
            return None

    @staticmethod
    def _get_cover_url(cover_id: Optional[int], size: str = 'M') -> Optional[str]:
        """
        Generate Open Library cover URL.

        Args:
            cover_id: Cover ID from Open Library
            size: S (small), M (medium), L (large)

        Returns:
            Cover image URL or None
        """
        if cover_id:
            return f"https://covers.openlibrary.org/b/id/{cover_id}-{size}.jpg"
        return None

    def get_amazon_link(self, title: str, author: str, isbn: Optional[str] = None,
                       affiliate_tag: Optional[str] = None) -> str:
        """
        Generate Amazon search/product link.

        Args:
            title: Book title
            author: Author name
            isbn: ISBN if available
            affiliate_tag: Amazon affiliate tag

        Returns:
            Amazon URL
        """
        if isbn:
            # Direct product link
            url = f"https://www.amazon.com/dp/{isbn}"
        else:
            # Search link
            query = f"{title} {author}".replace(' ', '+')
            url = f"https://www.amazon.com/s?k={query}"

        if affiliate_tag:
            url += f"?tag={affiliate_tag}"

        return url

    def get_google_books_link(self, title: str, author: str) -> str:
        """Generate Google Books search link."""
        query = f"{title} {author}".replace(' ', '+')
        return f"https://www.google.com/search?tbm=bks&q={query}"

    def get_worldcat_link(self, title: str, author: str) -> str:
        """Generate WorldCat library search link."""
        query = f"{title} {author}".replace(' ', '+')
        return f"https://www.worldcat.org/search?q={query}"

    def get_thriftbooks_link(self, title: str, author: str) -> str:
        """Generate ThriftBooks search link."""
        query = f"{title} {author}".replace(' ', '-').lower()
        return f"https://www.thriftbooks.com/browse/?b.search={query}"

    def get_abebooks_link(self, title: str, author: str) -> str:
        """Generate AbeBooks search link."""
        query = f"{title} {author}".replace(' ', '+')
        return f"https://www.abebooks.com/servlet/SearchResults?kn={query}"

    def get_fulfillment_links(self, title: str, author: str, isbn: Optional[str] = None,
                             affiliate_tag: Optional[str] = None) -> Dict[str, str]:
        """
        Get all fulfillment links for a book.

        Args:
            title: Book title
            author: Author name
            isbn: ISBN if available
            affiliate_tag: Amazon affiliate tag

        Returns:
            Dict of link types to URLs
        """
        return {
            'amazon': self.get_amazon_link(title, author, isbn, affiliate_tag),
            'google_books': self.get_google_books_link(title, author),
            'worldcat': self.get_worldcat_link(title, author),
            'thriftbooks': self.get_thriftbooks_link(title, author),
            'abebooks': self.get_abebooks_link(title, author)
        }


# Global client instance
_api_client = None

def get_api_client() -> BookAPIClient:
    """Get or create API client instance."""
    global _api_client
    if _api_client is None:
        _api_client = BookAPIClient()
    return _api_client
