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

    def get_enhanced_metadata(self, title: str, author: str) -> Dict:
        """
        Get enhanced metadata for a book from Open Library.

        Args:
            title: Book title
            author: Author name

        Returns:
            Dict with enhanced metadata including description, genres, etc.
        """
        try:
            # Search for the book
            results = self.search_books(f"{title} {author}", limit=1)

            if not results:
                return self._default_metadata()

            book = results[0]
            openlibrary_key = book.get('openlibrary_key')

            # Get detailed information if we have a key
            if openlibrary_key:
                details = self.get_book_details(openlibrary_key)
                if details:
                    # Merge search results with detailed info
                    book.update(details)

            # Extract and format genres/subjects (limit to top 5)
            subjects = book.get('subjects', [])[:5]
            genres = [s for s in subjects if len(s) < 30]  # Filter out long descriptions

            return {
                'description': book.get('description', 'No description available.'),
                'genres': genres if genres else ['General Fiction'],
                'publication_year': book.get('year'),
                'cover_url': book.get('cover_url'),
                'rating': book.get('rating'),
                'ratings_count': book.get('ratings_count')
            }

        except Exception as e:
            print(f"Error fetching enhanced metadata: {e}")
            return self._default_metadata()

    @staticmethod
    def _default_metadata() -> Dict:
        """Return default metadata when API fails."""
        return {
            'description': 'No description available.',
            'genres': [],
            'publication_year': None,
            'cover_url': None,
            'rating': None,
            'ratings_count': None
        }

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

    def get_kindle_link(self, title: str, author: str, isbn: Optional[str] = None,
                       affiliate_tag: Optional[str] = None) -> str:
        """Generate Kindle store link."""
        if isbn:
            url = f"https://www.amazon.com/dp/{isbn}"
        else:
            query = f"{title} {author} kindle".replace(' ', '+')
            url = f"https://www.amazon.com/s?k={query}&i=digital-text"

        if affiliate_tag:
            url += f"?tag={affiliate_tag}"

        return url

    def get_apple_books_link(self, title: str, author: str) -> str:
        """Generate Apple Books link."""
        query = f"{title} {author}".replace(' ', '+')
        return f"https://books.apple.com/us/search?term={query}"

    def get_audible_link(self, title: str, author: str) -> str:
        """Generate Audible audiobook link."""
        query = f"{title} {author}".replace(' ', '+')
        return f"https://www.audible.com/search?keywords={query}"

    def get_librofm_link(self, title: str, author: str) -> str:
        """Generate Libro.fm audiobook link (supports local bookstores)."""
        query = f"{title} {author}".replace(' ', '+')
        return f"https://libro.fm/search?query={query}"

    def get_betterworldbooks_link(self, title: str, author: str) -> str:
        """Generate Better World Books link (supports literacy programs)."""
        query = f"{title} {author}".replace(' ', '+')
        return f"https://www.betterworldbooks.com/search/results?q={query}"

    def get_bookshop_link(self, title: str, author: str) -> str:
        """Generate Bookshop.org link (supports independent bookstores)."""
        query = f"{title} {author}".replace(' ', '+')
        return f"https://bookshop.org/search?keywords={query}"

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
            Dict of link types to URLs organized by category
        """
        return {
            # Buy New
            'amazon': self.get_amazon_link(title, author, isbn, affiliate_tag),
            'google_books': self.get_google_books_link(title, author),
            'bookshop': self.get_bookshop_link(title, author),

            # Buy Used
            'thriftbooks': self.get_thriftbooks_link(title, author),
            'abebooks': self.get_abebooks_link(title, author),
            'betterworldbooks': self.get_betterworldbooks_link(title, author),

            # Digital/eBooks
            'kindle': self.get_kindle_link(title, author, isbn, affiliate_tag),
            'apple_books': self.get_apple_books_link(title, author),

            # Audiobooks
            'audible': self.get_audible_link(title, author),
            'librofm': self.get_librofm_link(title, author),

            # Library
            'worldcat': self.get_worldcat_link(title, author)
        }


# Global client instance
_api_client = None

def get_api_client() -> BookAPIClient:
    """Get or create API client instance."""
    global _api_client
    if _api_client is None:
        _api_client = BookAPIClient()
    return _api_client
